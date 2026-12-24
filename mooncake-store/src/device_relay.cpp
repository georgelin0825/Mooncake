// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "device_relay.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>

#include <async_simple/coro/SyncAwait.h>
#include <glog/logging.h>
#include <ylt/coro_rpc/coro_rpc_client.hpp>
#include <ylt/coro_rpc/coro_rpc_server.hpp>

#include "device/accelerator_registry.h"
#include "multi_transport_locality.h"
#include "rpc_worker_pool.h"
#include "relay_phase_trace.h"
#include "store_rpc_client_io_context.h"

#if defined(USE_HIP)
#include "transport/hip_transport/hip_transport.h"
#if defined(MC_HIP_HAS_MEMCPY_BATCH)
#include "hip_relay_batch_copy.h"
#endif
#endif

// Tags the relay copies made on this thread in the current scope with the
// request they serve, for MC_RELAY_COPY_TRACE_MS.
#if defined(USE_HIP) && defined(MC_HIP_HAS_MEMCPY_BATCH)
#define RELAY_COPY_TRACE_SCOPE(path, request)                        \
    device_relay_detail::RelayCopyTraceScope relay_copy_trace_scope( \
        path, (request).requester, (request).sequence, (request).write)
#else
#define RELAY_COPY_TRACE_SCOPE(path, request) ((void)0)
#endif

namespace mooncake::store {

namespace device_relay_detail {

struct Range {
    // Where the bytes sit in the requester's slot; for a direct request,
    // their address in a buffer of the requester's segment.
    uint64_t staging_offset;
    // Address in a host segment of the owner.
    uint64_t address;
    uint64_t length;
};

struct Request {
    // Identify the request to fence(), should its outcome be lost.
    std::string requester;
    uint64_t sequence;
    // True moves the requester's bytes into the owner's segment.
    bool write;
    // The requester's transfer engine segment and its slot in there (0 for
    // a direct request).
    std::string segment;
    uint64_t staging_address;
    std::vector<Range> ranges;
    // The owner moves the bytes straight between its slot and the
    // requester's buffers, which it opens over the device link.
    bool direct = false;
};

struct Response {
    bool ok;
    std::string error;
    // A direct request the owner cannot open the buffers of; nothing was
    // moved, the requester sends it again through its slot.
    bool direct_failed = false;
    // The owner's segment name on the master, for the requester to ask the
    // master about the owner should it lose a direct request's reply.
    std::string owner;
};

}  // namespace device_relay_detail

namespace {

using device_relay_detail::Range;
using device_relay_detail::Request;
using device_relay_detail::Response;

class RelayOperationState : public OperationState {
   public:
    bool is_completed() override {
        std::lock_guard<std::mutex> lock(mutex_);
        return result_.has_value();
    }

    void set_completed(ErrorCode error_code, uint64_t* completed_ns = nullptr) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            result_.emplace(error_code);
            if (completed_ns) *completed_ns = relay_phase_trace::Now(true);
            // Relay failure can leave peer work or a TE fallback outstanding.
            publish_transfer_trace(error_code, std::nullopt);
        }
        cv_.notify_all();
        emit_transfer_trace();
    }

    void wait_for_completion() override {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return result_.has_value(); });
    }

    TransferStrategy get_strategy() const override {
        return TransferStrategy::DEVICE_RELAY;
    }
};

// A fixed-size piece of the staging memory of one device.
struct Slot {
    size_t device;  // index of the staging buffer
    char* base;
};

// The slots one role has on all devices. They are handed out device by
// device in turn, passing over a device whose slots are all in use, so that
// every device carries its share. A retired slot is never handed out again:
// a peer may still be about to write it.
class SlotPool {
   public:
    // `slots[d]` are the slots on device d.
    void reset(std::vector<std::vector<char*>> slots) {
        std::lock_guard<std::mutex> lock(mutex_);
        free_ = std::move(slots);
        available_ = 0;
        for (const auto& device : free_) available_ += device.size();
        live_ = available_;
        next_ = 0;
        stopped_ = false;
    }

    // A slot of device `preferred` when it has one free; the turn of the
    // other devices stays where it was.
    std::optional<Slot> acquire(std::optional<size_t> preferred = {}) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock,
                 [this] { return stopped_ || live_ == 0 || available_ > 0; });
        if (available_ == 0) return std::nullopt;
        size_t device = next_;
        if (preferred && *preferred < free_.size() &&
            !free_[*preferred].empty()) {
            device = *preferred;
        } else {
            while (free_[device].empty()) device = (device + 1) % free_.size();
            next_ = (device + 1) % free_.size();
        }
        Slot slot{device, free_[device].back()};
        free_[device].pop_back();
        --available_;
        return slot;
    }

    void release(const Slot& slot) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_) return;
            free_[slot.device].push_back(slot.base);
            ++available_;
        }
        cv_.notify_one();
    }

    void retire() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            --live_;
        }
        cv_.notify_all();
    }

    bool empty() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stopped_ || live_ == 0;
    }

    // Waiters, and later callers, get no slot.
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
            free_.clear();
            available_ = 0;
        }
        cv_.notify_all();
    }

   private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::vector<char*>> free_;
    // Slots in `free_`, and slots not retired.
    size_t available_ = 0;
    size_t live_ = 0;
    // The device the next slot comes from, if it has one.
    size_t next_ = 0;
    bool stopped_ = true;
};

std::string_view hostOf(std::string_view endpoint) {
    const size_t colon = endpoint.rfind(':');
    return colon == std::string_view::npos ? endpoint
                                           : endpoint.substr(0, colon);
}

// Whether the device transport links this process to a peer's device buffer.
// Without a link the engine would carry the middle hop over the network,
// which the relay is there to avoid.
bool deviceLinked(const TransferMetadata::SegmentDesc& peer,
                  const TransferMetadata::BufferDesc& buffer,
                  const std::string& local_segment_name) {
    if (isLocalIpcReachableTarget(peer.name, local_segment_name)) return true;
#if defined(USE_HIP) && defined(MC_HIP_HAS_FABRIC_HANDLE)
    // Another host is only within reach through a fabric share handle.
    return HipTransport::isFabricReachable(buffer.shm_name);
#else
    (void)buffer;
    return false;
#endif
}

// Tests only: host memory standing in for device memory.
class HostRelayStaging final : public DeviceRelayStaging {
   public:
    HostRelayStaging(int32_t device_id, void* base, size_t size,
                     std::optional<int32_t> simulated_device)
        : device_id_(device_id),
          base_(base),
          size_(size),
          simulated_device_(simulated_device) {}
    ~HostRelayStaging() override { std::free(base_); }
    int32_t deviceId() const override { return device_id_; }
    void* base() const override { return base_; }
    size_t size() const override { return size_; }
    bool copyIn(void* staging, const void* local, size_t length) override {
        std::memcpy(staging, local, length);
        return true;
    }
    bool copyOut(void* local, const void* staging, size_t length) override {
        std::memcpy(local, staging, length);
        return true;
    }
    bool isHostMemory(const void*) const override { return !simulated_device_; }
    bool isDeviceMemory(const void*) const override {
        return simulated_device_.has_value();
    }
    int32_t deviceOf(const void*) const override {
        return simulated_device_.value_or(-1);
    }

   private:
    int32_t device_id_;
    void* base_;
    size_t size_;
    std::optional<int32_t> simulated_device_;
};

#if defined(USE_HIP)
#if defined(MC_HIP_HAS_MEMCPY_BATCH)
std::atomic<bool> hip_relay_process_exiting{false};

void MarkHipRelayProcessExiting() { hip_relay_process_exiting.store(true); }

class HipRelayBatchRuntime {
   public:
    hipError_t SetDevice(int32_t device) { return hipSetDevice(device); }
    int CurrentDevice() {
        int device = -1;
        if (hipGetDevice(&device) != hipSuccess) ClearError();
        return device;
    }
    hipError_t CreateStream(hipStream_t* stream, unsigned int flags) {
        const auto error = hipStreamCreateWithFlags(stream, flags);
        if (error == hipSuccess) {
            // Register after HIP initializes so this runs before HIP teardown.
            static const bool registered =
                std::atexit(MarkHipRelayProcessExiting) == 0;
            (void)registered;
        }
        return error;
    }
    hipError_t CreateEvent(hipEvent_t* event, unsigned int flags) {
        return hipEventCreateWithFlags(event, flags);
    }
    hipError_t RecordEvent(hipEvent_t event, hipStream_t stream) {
        return hipEventRecord(event, stream);
    }
    hipError_t WaitEvent(hipStream_t stream, hipEvent_t event,
                         unsigned int flags) {
        return hipStreamWaitEvent(stream, event, flags);
    }
    hipError_t CopyAsync(void* dst, const void* src, size_t size,
                         hipStream_t stream) {
        return hipMemcpyAsync(dst, src, size, hipMemcpyDefault, stream);
    }
    // Only called for pieces both of whose ends are device memory, with
    // MC_RELAY_D2D_NOCU on; without the header kind it stays the default.
    hipError_t CopyAsyncNoCU(void* dst, const void* src, size_t size,
                             hipStream_t stream) {
#if defined(MC_HIP_HAS_MEMCPY_D2D_NOCU)
        return hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToDeviceNoCU,
                              stream);
#else
        return hipMemcpyAsync(dst, src, size, hipMemcpyDefault, stream);
#endif
    }
    // MC_RELAY_D2D_NOCU, read once per process.
    bool D2DNoCU() const {
        static const bool on = [] {
            const bool requested = device_relay_detail::RelayUseD2DNoCU(
                std::getenv("MC_RELAY_D2D_NOCU"));
#if !defined(MC_HIP_HAS_MEMCPY_D2D_NOCU)
            if (requested)
                LOG(WARNING) << "MC_RELAY_D2D_NOCU is set but the HIP headers "
                                "lack hipMemcpyDeviceToDeviceNoCU; relay "
                                "copies keep the default kind";
            return false;
#else
            if (requested)
                LOG(INFO) << "HIP relay: device-to-device pieces use "
                             "hipMemcpyDeviceToDeviceNoCU (MC_RELAY_D2D_NOCU)";
            return requested;
#endif
        }();
        return on;
    }
    // Host, device, or unknown (failed query, managed or other memory).
    // After a failed query, clear the calling thread's saved HIP error before
    // submitting the piece with the default kind.
    device_relay_detail::RelayPointerKind ClassifyPointer(const void* ptr) {
        hipPointerAttribute_t attr = {};
        if (hipPointerGetAttributes(&attr, ptr) != hipSuccess) {
            (void)hipGetLastError();
            return device_relay_detail::RelayPointerKind::kUnknown;
        }
        if (attr.isManaged) return device_relay_detail::RelayPointerKind::kUnknown;
        if (attr.type == hipMemoryTypeDevice)
            return device_relay_detail::RelayPointerKind::kDevice;
        if (attr.type == hipMemoryTypeHost)
            return device_relay_detail::RelayPointerKind::kHost;
        return device_relay_detail::RelayPointerKind::kUnknown;
    }
    hipError_t CopyBatch(void** dsts, void** srcs, size_t* sizes, size_t count,
                         size_t* failed, hipStream_t stream) {
        return hipMemcpyBatchAsync(dsts, srcs, sizes, count, nullptr, nullptr,
                                   0, failed, stream);
    }
    hipError_t Synchronize(hipStream_t stream) {
        return hipStreamSynchronize(stream);
    }
    hipError_t DestroyStream(hipStream_t stream) {
        return hipStreamDestroy(stream);
    }
    hipError_t DestroyEvent(hipEvent_t event) { return hipEventDestroy(event); }
    void ClearError() { (void)hipGetLastError(); }
    void ReportError(const char* phase, int32_t device, hipError_t error) {
        LOG(ERROR) << "HIP relay batch copy " << phase << " on device "
                   << device << ": " << hipGetErrorString(error);
    }
    void WaitBeforeRetry(std::chrono::milliseconds delay) {
        std::this_thread::sleep_for(delay);
    }
    bool Alive() const { return !hip_relay_process_exiting.load(); }
    // MC_HIP_MEMCPY_BATCH, as the HIP transport reads it: unset or any value
    // but empty or "0" keeps hipMemcpyBatchAsync; read once per process.
    bool UseBatch() const {
        static const bool use = [] {
            const bool enabled = device_relay_detail::RelayUseBatch(
                std::getenv("MC_HIP_MEMCPY_BATCH"));
            LOG(INFO) << "HIP relay memcpy_batch=" << enabled
                      << " stream=nonblocking";
            return enabled;
        }();
        return use;
    }
    // MC_RELAY_COPY_TRACE_MS, read once per process; -1 is off.
    int64_t TraceThresholdMs() const {
        static const int64_t threshold =
            device_relay_detail::RelayCopyTraceThresholdMs(
                std::getenv("MC_RELAY_COPY_TRACE_MS"));
        return threshold;
    }
    uint64_t TraceSamplePeriod() const {
        return device_relay_detail::RelayTraceSamplePeriodFromEnvironment();
    }
    int64_t NowNs() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    void ReportTrace(const device_relay_detail::RelayCopyTrace& t) {
        const auto us = [](int64_t ns) { return ns / 1000; };
        LOG(WARNING) << "HIP relay copy trace: path="
                     << (t.context.path[0] ? t.context.path : "-")
                     << " requester="
                     << (t.context.requester ? *t.context.requester : "-")
                     << " seq=" << t.context.sequence
                     << " write=" << t.context.write << " device=" << t.device
                     << " batch=" << t.batch << " ok=" << t.ok
                     << " skip_producer_event=" << t.skip_producer_event
                     << " nocu_attempted_pieces=" << t.nocu_attempted_pieces
                     << " owner_ready_effective=" << t.owner_ready_effective
                     << " pieces=" << t.pieces << " bytes=" << t.bytes
                     << " bytes_overflow=" << t.bytes_overflow
                     << " enqueue_calls=" << t.enqueue_calls
                     << " total_us=" << us(t.total_ns)
                     << " set_device_us=" << us(t.set_device_ns)
                     << " init_us=" << us(t.init_ns)
                     << " record_us=" << us(t.record_ns)
                     << " wait_us=" << us(t.wait_ns)
                     << " enqueue_sum_us=" << us(t.enqueue_sum_ns)
                     << " enqueue_max_us=" << us(t.enqueue_max_ns)
                     << " drain_us=" << us(t.drain_ns)
                     << " sampled=" << t.sampled
                     << " sample_period=" << t.sample_period
                     << " sample_key=" << std::hex << t.sample_key << std::dec
                     << " clock=steady_clock begin_ns=" << t.begin_ns
                     << " end_ns=" << t.end_ns;
    }
};

using HipRelayBatchCopier =
    device_relay_detail::HipRelayBatchCopier<HipRelayBatchRuntime>;

HipRelayBatchCopier& ThreadRelayBatchCopier() {
    // Threads can outlive static destruction. The runtime is process-owned.
    static auto* runtime = new HipRelayBatchRuntime();
    thread_local HipRelayBatchCopier copier(*runtime);
    return copier;
}
#endif

class HipRelayStaging final : public DeviceRelayStaging {
   public:
    HipRelayStaging(const device::AcceleratorDevice* device, int32_t device_id,
                    void* base, size_t size)
        : device_(device), device_id_(device_id), base_(base), size_(size) {}
    ~HipRelayStaging() override { HipTransport::freePinnedLocalMemory(base_); }
    int32_t deviceId() const override { return device_id_; }
    void* base() const override { return base_; }
    size_t size() const override { return size_; }
    // The copies run on whichever thread serves the transfer, so each one
    // selects the staging device first.
    // The local side of a piece is host memory (a DRAM segment or a host
    // buffer) or, for a client that moves device memory such as an engine's
    // KV staging pool, device memory of this process: then the copy into or
    // out of the slot stays on the devices.
    bool copyIn(void* staging, const void* local, size_t length) override {
        device_->SetContext(device_id_);
        return device_->Copy(staging, local, length,
                             isHostMemory(local)
                                 ? device::CopyDirection::kHostToDevice
                                 : device::CopyDirection::kDeviceToDevice);
    }
    bool copyOut(void* local, const void* staging, size_t length) override {
        device_->SetContext(device_id_);
        return device_->Copy(local, staging, length,
                             isHostMemory(local)
                                 ? device::CopyDirection::kDeviceToHost
                                 : device::CopyDirection::kDeviceToDevice);
    }
    bool isHostMemory(const void* address) const override {
        return device_->QueryPointer(address).kind == device::MemoryKind::kHost;
    }
    bool isDeviceMemory(const void* address) const override {
        return device_->QueryPointer(address).kind ==
               device::MemoryKind::kDevice;
    }
    int32_t deviceOf(const void* address) const override {
        const auto info = device_->QueryPointer(address);
        return info.kind == device::MemoryKind::kDevice ? info.device_id : -1;
    }

#if defined(MC_HIP_HAS_MEMCPY_BATCH)
    // Keep the batched enqueue while ordering a non-blocking stream after
    // producer work already queued on the null stream. A synchronization
    // error retains this call until that stream is confirmed complete.
    bool copyBatch(const std::vector<CopyPiece>& pieces) override {
        return ThreadRelayBatchCopier().Copy(device_id_, pieces);
    }
    bool copyInBatchFromReadySource(
        const std::vector<CopyPiece>& pieces) override {
        return ThreadRelayBatchCopier().CopyInFromReadySource(device_id_,
                                                              pieces);
    }

    bool copyOutBatchToReadyDestination(
        const std::vector<CopyPiece>& pieces) override {
        return ThreadRelayBatchCopier().CopyOutToReadyDestination(device_id_,
                                                                  pieces);
    }

    // The owner retains region, slot and mapping guards through completion.
    // Requester copies and direct requests keep their existing ordering.
    bool copyOwnerOneHop(const std::vector<CopyPiece>& pieces,
                         bool buffers_ready_opt_in, bool direct) {
        // Record each observed combination once per worker, outside its copy.
        // The local mask avoids a shared atomic on every relay round.
        thread_local unsigned int reported = 0;
        const unsigned int bit =
            1u << ((buffers_ready_opt_in ? 2 : 0) | (direct ? 1 : 0));
        if (!(reported & bit)) {
            reported |= bit;
            LOG(INFO) << "HIP relay owner copy buffers_ready_opt_in="
                      << buffers_ready_opt_in << " direct=" << direct
                      << " effective_ready="
                      << (buffers_ready_opt_in && !direct);
        }
        return ThreadRelayBatchCopier().CopyOwnerOneHop(
            device_id_, pieces, buffers_ready_opt_in, direct);
    }
#endif

   private:
    const device::AcceleratorDevice* device_;
    int32_t device_id_;
    void* base_;
    size_t size_;
};
#endif

}  // namespace

std::unique_ptr<DeviceRelayStaging> MakeHostRelayStaging(
    size_t bytes, int32_t device_id, std::optional<int32_t> simulated_device) {
    void* base = nullptr;
    if (bytes == 0 || posix_memalign(&base, 4096, bytes) != 0) return nullptr;
    return std::make_unique<HostRelayStaging>(device_id, base, bytes,
                                              simulated_device);
}

std::vector<std::unique_ptr<DeviceRelayStaging>> MakeAcceleratorRelayStagings(
    size_t bytes, const std::vector<int32_t>& devices) {
    std::vector<std::unique_ptr<DeviceRelayStaging>> stagings;
#if defined(USE_HIP)
    const auto* device = device::GetAcceleratorRegistry().GetDevice(
        device::AcceleratorVendor::kHip);
    int count = 0;
    if (bytes == 0 || !device || !device->Available(true) ||
        hipGetDeviceCount(&count) != hipSuccess)
        return stagings;
    std::vector<int32_t> ids = devices;
    if (ids.empty()) {
        for (int32_t id = 0; id < count; ++id) ids.push_back(id);
    }
    // allocatePinnedLocalMemory allocates on the current device; put the
    // caller back on its own afterwards.
    const int32_t previous = device->CurrentDeviceId();
    for (const int32_t id : ids) {
        void* base = nullptr;
        if (id < count) {
            device->SetContext(id);
            base = HipTransport::allocatePinnedLocalMemory(bytes);
        }
        if (!base) {
            LOG(WARNING) << "Device relay cannot allocate " << bytes
                         << " bytes on device " << id << " of " << count
                         << ", leaving the device out";
            continue;
        }
        stagings.push_back(
            std::make_unique<HipRelayStaging>(device, id, base, bytes));
    }
    if (previous >= 0) device->SetContext(previous);
#else
    (void)bytes;
    (void)devices;
#endif
    return stagings;
}

class DeviceRelay::Impl {
   public:
    Impl(std::shared_ptr<TransferEngine> engine,
         std::vector<std::unique_ptr<DeviceRelayStaging>> stagings,
         DeviceRelayOptions options, std::string segment_name)
        : engine_(std::move(engine)),
          stagings_(present(std::move(stagings))),
          device_bytes_(stagings_.size()),
          options_(options),
          segment_name_(std::move(segment_name)),
          requester_(UuidToString(generate_uuid())) {
        for (size_t i = 0; i < stagings_.size(); ++i)
            staging_of_device_.emplace(stagings_[i]->deviceId(), i);
    }

    ~Impl() { stop(); }

    bool start(const std::string& listen_address,
               const std::string& advertised_host, uint16_t port) {
        if (server_ || !engine_ || stagings_.empty() ||
            engine_->isUsingTent() || options_.slot_bytes == 0 ||
            advertised_host.empty())
            return false;
        // Every device takes both roles: half of its slots each.
        std::vector<std::vector<char*>> outbound_slots, inbound_slots;
        size_t outbound = 0, inbound = 0;
        for (const auto& staging : stagings_) {
            const size_t slots = staging->size() / options_.slot_bytes;
            if (slots < 2) {
                LOG(ERROR) << "Device relay needs two slots of "
                           << options_.slot_bytes << " bytes, device "
                           << staging->deviceId() << " holds "
                           << staging->size();
                return false;
            }
            auto& out = outbound_slots.emplace_back();
            auto& in = inbound_slots.emplace_back();
            for (size_t i = 0; i < slots; ++i) {
                char* slot = static_cast<char*>(staging->base()) +
                             i * options_.slot_bytes;
                (i < slots / 2 ? out : in).push_back(slot);
            }
            outbound += out.size();
            inbound += in.size();
        }
        outbound_.reset(std::move(outbound_slots));
        inbound_.reset(std::move(inbound_slots));

        // Handlers block for a whole request, so they run on worker threads
        // and leave the io threads to the connections. fence() has threads
        // of its own: it has to get through when every transfer is stuck.
        server_ = std::make_unique<coro_rpc::coro_rpc_server>(2, port,
                                                              listen_address);
        transfer_pool_ = std::make_unique<RpcWorkerPool>(
            std::min<size_t>(inbound, kMaxThreads));
        fence_pool_ = std::make_unique<RpcWorkerPool>(2);
        transfer_pool_->Register<&Impl::transfer>(
            *server_, *this, coro_rpc::func_id<&Impl::transfer>(),
            RpcWorkerTimingConfig{transfer_trace::GetConfig().enabled});
        fence_pool_->Register<&Impl::fence>(*server_, *this);
        server_->async_start();
        if (auto error = server_->get_errc()) {
            LOG(ERROR) << "Device relay service failed to start: "
                       << error.message();
            stopServer();
            return false;
        }
        advertised_host_ = advertised_host;
        // An IPv6 literal needs brackets in front of the port.
        const bool bare_ipv6 = advertised_host.find(':') != std::string::npos &&
                               advertised_host.front() != '[';
        endpoint_ =
            (bare_ipv6 ? "[" + advertised_host + "]" : advertised_host) + ":" +
            std::to_string(server_->port());

        const std::string location =
            std::string(kDeviceRelayLocationPrefix) + endpoint_;
        for (size_t i = 0; i < stagings_.size(); ++i) {
            const int rc = engine_->registerLocalMemory(stagings_[i]->base(),
                                                        stagings_[i]->size(),
                                                        location, true, true);
            if (rc == 0) continue;
            LOG(ERROR) << "Device relay failed to register its staging "
                          "memory on device "
                       << stagings_[i]->deviceId() << ", error " << rc;
            while (i-- > 0)
                (void)engine_->unregisterLocalMemory(stagings_[i]->base());
            stopServer();
            return false;
        }
        registered_ = true;

        stopping_ = false;
        for (size_t i = 0; i < std::min<size_t>(outbound, kMaxThreads); ++i)
            workers_.emplace_back([this] { workerLoop(); });
        LOG(INFO) << "Device relay serving at " << endpoint_ << " with "
                  << outbound + inbound << " slots of " << options_.slot_bytes
                  << " bytes on " << stagings_.size() << " device(s), up to "
                  << roundsInFlight() << " rounds of an operation at once";
        if (device_relay_detail::RelayTraceSamplePeriodFromEnvironment() != 0 ||
            device_relay_detail::RelayTraceSamplePeriod(
                std::getenv("MC_HIP_MAPPING_TRACE")) != 0) {
            try {
                LOG(INFO) << relay_phase_trace::FormatIdentity(
                    requester_, segment_name_, endpoint_, options_.owner_name,
                    static_cast<uint64_t>(getpid()));
            } catch (...) {
            }
        }
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        for (auto& worker : workers_) worker.join();
        workers_.clear();
        outbound_.stop();
        inbound_.stop();
        stopServer();
        if (registered_) {
            for (const auto& staging : stagings_)
                (void)engine_->unregisterLocalMemory(staging->base());
            registered_ = false;
            const auto s = stats();
            std::string devices;
            for (const auto& device : s.devices) {
                devices += " " + std::to_string(device.device_id) + "=" +
                           std::to_string(device.bytes);
            }
            LOG(INFO) << "Device relay stopped: relayed " << s.relayed_ops
                      << " ops / " << s.relayed_bytes << " bytes ("
                      << s.device_source_ops << " from device memory), "
                      << s.fallback_ops << " fell back, " << s.failed_ops
                      << " failed, " << s.refused.total()
                      << " refused (strict); served " << s.served_requests
                      << " requests / " << s.served_bytes << " bytes ("
                      << s.one_hop_requests << " in one hop), rejected "
                      << s.rejected_requests << "; retired " << s.retired_slots
                      << " slots; bytes by device:" << devices;
            LOG(INFO) << "Device relay rounds: " << s.rounds << " run, at most "
                      << s.peak_rounds_in_flight
                      << " of one operation at once (limit " << roundsInFlight()
                      << "); " << s.direct_rounds << " direct, "
                      << s.slot_rounds << " through a slot; served "
                      << s.served_direct_requests << " direct requests";
        }
    }

    const std::string& endpoint() const { return endpoint_; }

    void addRegion(void* base, size_t bytes) {
        std::lock_guard<std::mutex> lock(regions_mutex_);
        auto& region = regions_[reinterpret_cast<uint64_t>(base)];
        region.bytes = bytes;
        region.closing = false;
    }

    // Requests count themselves in on the regions they use, so this waits
    // for those of this region only: traffic on the others, however steady,
    // does not hold it up.
    void removeRegion(void* base) {
        std::unique_lock<std::mutex> lock(regions_mutex_);
        const auto address = reinterpret_cast<uint64_t>(base);
        auto it = regions_.find(address);
        if (it == regions_.end()) return;
        it->second.closing = true;
        // Looked up again after each wait: another caller may have removed it.
        while (!regions_cv_.wait_for(lock, kRegionWaitLogInterval, [&] {
            it = regions_.find(address);
            return it == regions_.end() || it->second.active == 0;
        })) {
            LOG(WARNING) << "Device relay still waits for " << it->second.active
                         << " request(s) on the region at " << base
                         << " before it can be removed";
        }
        if (it != regions_.end()) regions_.erase(it);
    }

    void setPeerResolver(PeerResolver resolver) {
        std::lock_guard<std::mutex> lock(peers_mutex_);
        resolver_ = std::move(resolver);
        peers_.clear();
    }

    void setOwnerLiveness(OwnerLiveness liveness) {
        std::lock_guard<std::mutex> lock(peers_mutex_);
        liveness_ = std::move(liveness);
    }

    Route route(const std::string& endpoint, uint64_t remote, uint64_t length,
                const std::vector<Slice>& slices, Refusal* reason) {
        auto decline = [&](Refusal why) {
            if (reason) *reason = why;
            return options_.strict ? Route::kRefuse : Route::kEngine;
        };
        if (endpoint.empty()) return decline(Refusal::kOther);
        // This process's own segment.
        if (endpoint == segment_name_) return Route::kEngine;
        // Outside strict mode, what does not need the peer is decided before
        // looking it up, which can open its segment over the network: every
        // answer below is the engine then. Strict mode needs the peer to
        // tell its device memory (the engine) from its host memory (refused).
        if (!options_.strict) {
            if (length < options_.min_bytes) return Route::kEngine;
            if (!registered_ || outbound_.empty())
                return decline(Refusal::kRelayStopped);
        }
        const CachedPeer known = lookup(endpoint);
        if (!known.peer) return decline(Refusal::kNoPeerRelay);
        const Peer& peer = *known.peer;
        // Device memory of the peer: the device transport reaches it.
        for (const auto& [address, size] : peer.device_ranges) {
            if (remote < address + size && address < remote + length)
                return Route::kEngine;
        }
        // Another process on this host: loopback, not the network.
        const bool same_host =
            !peer.rpc_endpoint.empty() && !endpoint_.empty()
                ? hostOf(peer.rpc_endpoint) == hostOf(endpoint_)
                : hostOf(endpoint) == hostOf(segment_name_);
        if (same_host && !options_.same_host) return Route::kEngine;
        // Host memory of another host.
        if (!registered_ || outbound_.empty())
            return decline(Refusal::kRelayStopped);
        if (known.suspended) return decline(Refusal::kPeerSuspended);
        if (peer.rpc_endpoint.empty() || peer.rpc_endpoint == endpoint_)
            return decline(Refusal::kNoPeerRelay);
        // Host memory, or device memory of this process when the relay may
        // carry it (MC_STORE_DEVICE_RELAY_DEVICE_SOURCE, on by default): the
        // slot copy is then device to device and the middle hop is unchanged.
        const auto& staging = *stagings_.front();
        for (const auto& slice : slices) {
            if (!slice.ptr || staging.isHostMemory(slice.ptr)) continue;
            if (options_.device_source && staging.isDeviceMemory(slice.ptr))
                continue;
            return decline(Refusal::kDeviceSource);
        }
        return Route::kRelay;
    }

    bool strict() const { return options_.strict; }
    size_t slotBytes() const { return options_.slot_bytes; }

    void refuse(Refusal reason, const std::string& endpoint) {
        const size_t index = static_cast<size_t>(reason);
        const uint64_t count = ++refused_[index];
        // One line per reason every so often, with the count so far.
        const int64_t now =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
        int64_t last = last_refusal_log_ms_[index].load();
        if ((last != 0 && now - last < kRefusalLogIntervalMs) ||
            !last_refusal_log_ms_[index].compare_exchange_strong(last, now))
            return;
        LOG(WARNING) << "Device relay (strict) failed a transfer to "
                     << endpoint << ": " << describe(reason) << "; " << count
                     << " failed for this reason so far";
    }

    std::shared_ptr<OperationState> submit(
        std::vector<DeviceRelayTransfer> transfers,
        TransferRequest::OpCode opcode, Fallback fallback, bool source_ready,
        bool destination_ready) {
        auto state = std::make_shared<RelayOperationState>();
        auto trace = relay_phase_trace::NewRequester(
            requester_, opcode == TransferRequest::WRITE);
        if (trace) {
            trace->transfers = transfers.size();
            for (const auto& transfer : transfers)
                trace->bytes += transfer.length;
        }
        bool stopped = false;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopped = stopping_;
            if (!stopped)
                queue_.push_back(
                    {std::move(transfers), opcode == TransferRequest::WRITE,
                     std::move(fallback), state, std::move(trace),
                     source_ready && opcode == TransferRequest::WRITE,
                     destination_ready && opcode == TransferRequest::READ});
        }
        if (stopped) {
            if (trace) {
                trace->completed_ns = relay_phase_trace::Now(true);
                trace->result = static_cast<int>(ErrorCode::TRANSFER_FAIL);
                relay_phase_trace::Emit(*trace);
            }
            return nullptr;
        }
        queue_cv_.notify_one();
        return state;
    }

    DeviceRelayStats stats() const {
        DeviceRelayStats s;
        s.relayed_ops = relayed_ops_.load();
        s.relayed_bytes = relayed_bytes_.load();
        s.fallback_ops = fallback_ops_.load();
        s.failed_ops = failed_ops_.load();
        s.served_requests = served_requests_.load();
        s.served_bytes = served_bytes_.load();
        s.rejected_requests = rejected_requests_.load();
        s.retired_slots = retired_slots_.load();
        s.device_source_ops = device_source_ops_.load();
        s.rounds = rounds_.load();
        s.peak_rounds_in_flight = peak_rounds_in_flight_.load();
        s.direct_rounds = direct_rounds_.load();
        s.slot_rounds = slot_rounds_.load();
        s.served_direct_requests = served_direct_requests_.load();
        auto refused = [this](Refusal reason) {
            return refused_[static_cast<size_t>(reason)].load();
        };
        s.refused.relay_stopped = refused(Refusal::kRelayStopped);
        s.refused.no_peer_relay = refused(Refusal::kNoPeerRelay);
        s.refused.peer_suspended = refused(Refusal::kPeerSuspended);
        s.refused.device_source = refused(Refusal::kDeviceSource);
        s.refused.relay_failed = refused(Refusal::kRelayFailed);
        s.refused.other = refused(Refusal::kOther);
        s.one_hop_requests = one_hop_requests_.load();
        for (size_t i = 0; i < stagings_.size(); ++i) {
            s.devices.push_back(
                {stagings_[i]->deviceId(), device_bytes_[i].load()});
        }
        return s;
    }

    // ---- service: this client owns the host segment -----------------------

    Response transfer(Request request) {
        relay_phase_trace::Owner trace;
        trace.sample_period =
            device_relay_detail::RelayTraceSamplePeriodFromEnvironment();
        if (trace.sample_period != 0) {
            trace.sample_key = device_relay_detail::RelayTraceSampleKey(
                request.requester, request.sequence);
            trace.sampled = device_relay_detail::RelayTraceSampled(
                trace.sample_key, trace.sample_period);
        }
        trace.enabled = transfer_trace::GetConfig().enabled || trace.sampled;
        trace.begin_ns = relay_phase_trace::Now(trace.enabled);
        if (trace.enabled) {
            if (const auto* timing = current_rpc_worker_timing) {
                trace.queue_observed = true;
                trace.queue_wait_ns = relay_phase_trace::Elapsed(
                    timing->queued_ns, timing->started_ns);
            }
            trace.pieces = request.ranges.size();
            for (const auto& range : request.ranges)
                trace.bytes += range.length;
        }
        const bool entered = [&] {
            relay_phase_trace::Timer timer(trace.enabled ? &trace.enter_ns
                                                         : nullptr);
            return enter(request.requester, request.sequence);
        }();
        if (!entered) {
            ++rejected_requests_;
            trace.end_ns = relay_phase_trace::Now(trace.enabled);
            relay_phase_trace::Emit(trace, request.requester, request.sequence,
                                    request.write, request.direct, false,
                                    false);
            return {false, "request fenced before it started", false,
                    options_.owner_name};
        }
        Response response = serve(request, trace);
        response.owner = options_.owner_name;
        leave(request.requester, request.sequence);
        if (response.ok) {
            ++served_requests_;
            if (request.direct) ++served_direct_requests_;
        } else if (response.direct_failed) {
            // Not a failure: the requester goes through its slot instead.
            VLOG(1) << "Device relay cannot serve " << request.segment
                    << " directly: " << response.error;
        } else {
            ++rejected_requests_;
            LOG(WARNING) << "Device relay rejected a request from "
                         << request.segment << ": " << response.error;
        }
        trace.end_ns = relay_phase_trace::Now(trace.enabled);
        relay_phase_trace::Emit(trace, request.requester, request.sequence,
                                request.write, request.direct, response.ok,
                                response.direct_failed);
        return response;
    }

    // Returns once `sequence` of `requester` is not running and never will.
    bool fence(std::string requester, uint64_t sequence) {
        std::unique_lock<std::mutex> lock(requests_mutex_);
        requests_[requester].fenced.insert(sequence);
        requests_cv_.wait(lock, [&] {
            return requests_[requester].running.count(sequence) == 0;
        });
        return true;
    }

   private:
    struct Piece {
        char* slot;        // in this client's slot
        uint64_t host;     // host memory of this client
        uint64_t staging;  // in the peer's slot
        uint64_t length;
    };

    struct Operation {
        std::vector<DeviceRelayTransfer> transfers;
        bool write;
        Fallback fallback;
        std::shared_ptr<RelayOperationState> state;
        std::unique_ptr<relay_phase_trace::Requester> trace;
        bool source_ready = false;
        bool destination_ready = false;
    };

    struct Requests {
        std::unordered_set<uint64_t> running;
        std::unordered_set<uint64_t> fenced;
    };

    // What a lookup found, kept until `expires`: a peer can start or stop
    // its relay, and mount device memory, at any time.
    struct CachedPeer {
        // Nullopt when its segment cannot be opened. An empty rpc_endpoint
        // means it runs no relay, or there is no device link to it.
        std::optional<Peer> peer;
        // Failed recently: no relay to it until `expires`.
        bool suspended = false;
        // Could not open this client's buffers for a direct request: rounds
        // to it go through a slot until `expires`.
        bool direct_refused = false;
        std::chrono::steady_clock::time_point expires;
    };

    // Whether the relay can take transfers to `known`.
    static bool relayable(const CachedPeer& known) {
        return !known.suspended && known.peer &&
               !known.peer->rpc_endpoint.empty();
    }

    static const char* describe(Refusal reason) {
        switch (reason) {
            case Refusal::kRelayStopped:
                return "the relay is not running or has no staging slot left";
            case Refusal::kNoPeerRelay:
                return "the peer runs no relay, cannot be reached, or has no "
                       "device link to this client";
            case Refusal::kPeerSuspended:
                return "the peer failed recently and is left alone for a while";
            case Refusal::kDeviceSource:
                return "a local buffer is not host memory, and not device "
                       "memory the relay carries "
                       "(MC_STORE_DEVICE_RELAY_DEVICE_SOURCE)";
            case Refusal::kRelayFailed:
                return "the relay gave up, and strict mode has no fallback";
            case Refusal::kOther:
                return "no endpoint, or a slice without memory";
        }
        return "unknown";
    }

    static constexpr size_t kRefusals =
        static_cast<size_t>(Refusal::kOther) + 1;
    static constexpr int64_t kRefusalLogIntervalMs = 10000;
    // Between fence attempts after a lost direct reply: doubling up to the
    // last.
    static constexpr std::chrono::milliseconds kFirstFenceBackoff{100};
    static constexpr std::chrono::milliseconds kLastFenceBackoff{5000};

    // In order of severity: an operation's outcome is the worst of its
    // rounds'.
    enum class Outcome {
        kDone,
        // Nothing of the relay is left running: the engine can redo it.
        kRedo,
        // The peer may still act on the request.
        kUnknown,
    };

    // `length` bytes at `offset` in a round's slot, between local memory
    // and host memory of the peer.
    struct RoundPiece {
        uint64_t offset;
        uint64_t local;
        uint64_t remote;
        uint64_t length;
    };

    // What fits one slot, for one peer.
    struct Round {
        // The operation's first transfer in the round: the peer, and the
        // device its local buffer is on.
        size_t transfer = 0;
        std::vector<RoundPiece> pieces;
        uint64_t bytes = 0;
        // Every local buffer of the round is one the peer may open: the
        // round can skip this client's slot.
        bool direct = false;
    };

    // An operation under way. Its rounds run on any worker, at most `bound`
    // at once; it ends once none is running and either all of them are
    // done or one is not, after which no other starts.
    struct Job {
        Operation op;
        std::vector<Round> rounds;
        // The device each local buffer is on, -1 for host memory.
        std::vector<int32_t> devices;
        bool device_source = false;
        size_t bound = 1;
        size_t next = 0;
        size_t running = 0;
        Outcome outcome = Outcome::kDone;
        uint64_t bytes = 0;
    };

    using Clients =
        std::unordered_map<std::string,
                           std::unique_ptr<coro_rpc::coro_rpc_client>>;

    // Threads per role; more slots than this only queue.
    static constexpr size_t kMaxThreads = 16;

    static std::vector<std::unique_ptr<DeviceRelayStaging>> present(
        std::vector<std::unique_ptr<DeviceRelayStaging>> stagings) {
        std::erase(stagings, nullptr);
        return stagings;
    }

    bool enter(const std::string& requester, uint64_t sequence) {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        auto& requests = requests_[requester];
        if (requests.fenced.count(sequence)) return false;
        requests.running.insert(sequence);
        return true;
    }

    void leave(const std::string& requester, uint64_t sequence) {
        {
            std::lock_guard<std::mutex> lock(requests_mutex_);
            auto it = requests_.find(requester);
            it->second.running.erase(sequence);
            if (it->second.running.empty() && it->second.fenced.empty())
                requests_.erase(it);
        }
        requests_cv_.notify_all();
    }

    // The handlers still running finish before this returns.
    void stopServer() {
        server_.reset();
        transfer_pool_.reset();
        fence_pool_.reset();
    }

    // Host memory peers may use, and how many requests do right now.
    struct Region {
        uint64_t bytes = 0;
        size_t active = 0;
        // removeRegion is waiting: no request may start on it any more.
        bool closing = false;
    };

    // The regions one request uses. They stay until this goes away.
    class RegionUse {
       public:
        explicit RegionUse(Impl& relay) : relay_(relay) {}
        RegionUse(const RegionUse&) = delete;
        RegionUse& operator=(const RegionUse&) = delete;
        ~RegionUse() {
            if (used_.empty()) return;
            {
                std::lock_guard<std::mutex> lock(relay_.regions_mutex_);
                for (Region* region : used_) --region->active;
            }
            relay_.regions_cv_.notify_all();
        }

        // Whether every range lies in a region that is not being removed.
        // Called once; takes nothing when it fails.
        bool acquire(const std::vector<Range>& ranges) {
            std::lock_guard<std::mutex> lock(relay_.regions_mutex_);
            for (const auto& range : ranges) {
                Region* region = relay_.findRegion(range.address, range.length);
                if (!region) {
                    for (Region* taken : used_) --taken->active;
                    used_.clear();
                    return false;
                }
                if (std::find(used_.begin(), used_.end(), region) !=
                    used_.end())
                    continue;
                used_.push_back(region);
                ++region->active;
            }
            return true;
        }

       private:
        Impl& relay_;
        std::vector<Region*> used_;
    };

    // The caller holds regions_mutex_.
    Region* findRegion(uint64_t address, uint64_t length) {
        auto it = regions_.upper_bound(address);
        if (length == 0 || it == regions_.begin()) return nullptr;
        --it;
        Region& region = it->second;
        const bool inside = length <= region.bytes &&
                            address - it->first <= region.bytes - length;
        return inside && !region.closing ? &region : nullptr;
    }

    // Copies the pieces between this client's slot and their local memory:
    // one batch when the staging has one, else piece by piece.
    static bool copyPieces(DeviceRelayStaging& staging,
                           const std::vector<Piece>& pieces, bool to_slot,
                           uint64_t* elapsed_ns = nullptr,
                           bool source_ready = false,
                           bool destination_ready = false) {
        relay_phase_trace::Timer timer(elapsed_ns);
        std::vector<DeviceRelayStaging::CopyPiece> batch;
        batch.reserve(pieces.size());
        for (const auto& piece : pieces) {
            void* host = reinterpret_cast<void*>(piece.host);
            if (to_slot)
                batch.push_back({piece.slot, host, piece.length});
            else
                batch.push_back({host, piece.slot, piece.length});
        }
        const bool copied = to_slot && source_ready
                                ? staging.copyInBatchFromReadySource(batch)
                            : !to_slot && destination_ready
                                ? staging.copyOutBatchToReadyDestination(batch)
                                : staging.copyBatch(batch);
        if (copied) return true;
#if defined(USE_HIP) && defined(MC_HIP_HAS_MEMCPY_BATCH)
        // This implementation supports batching. Its failure is a real
        // failure, and must not select the synchronous per-piece fallback.
        if (dynamic_cast<HipRelayStaging*>(&staging)) return false;
#endif
        // A failed batch may have copied some pieces; copying them again
        // writes the same bytes.
        for (const auto& piece : pieces) {
            void* host = reinterpret_cast<void*>(piece.host);
            if (!(to_slot ? staging.copyIn(piece.slot, host, piece.length)
                          : staging.copyOut(host, piece.slot, piece.length)))
                return false;
        }
        return true;
    }

    // Serves `request` in one hop when the device transport maps the
    // requester's slot into this process: the bytes served, or nothing when
    // the request has to go through a slot here (a range the transport
    // cannot map or the option off). Once a copy was attempted, its failure
    // is reported to the caller without starting another copy path.
    tl::expected<std::optional<uint64_t>, ErrorCode> serveOneHop(
        SegmentHandle segment, const Request& request,
        DeviceRelayStaging& staging, relay_phase_trace::Owner& trace) {
#if defined(USE_HIP) && defined(MC_HIP_HAS_MEMCPY_BATCH)
        if (!options_.one_hop) return std::optional<uint64_t>{};
        auto* hip = dynamic_cast<HipTransport*>(engine_->getTransport("hip"));
        if (!hip) return std::optional<uint64_t>{};
        std::vector<DeviceRelayStaging::CopyPiece> batch;
        // Retain every mapping through copyBatch so cache invalidation cannot
        // unmap a range while a copy still uses it.
        std::vector<HipTransport::MappedRange> mappings;
        uint64_t bytes = 0;
        {
            relay_phase_trace::Timer timer(trace.enabled ? &trace.one_hop_map_ns
                                                         : nullptr);
            // The mapping is made for the current device, the one that copies.
            if (hipSetDevice(staging.deviceId()) != hipSuccess) {
                (void)hipGetLastError();
                return std::optional<uint64_t>{};
            }
            batch.reserve(request.ranges.size());
            mappings.reserve(request.ranges.size());
            for (const auto& range : request.ranges) {
                HipTransport::MappedRange mapped;
                if (hip->mapRemoteRange(
                        request.staging_address + range.staging_offset,
                        range.length, segment, mapped) != 0)
                    return std::optional<uint64_t>{};
                void* host = reinterpret_cast<void*>(range.address);
                void* peer = reinterpret_cast<void*>(mapped.address);
                mappings.push_back(std::move(mapped));
                if (request.write)
                    batch.push_back({host, peer, range.length});
                else
                    batch.push_back({peer, host, range.length});
                bytes += range.length;
            }
        }
        relay_phase_trace::Timer timer(trace.enabled ? &trace.one_hop_copy_ns
                                                     : nullptr);
        auto* hip_staging = dynamic_cast<HipRelayStaging*>(&staging);
        const bool copied =
            hip_staging ? hip_staging->copyOwnerOneHop(
                              batch, options_.owner_one_hop_buffers_ready,
                              request.direct)
                        : staging.copyBatch(batch);
        if (!copied) return tl::unexpected(ErrorCode::TRANSFER_FAIL);
        return std::optional<uint64_t>{bytes};
#else
        (void)segment;
        (void)request;
        (void)staging;
        (void)trace;
        return std::optional<uint64_t>{};
#endif
    }

    // Moves the pieces between this client's slot and the peer's, and
    // returns once the engine has finished with all of them.
    bool runEngine(SegmentHandle segment, const std::vector<Piece>& pieces,
                   TransferRequest::OpCode opcode,
                   uint64_t* elapsed_ns = nullptr) {
        relay_phase_trace::Timer timer(elapsed_ns);
        std::vector<TransferRequest> requests;
        requests.reserve(pieces.size());
        for (const auto& piece : pieces) {
            TransferRequest request;
            request.opcode = opcode;
            request.source = piece.slot;
            request.target_id = segment;
            request.target_offset = piece.staging;
            request.length = piece.length;
            requests.push_back(request);
        }
        const BatchID batch = engine_->allocateBatchID(requests.size());
        if (batch == INVALID_BATCH_ID) return false;
        if (!engine_->submitTransfer(batch, requests).ok()) {
            (void)engine_->freeBatchID(batch);
            return false;
        }
        bool ok = true;
        for (size_t i = 0; i < requests.size(); ++i) {
            for (size_t spins = 0;; ++spins) {
                TransferStatus status;
                if (!engine_->getTransferStatus(batch, i, status).ok()) {
                    ok = false;
                    break;
                }
                if (status.s == TransferStatusEnum::COMPLETED) break;
                if (status.s == TransferStatusEnum::FAILED ||
                    status.s == TransferStatusEnum::CANCELED ||
                    status.s == TransferStatusEnum::INVALID ||
                    status.s == TransferStatusEnum::TIMEOUT) {
                    ok = false;
                    break;
                }
                if (spins < 200)
                    std::this_thread::yield();
                else
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        (void)engine_->freeBatchID(batch);
        return ok;
    }

    Response serve(const Request& request, relay_phase_trace::Owner& trace) {
        // Held for the whole request: removeRegion waits for it.
        RegionUse regions(*this);
        const bool in_regions = [&] {
            relay_phase_trace::Timer timer(
                trace.enabled ? &trace.regions_lock_ns : nullptr);
            return regions.acquire(request.ranges);
        }();
        if (!in_regions)
            return {false, "range outside the mounted host segments"};
        {
            relay_phase_trace::Timer timer(
                trace.enabled ? &trace.validate_lookup_ns : nullptr);
            for (const auto& range : request.ranges) {
                if (range.staging_offset > UINT64_MAX - request.staging_address)
                    return {false, "bad staging offset"};
            }
            // The middle hop runs from here, so this side needs the device link
            // to the requester as well. Host staging (tests only) has none.
            if (!options_.host_staging && !relayable(lookup(request.segment)))
                return {false, "no device link to " + request.segment};
            // A direct request names buffers of the requester, which have to be
            // device memory this side reaches. Host staging (tests only)
            // reaches every registered buffer over the engine.
            if (request.direct && !options_.host_staging &&
                !directReachable(request))
                return {false, "cannot open the requester's buffers", true};
        }
        const SegmentHandle segment = [&] {
            relay_phase_trace::Timer timer(
                trace.enabled ? &trace.open_segment_ns : nullptr);
            return engine_->openSegment(request.segment);
        }();
        if (segment == static_cast<SegmentHandle>(ERR_INVALID_ARGUMENT))
            return {false, "cannot open segment " + request.segment};
        const auto slot = [&] {
            relay_phase_trace::Timer timer(trace.enabled ? &trace.slot_wait_ns
                                                         : nullptr);
            return inbound_.acquire();
        }();
        if (!slot) return {false, "no staging slot"};
        char* const base = slot->base;
        DeviceRelayStaging& staging = *stagings_[slot->device];

        // One hop: the host segment straight to or from the requester's slot
        // as mapped here. The slot taken above only picks the device and
        // keeps the number of requests served at once where it was.
        if (trace.enabled) trace.device = staging.deviceId();
        auto served = [&] {
            RELAY_COPY_TRACE_SCOPE("onehop", request);
            return serveOneHop(segment, request, staging, trace);
        }();
        if (!served) {
            // HIP copy failures reach here only after the stream settles.
            // Unknown completion keeps serve and its region guard active.
            inbound_.release(*slot);
            return {false, "one-hop staging copy failed"};
        }
        if (served->has_value()) {
            if (trace.enabled) {
                trace.one_hop = true;
                ++trace.rounds;
            }
            inbound_.release(*slot);
            served_bytes_ += **served;
            device_bytes_[slot->device] += **served;
            ++one_hop_requests_;
            return {true, {}};
        }

        Response response{true, {}};
        uint64_t bytes = 0;
        size_t index = 0;
        uint64_t done = 0;
        std::vector<Piece> pieces;
        while (response.ok && index < request.ranges.size()) {
            if (trace.enabled) ++trace.rounds;
            // Requests larger than a slot go through it in several rounds.
            pieces.clear();
            uint64_t used = 0;
            while (index < request.ranges.size() &&
                   used < options_.slot_bytes) {
                const auto& range = request.ranges[index];
                const uint64_t take = std::min<uint64_t>(
                    range.length - done, options_.slot_bytes - used);
                pieces.push_back(
                    {base + used, range.address + done,
                     request.staging_address + range.staging_offset + done,
                     take});
                used += take;
                done += take;
                if (done == range.length) {
                    ++index;
                    done = 0;
                }
            }
            RELAY_COPY_TRACE_SCOPE("owner-slot", request);
            if (request.write) {
                if (!runEngine(segment, pieces, TransferRequest::READ,
                               trace.enabled ? &trace.engine_ns : nullptr)) {
                    response = {false, "transfer from the requester failed"};
                    break;
                }
                if (!copyPieces(staging, pieces, /*to_slot=*/false,
                                trace.enabled ? &trace.copy_ns : nullptr))
                    response = {false, "copy to host memory failed"};
            } else {
                if (!copyPieces(staging, pieces, /*to_slot=*/true,
                                trace.enabled ? &trace.copy_ns : nullptr))
                    response = {false, "copy from host memory failed"};
                if (response.ok &&
                    !runEngine(segment, pieces, TransferRequest::WRITE,
                               trace.enabled ? &trace.engine_ns : nullptr))
                    response = {false, "transfer to the requester failed"};
            }
            bytes += used;
        }
        inbound_.release(*slot);
        if (response.ok) {
            served_bytes_ += bytes;
            device_bytes_[slot->device] += bytes;
        }
        return response;
    }

    static bool inside(const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                       uint64_t address, uint64_t length) {
        for (const auto& [base, size] : ranges) {
            if (address >= base && length <= size &&
                address - base <= size - length)
                return true;
        }
        return false;
    }

    // Whether every range of a direct request lies in a device buffer of the
    // requester this client reaches over the device link. A miss looks the
    // requester up afresh once: it may have registered the buffer since.
    bool directReachable(const Request& request) {
        auto covered = [&request](const CachedPeer& known) {
            if (!known.peer) return false;
            for (const auto& range : request.ranges) {
                if (!inside(known.peer->direct_ranges, range.staging_offset,
                            range.length))
                    return false;
            }
            return true;
        };
        return covered(lookup(request.segment)) ||
               covered(lookup(request.segment, /*fresh=*/true));
    }

    // ---- requester: this client starts the transfer -----------------------

    // The peer's device buffers and relay service; an empty rpc_endpoint
    // when it runs no relay or this client has no device link to it.
    // `fresh` fetches the segment's descriptor again.
    std::optional<Peer> resolveFromSegment(const std::string& endpoint,
                                           bool fresh) {
        const SegmentHandle segment = engine_->openSegment(endpoint);
        if (segment == static_cast<SegmentHandle>(ERR_INVALID_ARGUMENT))
            return std::nullopt;
        const auto desc =
            engine_->getMetadata()->getSegmentDescByID(segment, fresh);
        if (!desc) return std::nullopt;
        Peer peer;
        bool unlinked = false;
        for (const auto& buffer : desc->buffers) {
            // Host buffers carry no share handle.
            if (buffer.shm_name.empty()) continue;
            peer.device_ranges.emplace_back(buffer.addr, buffer.length);
            const bool linked = deviceLinked(*desc, buffer, segment_name_);
            if (linked)
                peer.direct_ranges.emplace_back(buffer.addr, buffer.length);
            if (!std::string_view(buffer.name)
                     .starts_with(kDeviceRelayLocationPrefix))
                continue;
            if (!linked) {
                unlinked = true;
                continue;
            }
            peer.rpc_endpoint =
                buffer.name.substr(kDeviceRelayLocationPrefix.size());
        }
        if (unlinked) {
            peer.rpc_endpoint.clear();
            return peer;
        }
        // Host staging (tests only) is a host buffer like any other, which
        // names no relay: the configuration does.
        if (peer.rpc_endpoint.empty() && options_.host_staging) {
            auto it = options_.peers.find(endpoint);
            if (it == options_.peers.end())
                it = options_.peers.find(std::string(hostOf(endpoint)));
            if (it != options_.peers.end()) peer.rpc_endpoint = it->second;
        }
        return peer;
    }

    // `fresh` looks again even while what is known has not expired; it
    // replaces what is known of the peer's memory and relay, not whether it
    // is left alone.
    CachedPeer lookup(const std::string& endpoint, bool fresh = false) {
        PeerResolver resolver;
        {
            std::lock_guard<std::mutex> lock(peers_mutex_);
            auto it = peers_.find(endpoint);
            if (!fresh && it != peers_.end() &&
                std::chrono::steady_clock::now() < it->second.expires)
                return it->second;
            resolver = resolver_;
        }
        // Not under the lock: opening a segment can go to the network.
        CachedPeer known;
        known.peer =
            resolver ? resolver(endpoint) : resolveFromSegment(endpoint, fresh);
        known.expires = std::chrono::steady_clock::now() + options_.peer_retry;
        std::lock_guard<std::mutex> lock(peers_mutex_);
        auto it = peers_.find(endpoint);
        if (fresh && it != peers_.end() &&
            std::chrono::steady_clock::now() < it->second.expires) {
            it->second.peer = known.peer;
            return it->second;
        }
        peers_[endpoint] = known;
        return known;
    }

    // Leaves the peer alone for a while: without strict mode the engine
    // carries its transfers. What is known of its device memory stays.
    void suspend(const std::string& endpoint) {
        std::lock_guard<std::mutex> lock(peers_mutex_);
        auto& known = peers_[endpoint];
        known.suspended = true;
        known.expires = std::chrono::steady_clock::now() + options_.peer_retry;
    }

    // The peer cannot open this client's buffers: rounds to it go through a
    // slot until what is known of it expires.
    void refuseDirect(const std::string& endpoint) {
        std::lock_guard<std::mutex> lock(peers_mutex_);
        auto it = peers_.find(endpoint);
        if (it != peers_.end()) it->second.direct_refused = true;
    }

    // `direct_refused`, for a direct request: the owner cannot open the
    // buffers it names, and did nothing.
    Outcome call(const std::string& rpc_endpoint, const Request& request,
                 Clients& clients, relay_phase_trace::Round& trace,
                 bool* direct_refused = nullptr) {
        relay_phase_trace::RpcTimer timer(trace, request.sequence,
                                          request.direct);
        auto& client = clients[rpc_endpoint];
        if (!client) {
            client = std::make_unique<coro_rpc::coro_rpc_client>(
                GetStoreRpcClientIoContextPool().get_executor());
            auto error =
                async_simple::coro::syncAwait(client->connect(rpc_endpoint));
            if (error.val()) {
                LOG(WARNING) << "Device relay cannot reach " << rpc_endpoint
                             << ": " << error.message();
                clients.erase(rpc_endpoint);
                return Outcome::kRedo;
            }
        }
        auto result = async_simple::coro::syncAwait(
            client->call_for<&Impl::transfer>(options_.rpc_timeout, request));
        if (!result) {
            LOG(WARNING) << "Device relay request to " << rpc_endpoint
                         << " failed: " << result.error().msg;
            clients.erase(rpc_endpoint);
            return Outcome::kUnknown;
        }
        if (!result->owner.empty()) {
            std::lock_guard<std::mutex> lock(peers_mutex_);
            owners_[rpc_endpoint] = result->owner;
        }
        if (!result->ok && result->direct_failed && direct_refused) {
            VLOG(1) << "Device relay: " << rpc_endpoint
                    << " cannot serve directly: " << result->error;
            *direct_refused = true;
            return Outcome::kRedo;
        }
        if (!result->ok) {
            LOG(WARNING) << "Device relay request refused by " << rpc_endpoint
                         << ": " << result->error;
            return Outcome::kRedo;
        }
        return Outcome::kDone;
    }

    // After a lost reply: true once the peer confirms the request is not
    // running and will not start.
    bool fencePeer(const std::string& rpc_endpoint, uint64_t sequence,
                   uint64_t* elapsed_ns = nullptr) {
        relay_phase_trace::Timer timer(elapsed_ns);
        const auto timeout =
            std::max(options_.rpc_timeout, std::chrono::milliseconds(1000));
        for (int attempt = 0; attempt < 3; ++attempt) {
            coro_rpc::coro_rpc_client client(
                GetStoreRpcClientIoContextPool().get_executor());
            auto error =
                async_simple::coro::syncAwait(client.connect(rpc_endpoint));
            if (error.val()) continue;
            auto fenced = async_simple::coro::syncAwait(
                client.call_for<&Impl::fence>(timeout, requester_, sequence));
            if (fenced && *fenced) return true;
        }
        return false;
    }

    // One round with the peer: stages what the pieces describe in `slot`,
    // has the peer move it, and for a read copies it out again.
    Outcome exchange(const Slot& slot, const std::string& endpoint,
                     const Peer& peer, const Request& request,
                     const std::vector<Piece>& pieces, Clients& clients,
                     relay_phase_trace::Round& trace, bool source_ready,
                     bool destination_ready) {
        DeviceRelayStaging& staging = *stagings_[slot.device];
        RELAY_COPY_TRACE_SCOPE("requester-slot", request);
        if (request.write &&
            !copyPieces(staging, pieces, /*to_slot=*/true,
                        trace.enabled ? &trace.copy_in_ns : nullptr,
                        source_ready && !request.direct))
            return Outcome::kRedo;
        Outcome outcome = call(peer.rpc_endpoint, request, clients, trace);
        if (outcome == Outcome::kUnknown &&
            fencePeer(peer.rpc_endpoint, request.sequence,
                      trace.enabled ? &trace.fence_ns : nullptr))
            outcome = Outcome::kRedo;
        if (outcome != Outcome::kDone) {
            suspend(endpoint);
            return outcome;
        }
        if (!request.write &&
            !copyPieces(staging, pieces, /*to_slot=*/false,
                        trace.enabled ? &trace.copy_out_ns : nullptr, false,
                        destination_ready && !request.direct))
            return Outcome::kRedo;
        return Outcome::kDone;
    }

    // Where a round for a buffer on `device` stages: a slot on that device,
    // so the copy between them stays on it.
    std::optional<size_t> slotDevice(int32_t device) const {
        if (device < 0) return std::nullopt;
        auto it = staging_of_device_.find(device);
        if (it == staging_of_device_.end()) return std::nullopt;
        return it->second;
    }

    size_t roundsInFlight() const {
        return std::max<size_t>(1, options_.max_rounds_in_flight);
    }

    // Whether two transfers of an operation write the same bytes: the
    // peer's host memory for a write, local memory for a read. Their rounds
    // then run in order, so that the last write wins as it would on the
    // transfer engine.
    static bool writesOverlap(const std::vector<DeviceRelayTransfer>& transfers,
                              bool write) {
        struct Span {
            std::string_view endpoint;
            uint64_t begin;
            uint64_t end;
        };
        std::vector<Span> spans;
        spans.reserve(transfers.size());
        for (const auto& transfer : transfers) {
            if (transfer.length == 0) continue;
            const uint64_t begin =
                write ? transfer.remote
                      : reinterpret_cast<uint64_t>(transfer.local);
            spans.push_back({write ? std::string_view(transfer.endpoint)
                                   : std::string_view(),
                             begin, begin + transfer.length});
        }
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return a.endpoint != b.endpoint ? a.endpoint < b.endpoint
                                            : a.begin < b.begin;
        });
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].endpoint == spans[i - 1].endpoint &&
                spans[i].begin < spans[i - 1].end)
                return true;
            // The furthest end so far, for the next span to clear.
            if (spans[i].endpoint == spans[i - 1].endpoint)
                spans[i].end = std::max(spans[i].end, spans[i - 1].end);
        }
        return false;
    }

    // Whether [address, address + length) lies in one buffer this client
    // registered with a share handle: device memory a peer may open. With
    // host staging (tests only), in any registered buffer.
    bool directLocal(const TransferMetadata::SegmentDesc& local,
                     const void* address, uint64_t length) const {
        const uint64_t begin = reinterpret_cast<uint64_t>(address);
        for (const auto& buffer : local.buffers) {
            if (begin < buffer.addr || length > buffer.length ||
                begin - buffer.addr > buffer.length - length)
                continue;
            return options_.host_staging || !buffer.shm_name.empty();
        }
        return false;
    }

    // Cuts an operation into rounds: what fits one slot, for one peer.
    std::shared_ptr<Job> plan(Operation op) {
        auto job = std::make_shared<Job>();
        job->op = std::move(op);
        auto* trace = job->op.trace.get();
        const auto plan_begin = relay_phase_trace::Now(trace != nullptr);
        const auto& transfers = job->op.transfers;
        job->devices.assign(transfers.size(), -1);
        if (options_.device_source) {
            for (size_t i = 0; i < transfers.size(); ++i) {
                job->devices[i] =
                    stagings_.front()->deviceOf(transfers[i].local);
                job->device_source = job->device_source || job->devices[i] >= 0;
            }
        }
        // Device buffers a peer may open itself.
        std::vector<char> direct(transfers.size(), 0);
        if (options_.direct && job->device_source) {
            const auto local =
                engine_->getMetadata()->getSegmentDescByID(LOCAL_SEGMENT_ID);
            for (size_t i = 0; local && i < transfers.size(); ++i) {
                direct[i] = job->devices[i] >= 0 &&
                            directLocal(*local, transfers[i].local,
                                        transfers[i].length);
            }
        }
        size_t index = 0;
        uint64_t done = 0;
        while (index < transfers.size()) {
            const std::string& endpoint = transfers[index].endpoint;
            Round round;
            round.transfer = index;
            round.direct = true;
            while (index < transfers.size() &&
                   round.bytes < options_.slot_bytes &&
                   transfers[index].endpoint == endpoint) {
                const auto& transfer = transfers[index];
                const uint64_t take = std::min<uint64_t>(
                    transfer.length - done, options_.slot_bytes - round.bytes);
                if (take > 0) {
                    round.pieces.push_back(
                        {round.bytes,
                         reinterpret_cast<uint64_t>(transfer.local) + done,
                         transfer.remote + done, take});
                    round.direct = round.direct && direct[index];
                }
                round.bytes += take;
                done += take;
                if (done == transfer.length) {
                    ++index;
                    done = 0;
                }
            }
            if (!round.pieces.empty()) job->rounds.push_back(std::move(round));
        }
        job->bound =
            writesOverlap(transfers, job->op.write) ? 1 : roundsInFlight();
        if (trace) {
            trace->plan_done_ns = relay_phase_trace::Now(true);
            trace->plan_ns =
                relay_phase_trace::Elapsed(plan_begin, trace->plan_done_ns);
            trace->rounds_planned = job->rounds.size();
            trace->bound = job->bound;
        }
        return job;
    }

    // A round straight between the peer's slot and this client's buffers,
    // which the peer opens over the device link: no slot and no copy here.
    // `refused` when the peer cannot open them; nothing moved then.
    Outcome directRound(const Job& job, const Round& round,
                        const std::string& endpoint, const Peer& peer,
                        Clients& clients, bool& refused,
                        relay_phase_trace::Round& trace) {
        Request request{requester_, ++sequence_, job.op.write, segment_name_,
                        0,          {},          true};
        request.ranges.reserve(round.pieces.size());
        for (const auto& piece : round.pieces)
            request.ranges.push_back({piece.local, piece.remote, piece.length});
        Outcome outcome =
            call(peer.rpc_endpoint, request, clients, trace, &refused);
        if (refused) return Outcome::kRedo;
        if (outcome == Outcome::kUnknown) {
            outcome = fencePeer(peer.rpc_endpoint, request.sequence,
                                trace.enabled ? &trace.fence_ns : nullptr)
                          ? Outcome::kRedo
                          : settleLostDirect(
                                peer.rpc_endpoint, request.sequence,
                                ownerOf(peer.rpc_endpoint),
                                trace.enabled ? &trace.fence_ns : nullptr);
        }
        if (outcome != Outcome::kDone) suspend(endpoint);
        return outcome;
    }

    // A direct request whose reply was lost and that the owner could not be
    // made to fence: the owner may still read or write the caller's
    // buffers, and there is no slot of this client to retire instead. So
    // the operation does not end yet: the request is fenced again, with
    // backoff, until the owner confirms it is over (kRedo), or the master no
    // longer counts the owner (its segment unmounted, as once its client's
    // TTL expired), or this relay stops. Only then does it fail (kUnknown).
    Outcome settleLostDirect(const std::string& rpc_endpoint, uint64_t sequence,
                             const std::string& owner,
                             uint64_t* elapsed_ns = nullptr) {
        relay_phase_trace::Timer timer(elapsed_ns);
        auto delay = kFirstFenceBackoff;
        for (uint64_t attempt = 1;; ++attempt) {
            if (ownerGone(owner)) {
                LOG(ERROR) << "Device relay: the master no longer counts "
                           << owner << " (" << rpc_endpoint
                           << "); its direct request " << sequence
                           << " fails after " << attempt << " fence attempt(s)";
                return Outcome::kUnknown;
            }
            if (attempt == 1 || attempt % 10 == 0) {
                LOG(WARNING)
                    << "Device relay cannot fence direct request " << sequence
                    << " at " << rpc_endpoint << " (owner " << owner
                    << "), attempt " << attempt << "; the operation waits";
            }
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                if (queue_cv_.wait_for(lock, delay,
                                       [this] { return stopping_; })) {
                    LOG(ERROR) << "Device relay stopping with direct request "
                               << sequence << " at " << rpc_endpoint
                               << " unfenced; its operation fails";
                    return Outcome::kUnknown;
                }
            }
            if (fencePeer(rpc_endpoint, sequence)) return Outcome::kRedo;
            delay = std::min(delay * 2, kLastFenceBackoff);
        }
    }

    // Whether the master no longer counts the client whose segments are
    // named `owner`. Unknown owners, and a relay without the hook, count as
    // present.
    bool ownerGone(const std::string& owner) {
        OwnerLiveness liveness;
        {
            std::lock_guard<std::mutex> lock(peers_mutex_);
            liveness = liveness_;
        }
        return !owner.empty() && liveness && !liveness(owner);
    }

    // The owner a relay endpoint named in its replies; empty until one came.
    std::string ownerOf(const std::string& rpc_endpoint) {
        std::lock_guard<std::mutex> lock(peers_mutex_);
        auto it = owners_.find(rpc_endpoint);
        return it == owners_.end() ? std::string() : it->second;
    }

    // One round. Directly when its buffers allow it and the peer can open
    // them; else through a slot here: the staging copies and the peer's
    // part. A slot for every round rather than for the operation, so that
    // one large transfer goes over all devices too; a device buffer keeps
    // to its own device while that has a slot free. A direct round also
    // needs the peer's owner name, which its replies carry: the first round
    // to a peer goes through a slot.
    Outcome runRound(const Job& job, const Round& round, Clients& clients,
                     relay_phase_trace::Round& trace) {
        relay_phase_trace::Timer wall(trace.enabled ? &trace.wall_ns : nullptr);
        const std::string& endpoint = job.op.transfers[round.transfer].endpoint;
        const CachedPeer known = [&] {
            relay_phase_trace::Timer timer(trace.enabled ? &trace.lookup_ns
                                                         : nullptr);
            return lookup(endpoint);
        }();
        if (!relayable(known)) return Outcome::kRedo;
        if (round.direct && !known.direct_refused &&
            !ownerOf(known.peer->rpc_endpoint).empty()) {
            bool refused = false;
            const Outcome outcome = directRound(
                job, round, endpoint, *known.peer, clients, refused, trace);
            if (!refused) {
                if (outcome == Outcome::kDone) ++direct_rounds_;
                return outcome;
            }
            refuseDirect(endpoint);
        }
        const auto slot = [&] {
            relay_phase_trace::Timer timer(trace.enabled ? &trace.slot_wait_ns
                                                         : nullptr);
            return outbound_.acquire(slotDevice(job.devices[round.transfer]));
        }();
        if (!slot) return Outcome::kRedo;
        Request request{requester_,
                        ++sequence_,
                        job.op.write,
                        segment_name_,
                        reinterpret_cast<uint64_t>(slot->base),
                        {}};
        std::vector<Piece> pieces;
        request.ranges.reserve(round.pieces.size());
        pieces.reserve(round.pieces.size());
        for (const auto& piece : round.pieces) {
            request.ranges.push_back(
                {piece.offset, piece.remote, piece.length});
            pieces.push_back(
                {slot->base + piece.offset, piece.local, 0, piece.length});
        }
        const Outcome outcome =
            exchange(*slot, endpoint, *known.peer, request, pieces, clients,
                     trace, job.op.source_ready, job.op.destination_ready);
        if (outcome == Outcome::kUnknown) {
            // The peer could not be fenced and may still read or write the
            // slot, so it stays out of use.
            outbound_.retire();
            ++retired_slots_;
            LOG(ERROR) << "Device relay retired a staging slot on device "
                       << stagings_[slot->device]->deviceId()
                       << ": the outcome of a request is unknown";
        } else {
            outbound_.release(*slot);
        }
        if (outcome == Outcome::kDone) {
            device_bytes_[slot->device] += round.bytes;
            ++slot_rounds_;
        }
        return outcome;
    }

    // Completes an operation none of whose rounds is running any more.
    void finish(Job& job) {
        ErrorCode result = ErrorCode::TRANSFER_FAIL;
        switch (job.outcome) {
            case Outcome::kDone:
                ++relayed_ops_;
                relayed_bytes_ += job.bytes;
                if (job.device_source) ++device_source_ops_;
                result = ErrorCode::OK;
                break;
            case Outcome::kRedo:
                if (options_.strict) {
                    // The engine could take it over the network.
                    ++failed_ops_;
                    refuse(Refusal::kRelayFailed,
                           job.op.transfers.empty()
                               ? std::string()
                               : job.op.transfers.front().endpoint);
                    result = ErrorCode::UNAVAILABLE_IN_CURRENT_MODE;
                } else if (job.op.fallback) {
                    ++fallback_ops_;
                    if (job.op.trace) job.op.trace->fallback = true;
                    relay_phase_trace::Timer timer(
                        job.op.trace ? &job.op.trace->fallback_ns : nullptr);
                    result = job.op.fallback();
                } else {
                    ++failed_ops_;
                }
                break;
            case Outcome::kUnknown:
                // Redoing it could race with the peer finishing late.
                ++failed_ops_;
                break;
        }
        job.op.state->set_completed(
            result, job.op.trace ? &job.op.trace->completed_ns : nullptr);
        if (job.op.trace) {
            auto& trace = *job.op.trace;
            trace.result = static_cast<int>(result);
            relay_phase_trace::Emit(trace);
        }
    }

    // A round to run, of the oldest operation under way that may start one:
    // operations finish in about the order they came. Under queue_mutex_.
    std::pair<std::shared_ptr<Job>, size_t> takeRound() {
        for (const auto& job : jobs_) {
            if (job->outcome != Outcome::kDone ||
                job->next == job->rounds.size() || job->running >= job->bound)
                continue;
            if (job->op.trace) {
                auto& trace = *job->op.trace;
                if (job->running == 0) {
                    trace.scheduler_idle_ns += relay_phase_trace::Elapsed(
                        trace.idle_begin_ns, relay_phase_trace::Now(true));
                    trace.idle_begin_ns = 0;
                }
                if (job->running == 0) ++traced_running_operations_;
                ++traced_running_rounds_;
                trace.dispatch_running_operations_max =
                    std::max<uint64_t>(trace.dispatch_running_operations_max,
                                       traced_running_operations_);
                trace.dispatch_running_rounds_max = std::max<uint64_t>(
                    trace.dispatch_running_rounds_max, traced_running_rounds_);
                ++trace.rounds_started;
                trace.peak_concurrent =
                    std::max<uint64_t>(trace.peak_concurrent, job->running + 1);
            }
            ++job->running;
            if (job->running > peak_rounds_in_flight_.load())
                peak_rounds_in_flight_ = job->running;
            return {job, job->next++};
        }
        return {nullptr, 0};
    }

    // Workers run rounds of the operations under way, and start the next
    // operation when none of those may start another round. They leave once
    // stopping, with nothing queued or under way.
    void workerLoop() {
        Clients clients;
        std::unique_lock<std::mutex> lock(queue_mutex_);
        while (true) {
            if (auto [job, index] = takeRound(); job) {
                lock.unlock();
                const Round& round = job->rounds[index];
                relay_phase_trace::Round trace;
                trace.enabled = job->op.trace != nullptr;
                const Outcome outcome = runRound(*job, round, clients, trace);
                ++rounds_;
                const auto round_return_ns =
                    relay_phase_trace::Now(trace.enabled);
                lock.lock();
                if (trace.enabled)
                    trace.completion_lock_wait_ns = relay_phase_trace::Elapsed(
                        round_return_ns, relay_phase_trace::Now(true));
                if (job->op.trace) {
                    --traced_running_rounds_;
                    if (job->running == 1) --traced_running_operations_;
                    job->op.trace->Add(trace);
                    ++job->op.trace->rounds_completed;
                    job->op.trace->rounds_succeeded +=
                        outcome == Outcome::kDone;
                }
                --job->running;
                if (outcome == Outcome::kDone)
                    job->bytes += round.bytes;
                else if (outcome > job->outcome)
                    job->outcome = outcome;
                const bool ended =
                    job->running == 0 && (job->outcome != Outcome::kDone ||
                                          job->next == job->rounds.size());
                if (!ended && job->running == 0 && job->op.trace)
                    job->op.trace->idle_begin_ns = relay_phase_trace::Now(true);
                if (ended) {
                    std::erase(jobs_, job);
                    lock.unlock();
                    finish(*job);
                    lock.lock();
                }
                // Another round may start, or the last one has ended.
                queue_cv_.notify_all();
                continue;
            }
            if (!queue_.empty()) {
                Operation op = std::move(queue_.front());
                queue_.pop_front();
                if (op.trace)
                    op.trace->queue_ns = relay_phase_trace::Elapsed(
                        op.trace->submit_ns, relay_phase_trace::Now(true));
                lock.unlock();
                // Not under the lock: finding the devices of the buffers can
                // take a while.
                auto job = plan(std::move(op));
                if (job->rounds.empty()) {
                    finish(*job);
                    lock.lock();
                    continue;
                }
                lock.lock();
                if (job->op.trace) {
                    const auto now = relay_phase_trace::Now(true);
                    job->op.trace->plan_publish_wait_ns =
                        relay_phase_trace::Elapsed(job->op.trace->plan_done_ns,
                                                   now);
                    job->op.trace->idle_begin_ns = now;
                }
                jobs_.push_back(std::move(job));
                queue_cv_.notify_all();
                continue;
            }
            if (stopping_ && jobs_.empty()) return;
            queue_cv_.wait(lock);
        }
    }

    std::shared_ptr<TransferEngine> engine_;
    // One buffer for each device, and the bytes staged in it.
    std::vector<std::unique_ptr<DeviceRelayStaging>> stagings_;
    std::vector<std::atomic<uint64_t>> device_bytes_;
    // Index in `stagings_` by device id.
    std::unordered_map<int32_t, size_t> staging_of_device_;
    const DeviceRelayOptions options_;
    const std::string segment_name_;
    const std::string requester_;
    std::atomic<uint64_t> sequence_{0};
    std::string advertised_host_;
    std::string endpoint_;
    std::atomic<bool> registered_{false};

    SlotPool outbound_;
    SlotPool inbound_;

    static constexpr std::chrono::seconds kRegionWaitLogInterval{10};
    std::mutex regions_mutex_;
    std::condition_variable regions_cv_;
    std::map<uint64_t, Region> regions_;

    std::mutex requests_mutex_;
    std::condition_variable requests_cv_;
    std::unordered_map<std::string, Requests> requests_;

    std::mutex peers_mutex_;
    std::unordered_map<std::string, CachedPeer> peers_;
    PeerResolver resolver_;
    OwnerLiveness liveness_;
    // The owner name each relay endpoint gave in its replies.
    std::unordered_map<std::string, std::string> owners_;

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<Operation> queue_;
    // Operations whose rounds are running, oldest first.
    std::deque<std::shared_ptr<Job>> jobs_;
    bool stopping_ = true;
    // Diagnostic dispatch state only, under the existing queue mutex.
    uint64_t traced_running_rounds_ = 0;
    uint64_t traced_running_operations_ = 0;
    std::vector<std::thread> workers_;

    std::unique_ptr<coro_rpc::coro_rpc_server> server_;
    std::unique_ptr<RpcWorkerPool> transfer_pool_;
    std::unique_ptr<RpcWorkerPool> fence_pool_;

    std::atomic<uint64_t> relayed_ops_{0};
    std::atomic<uint64_t> relayed_bytes_{0};
    std::atomic<uint64_t> fallback_ops_{0};
    std::atomic<uint64_t> failed_ops_{0};
    std::atomic<uint64_t> served_requests_{0};
    std::atomic<uint64_t> served_bytes_{0};
    std::atomic<uint64_t> rejected_requests_{0};
    std::atomic<uint64_t> retired_slots_{0};
    std::atomic<uint64_t> device_source_ops_{0};
    std::atomic<uint64_t> rounds_{0};
    std::atomic<uint64_t> peak_rounds_in_flight_{0};
    std::atomic<uint64_t> direct_rounds_{0};
    std::atomic<uint64_t> slot_rounds_{0};
    std::atomic<uint64_t> served_direct_requests_{0};
    std::array<std::atomic<uint64_t>, kRefusals> refused_{};
    // When a refusal was last logged, by reason; 0 for never.
    std::array<std::atomic<int64_t>, kRefusals> last_refusal_log_ms_{};
    std::atomic<uint64_t> one_hop_requests_{0};
};

DeviceRelay::DeviceRelay(
    std::shared_ptr<TransferEngine> engine,
    std::vector<std::unique_ptr<DeviceRelayStaging>> stagings,
    DeviceRelayOptions options, std::string segment_name)
    : impl_(std::make_unique<Impl>(std::move(engine), std::move(stagings),
                                   options, std::move(segment_name))) {}

DeviceRelay::~DeviceRelay() = default;

bool DeviceRelay::start(const std::string& listen_address,
                        const std::string& advertised_host, uint16_t port) {
    return impl_->start(listen_address, advertised_host, port);
}

const std::string& DeviceRelay::endpoint() const { return impl_->endpoint(); }

void DeviceRelay::stop() { impl_->stop(); }

void DeviceRelay::addRegion(void* base, size_t bytes) {
    impl_->addRegion(base, bytes);
}

void DeviceRelay::removeRegion(void* base) { impl_->removeRegion(base); }

void DeviceRelay::setPeerResolver(PeerResolver resolver) {
    impl_->setPeerResolver(std::move(resolver));
}

void DeviceRelay::setOwnerLiveness(OwnerLiveness liveness) {
    impl_->setOwnerLiveness(std::move(liveness));
}

DeviceRelay::Route DeviceRelay::route(const std::string& endpoint,
                                      uint64_t remote, uint64_t length,
                                      const std::vector<Slice>& slices,
                                      Refusal* reason) {
    return impl_->route(endpoint, remote, length, slices, reason);
}

bool DeviceRelay::eligible(const std::string& endpoint, uint64_t remote,
                           uint64_t length, const std::vector<Slice>& slices) {
    return impl_->route(endpoint, remote, length, slices, nullptr) ==
           Route::kRelay;
}

bool DeviceRelay::strict() const { return impl_->strict(); }

size_t DeviceRelay::slotBytes() const { return impl_->slotBytes(); }

void DeviceRelay::refuse(Refusal reason, const std::string& endpoint) {
    impl_->refuse(reason, endpoint);
}

std::shared_ptr<OperationState> DeviceRelay::submit(
    std::vector<DeviceRelayTransfer> transfers, TransferRequest::OpCode opcode,
    Fallback fallback) {
    return submit(std::move(transfers), opcode, std::move(fallback), false);
}

std::shared_ptr<OperationState> DeviceRelay::submit(
    std::vector<DeviceRelayTransfer> transfers, TransferRequest::OpCode opcode,
    Fallback fallback, bool source_ready) {
    return submit(std::move(transfers), opcode, std::move(fallback),
                  source_ready, false);
}

std::shared_ptr<OperationState> DeviceRelay::submit(
    std::vector<DeviceRelayTransfer> transfers, TransferRequest::OpCode opcode,
    Fallback fallback, bool source_ready, bool destination_ready) {
    return impl_->submit(std::move(transfers), opcode, std::move(fallback),
                         source_ready, destination_ready);
}

DeviceRelayStats DeviceRelay::stats() const { return impl_->stats(); }

}  // namespace mooncake::store
