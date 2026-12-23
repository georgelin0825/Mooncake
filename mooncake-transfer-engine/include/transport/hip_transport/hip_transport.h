// Copyright(C) 2025 Advanced Micro Devices, Inc. All rights reserved.

#ifndef HIP_TRANSPORT_H_
#define HIP_TRANSPORT_H_

#include <hip/hip_runtime.h>

#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <utility>

#include "common/hash_utils.h"
#include "topology.h"
#include "transfer_metadata.h"
#include "transport/transport.h"
#include "transport/hip_transport/hip_mapping_trace.h"
#include "transport/hip_transport/event_pool.h"
#include "transport/hip_transport/stream_pool.h"

namespace mooncake {

class TransferMetadata;

// GPU-to-GPU transport over mapped device memory. Each registered buffer is
// shared as one of (see hip_share_handle.h):
//   - HIP IPC handle (hipMalloc memory, same host),
//   - POSIX fd (VMM memory with MC_USE_HIP_IPC=0, same host),
//   - fabric handle (VMM memory exportable as hipMemHandleTypeFabric),
//     reachable from any host in the same UALink vPOD.
class HipTransport : public Transport {
   public:
    HipTransport();

    ~HipTransport();

    Status submitTransfer(BatchID batch_id,
                          const std::vector<TransferRequest>& entries) override;

    Status submitTransferTask(
        const std::vector<TransferTask*>& task_list) override;

    Status getTransferStatus(BatchID batch_id, size_t task_id,
                             TransferStatus& status) override;

    int bindSegment(SegmentID segment_id, int local_device) override;

    void invalidateSegment(SegmentID segment_id) override;

    static void* allocatePinnedLocalMemory(size_t length);

    static void freePinnedLocalMemory(void* addr);

    // True when shm_name is a fabric export from the vPOD of a local device,
    // i.e. the buffer is reachable even though it lives on another host.
    static bool isFabricReachable(const std::string& shm_name);

    // A range of a peer's registered memory as mapped into this process.
    // `address` is the mapped address. `hold` keeps the mapping in place while
    // any copy of it lives: invalidating the segment or the peer registering
    // the range again only drops the cached reference, and the last holder
    // unmaps. Empty `hold` for memory this process exported itself, which is
    // used without a mapping.
    struct MappedRange {
        uint64_t address = 0;
        std::shared_ptr<const void> hold;
    };

    // Maps `remote_addr`, an address in segment `target_id`, for the current
    // device, mapping the buffer first if needed, into `range`. For a client
    // that copies to or from a peer's registered device memory itself (the
    // Store's device relay serving a request in one hop): it keeps `range`
    // until its copies have completed. 0 on success.
    int mapRemoteRange(uint64_t remote_addr, uint64_t length,
                       uint64_t target_id, MappedRange& range);

    // `dest_addr`, an address in segment `target_id`, as mapped into this
    // process for the current device; unchanged on failure. 0 on success. The
    // mapping is not held: the address stays valid only while the transport
    // caches it, and invalidating the segment can unmap it under a copy still
    // in flight. A caller whose copies can outlive that uses mapRemoteRange.
    int mapRemoteAddress(uint64_t& dest_addr, uint64_t length,
                         uint64_t target_id) {
        MappedRange range;
        const int rc = mapRemoteRange(dest_addr, length, target_id, range);
        if (rc == 0) dest_addr = range.address;
        return rc;
    }

   protected:
    int install(std::string& local_server_name,
                std::shared_ptr<TransferMetadata> meta,
                std::shared_ptr<Topology> topo) override;

    int registerLocalMemory(void* addr, size_t length,
                            const std::string& location, bool remote_accessible,
                            bool update_metadata = true) override;

    int unregisterLocalMemory(void* addr, bool update_metadata = true) override;

    int registerLocalMemoryBatch(const std::vector<BufferEntry>& buffer_list,
                                 const std::string& location) override;

    int unregisterLocalMemoryBatch(
        const std::vector<void*>& addr_list) override;

    int relocateSharedMemoryAddress(uint64_t& dest_addr, uint64_t length,
                                    uint64_t target_id);

    const char* getName() const override { return "hip"; }

   private:
    friend class HipTransportTestPeer;

    struct RemoteMapping;
    using MappingPtr = std::shared_ptr<RemoteMapping>;

    struct Prepared {
        Slice* slice = nullptr;
        int device_id = -1;
        void* dst = nullptr;
        const void* src = nullptr;
        bool device_to_device = false;
        MappingPtr mapping;
    };

    // Enqueue the copies without waiting for them; getTransferStatus() polls
    // the recorded events.
    Status submitRequests(
        const std::vector<std::pair<const TransferRequest*, TransferTask*>>&
            work);

    // Enqueue one device's copies on one stream (hipMemcpyBatchAsync for the
    // device-to-device ones, hipMemcpyAsync for the rest), followed by one
    // event. NoCU device copies use hipMemcpyAsync and bypass batching.
    // Slices that could not be enqueued are failed and reported in the
    // returned status; the others stay tracked by the event.
    Status submitDeviceCopies(int device_id,
                              const std::vector<Prepared*>& items);

    // Lookups reused across the requests of one submit call, which usually
    // share the same local and remote buffers.
    struct PrepareCache {
        uint64_t src_begin = 0;
        uint64_t src_end = 0;
        int src_device = -1;
        int current_device = -1;
        uint64_t target_id = UINT64_MAX;
        std::shared_ptr<SegmentDesc> desc;
        uint64_t buf_addr = 0;
        uint64_t buf_length = 0;
        int buf_device = -1;
        MappingPtr mapping;
    };

    // Resolves the device and the mapped addresses of one request without
    // enqueuing anything.
    Status prepareRequest(const TransferRequest& request, Prepared& prepared,
                          PrepareCache& cache);

    int sourceDevice(const void* source, uint64_t length, PrepareCache& cache);

    int relocate(uint64_t& dest_addr, uint64_t length, uint64_t target_id,
                 int local_device, MappingPtr& mapping);

    // Leaves `mapping` empty for a buffer this process exported over IPC:
    // HIP cannot open such a handle here, so the buffer is used at its own
    // address.
    int mapBuffer(uint64_t target_id, const BufferDesc& entry, int local_device,
                  MappingPtr& mapping);

    // mapBuffer's miss path; callers hold remap_lock_ for writing. Appends
    // what changed to `trace` when it is not null.
    int mapBufferLocked(uint64_t target_id, const BufferDesc& entry,
                        int local_device, MappingPtr& mapping,
                        hip_mapping_trace::Records* trace,
                        int current_device);

    void emitMappingTrace(const hip_mapping_trace::Record& record);

    int openMapping(const BufferDesc& entry, int local_device,
                    MappingPtr& mapping);

    int grantAccess(RemoteMapping& mapping, int local_device);

    // Sets `ipc_handle` when the published handle is a hipIpcMemHandle_t.
    int exportBuffer(void* addr, size_t length, int device, BufferDesc& desc,
                     bool& ipc_handle);

    // Callers hold register_mutex_.
    void addAlias(void* addr, size_t length, int device, uint64_t base);
    void removeAlias(void* addr);

    std::unordered_map<std::pair<uint64_t, uint64_t>, MappingPtr, PairHash>
        remap_entries_;
    // MC_HIP_FABRIC_PER_DEVICE_MAPPING: fabric buffers keep one mapping per
    // local device, each imported with that device current. All of a
    // range's mappings are dropped together when its handle changes.
    struct DeviceMappings {
        std::string shm_name;
        uint64_t length = 0;
        std::vector<MappingPtr> by_device;
    };
    std::unordered_map<std::pair<uint64_t, uint64_t>, DeviceMappings, PairHash>
        fabric_device_entries_;
    RWSpinlock remap_lock_;
    hip_mapping_trace::Limiter mapping_trace_;
    bool use_fabric_mem_;
    bool fabric_export_;
    bool access_all_devices_;
    int num_devices_ = 0;
    bool memcpy_batch_;
    bool memcpy_d2d_nocu_ = false;
    bool fabric_per_device_ = false;

    std::mutex register_mutex_;
    struct PublishedBuffer {
        size_t refs;
        uint64_t length;
        // The IPC handle published for the base, which keys this engine's
        // entry in the process-wide table of local exports. Empty for POSIX
        // fd and fabric exports, which are not tracked there.
        std::string ipc_export;
    };
    // Registered address -> base of the buffer published for it; base ->
    // live alias count and published length. Sub-ranges of one allocation
    // share one published buffer, removed by the last unregister.
    std::unordered_map<uint64_t, uint64_t> registered_addr_to_base_;
    std::unordered_map<uint64_t, PublishedBuffer> registered_base_refs_;
    // Addresses registerLocalMemory deliberately skipped (e.g. host memory
    // left to other transports), distinguishing them from never-registered
    // ones at unregister time.
    std::unordered_set<uint64_t> skipped_addrs_;
    // Registered device memory: begin -> (end, device).
    RWSpinlock local_regions_lock_;
    std::map<uint64_t, std::pair<uint64_t, int>> local_regions_;

    // Stream and event pools for async operations
    StreamPool stream_pool_;
    EventPool event_pool_;
};

}  // namespace mooncake

#endif  // HIP_TRANSPORT_H_
