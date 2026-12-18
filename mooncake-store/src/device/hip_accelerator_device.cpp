#include "device/accelerator_registry.h"
#include "device/copy_streams.h"
#include "pinned_host_buffer.h"

#include "cuda_alike.h"
#include "environ.h"
#include "environment_variables.h"

#include <atomic>
#include <cstdlib>

#if defined(USE_HIP)

namespace mooncake {
namespace device {

void EnsureHipAcceleratorDeviceLinked() {}

namespace {

void FreeHipPinnedHostBuffer(void* addr) { hipHostFree(addr); }

// MC_HIP_COPY_SYNC=1 keeps the blocking hipMemcpy on the null stream.
bool UseLegacySyncCopy() {
    static const bool legacy =
        Environ::ReadOr(HipCopyEnvironmentVariables::MC_HIP_COPY_SYNC, false);
    return legacy;
}

// Set once the process has begun to exit. The handler is registered after
// the HIP runtime came up, so it runs before the runtime's own teardown;
// copy streams of threads that end after that are left alone.
std::atomic<bool> g_process_exiting{false};

void MarkProcessExiting() { g_process_exiting.store(true); }

class HipCopyStreamRuntime final : public CopyStreamRuntime {
   public:
    void* CreateStream(int32_t) override {
        static const bool registered = std::atexit(MarkProcessExiting) == 0;
        (void)registered;
        hipStream_t stream = nullptr;
        if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) !=
            hipSuccess) {
            hipGetLastError();
            return nullptr;
        }
        return stream;
    }
    void* CreateEvent(int32_t) override {
        hipEvent_t event = nullptr;
        if (hipEventCreateWithFlags(&event, hipEventDisableTiming) !=
            hipSuccess) {
            hipGetLastError();
            return nullptr;
        }
        return event;
    }
    // hipMemcpy ran on the null stream, after whatever was queued there (a
    // kernel filling the source); a non-blocking stream is not ordered after
    // it unless told so.
    bool WaitForNullStream(void* stream, void* event) override {
        auto hip_event = static_cast<hipEvent_t>(event);
        if (hipEventRecord(hip_event, nullptr) != hipSuccess ||
            hipStreamWaitEvent(static_cast<hipStream_t>(stream), hip_event,
                               0) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        return true;
    }
    bool Synchronize(void* stream) override {
        if (hipStreamSynchronize(static_cast<hipStream_t>(stream)) !=
            hipSuccess) {
            hipGetLastError();
            return false;
        }
        return true;
    }
    void DestroyStream(void* stream) override {
        if (hipStreamDestroy(static_cast<hipStream_t>(stream)) != hipSuccess)
            hipGetLastError();
    }
    void DestroyEvent(void* event) override {
        if (hipEventDestroy(static_cast<hipEvent_t>(event)) != hipSuccess)
            hipGetLastError();
    }
    bool Alive() const override { return !g_process_exiting.load(); }
};

// One non-blocking stream per (thread, device). A copy on it waits for what
// the null stream has queued before it (as hipMemcpy did), but does not
// hold up work queued there later. The streams, and the events that order
// them, are destroyed when their thread exits.
ThreadCopyStreams& ThreadStreams() {
    // Never destroyed: threads may end after static destructors ran.
    static auto* runtime = new HipCopyStreamRuntime();
    thread_local ThreadCopyStreams streams(*runtime);
    return streams;
}

// hipMemcpy, waited for. hipMemcpy can return before the copy has finished:
// a device-to-device copy is asynchronous with respect to the host, and so is
// the DMA of a copy from pageable host memory.
bool BlockingCopy(void* dst, const void* src, size_t size, hipMemcpyKind kind) {
    if (hipMemcpy(dst, src, size, kind) != hipSuccess) {
        hipGetLastError();
        return false;
    }
    if (hipStreamSynchronize(nullptr) != hipSuccess) {
        hipGetLastError();
        return false;
    }
    return true;
}

hipMemcpyKind CopyKind(CopyDirection direction) {
    switch (direction) {
        case CopyDirection::kHostToDevice:
            return hipMemcpyHostToDevice;
        case CopyDirection::kDeviceToHost:
            return hipMemcpyDeviceToHost;
        case CopyDirection::kDeviceToDevice:
            return hipMemcpyDeviceToDevice;
        case CopyDirection::kHostToHost:
        case CopyDirection::kAuto:
            break;
    }
    return hipMemcpyDefault;
}

class HipAcceleratorDevice final : public ProbeCachedAcceleratorDevice {
   public:
    AcceleratorVendor Vendor() const override {
        return AcceleratorVendor::kHip;
    }

    bool ProbeAvailable() const override {
        int count = 0;
        return hipGetDeviceCount(&count) == hipSuccess && count > 0;
    }

    PointerInfo QueryPointer(const void* ptr) const override {
        hipPointerAttribute_t attr{};
        if (hipPointerGetAttributes(&attr, ptr) == hipSuccess &&
            attr.type == hipMemoryTypeDevice) {
            return PointerInfo{.kind = MemoryKind::kDevice,
                               .device_id = attr.device};
        }
        hipGetLastError();
        return PointerInfo{.kind = MemoryKind::kHost, .device_id = -1};
    }

    int32_t CurrentDeviceId() const override {
        int device_id = -1;
        return hipGetDevice(&device_id) == hipSuccess ? device_id : -1;
    }

    void SetContext(int32_t device_id) const override {
        if (device_id >= 0) hipSetDevice(device_id);
    }

    bool Copy(void* dst, const void* src, size_t size,
              CopyDirection direction) const override {
        hipMemcpyKind kind = hipMemcpyDefault;
        switch (direction) {
            case CopyDirection::kHostToDevice:
                kind = hipMemcpyHostToDevice;
                break;
            case CopyDirection::kDeviceToHost:
                kind = hipMemcpyDeviceToHost;
                break;
            case CopyDirection::kDeviceToDevice:
                kind = hipMemcpyDeviceToDevice;
                break;
            case CopyDirection::kHostToHost:
            case CopyDirection::kAuto:
                kind = hipMemcpyDefault;
                break;
        }
        // Callers reuse or hand off the memory as soon as Copy returns (the
        // device relay's staging slots, the local copy path), so every path
        // below returns only once the copy has finished.
        if (UseLegacySyncCopy()) {
            return BlockingCopy(dst, src, size, kind);
        }
        int device_id = -1;
        if (hipGetDevice(&device_id) != hipSuccess) {
            hipGetLastError();
            device_id = -1;
        }
        auto stream =
            static_cast<hipStream_t>(ThreadStreams().OrderedStream(device_id));
        if (stream == nullptr) {
            return BlockingCopy(dst, src, size, kind);
        }
        const bool enqueued =
            hipMemcpyAsync(dst, src, size, kind, stream) == hipSuccess;
        if (!enqueued) hipGetLastError();
        // Also after a failed enqueue: nothing of it may still be running.
        if (hipStreamSynchronize(stream) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        return enqueued;
    }

    bool CopyAsync(void* dst, const void* src, size_t size,
                   CopyDirection direction) const override {
        if (UseLegacySyncCopy()) {
            return Copy(dst, src, size, direction);
        }
        int device_id = -1;
        if (hipGetDevice(&device_id) != hipSuccess) {
            hipGetLastError();
            device_id = -1;
        }
        // Pending before the enqueue: SynchronizeCopies() then also waits for
        // whatever of a failed one may have started. The first copy of a
        // device since the last SynchronizeCopies() also orders the stream
        // after the null stream's work so far.
        auto stream =
            static_cast<hipStream_t>(ThreadStreams().PendingStream(device_id));
        if (stream == nullptr) {
            return Copy(dst, src, size, direction);
        }
        if (hipMemcpyAsync(dst, src, size, CopyKind(direction), stream) !=
            hipSuccess) {
            hipGetLastError();
            return false;
        }
        return true;
    }

    bool SynchronizeCopies() const override {
        return ThreadStreams().SynchronizePending();
    }

    PinnedHostBuffer AllocatePinnedHost(size_t size) const override {
        void* addr = nullptr;
        if (hipHostMalloc(&addr, size, 0) != hipSuccess) {
            hipGetLastError();
            return PinnedHostBuffer();
        }
        return PinnedHostBuffer(addr, size, FreeHipPinnedHostBuffer);
    }
};

const AcceleratorDevice& HipDeviceInstance() {
    static HipAcceleratorDevice device;
    return device;
}

const AcceleratorDeviceRegistrar registered_hip_device(HipDeviceInstance());

}  // namespace
}  // namespace device
}  // namespace mooncake

#endif
