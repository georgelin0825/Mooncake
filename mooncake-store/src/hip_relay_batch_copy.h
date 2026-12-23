#pragma once

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace mooncake::store::device_relay_detail {

// MC_HIP_MEMCPY_BATCH as the HIP transport reads it: unset, or any value but
// empty or "0", keeps hipMemcpyBatchAsync.
inline bool RelayUseBatch(const char* env) {
    return env == nullptr || (env[0] != '\0' && std::strcmp(env, "0") != 0);
}

// Internal to the HIP relay. Runtime supplies HIP calls and the retry wait so
// CPU tests can exercise ordering and unresolved completion without a device.
template <class Runtime>
class HipRelayBatchCopier {
   public:
    explicit HipRelayBatchCopier(Runtime& runtime) : runtime_(runtime) {}
    ~HipRelayBatchCopier() {
        if (entries_.empty() || !runtime_.Alive()) return;
        const int previous = runtime_.CurrentDevice();
        for (auto& [device, entry] : entries_) {
            if (!entry.stream && !entry.event) continue;
            if (!Check(runtime_.SetDevice(device), "select cleanup device",
                       device))
                continue;
            if (entry.stream)
                Check(runtime_.DestroyStream(entry.stream), "destroy stream",
                      device);
            if (entry.event)
                Check(runtime_.DestroyEvent(entry.event), "destroy event",
                      device);
        }
        if (previous >= 0)
            Check(runtime_.SetDevice(previous), "restore cleanup device",
                  previous);
    }
    HipRelayBatchCopier(const HipRelayBatchCopier&) = delete;
    HipRelayBatchCopier& operator=(const HipRelayBatchCopier&) = delete;

    template <class Piece>
    bool Copy(int32_t device, const std::vector<Piece>& pieces) {
        return CopyImpl(device, pieces, false);
    }

    // The round owns every destination slot. Caller production has completed,
    // and source buffers stay unchanged and held until operation completion.
    template <class Piece>
    bool CopyInFromReadySource(int32_t device,
                               const std::vector<Piece>& pieces) {
        return CopyImpl(device, pieces, true);
    }

    // Only staged owner one-hop requests establish both sides ready.
    // Direct caller buffers retain the existing producer ordering.
    template <class Piece>
    bool CopyOwnerOneHop(int32_t device, const std::vector<Piece>& pieces,
                         bool buffers_ready_opt_in, bool direct) {
        return CopyImpl(device, pieces, buffers_ready_opt_in && !direct);
    }

   private:
    template <class Piece>
    bool CopyImpl(int32_t device, const std::vector<Piece>& pieces,
                  bool source_ready) {
        if (pieces.empty()) return true;
        if (!Check(runtime_.SetDevice(device), "select copy device", device))
            return false;
        auto& entry = entries_[device];
        if (!entry.stream) {
            hipStream_t stream = nullptr;
            if (!Check(runtime_.CreateStream(&stream, hipStreamNonBlocking),
                       "create stream", device))
                return false;
            entry.stream = stream;
        }
        if (!source_ready) {
            if (!entry.event) {
                hipEvent_t event = nullptr;
                if (!Check(runtime_.CreateEvent(&event, hipEventDisableTiming),
                           "create event", device))
                    return false;
                entry.event = event;
            }
            // Only previously submitted producer work orders this batch. Later
            // null-stream work has no implicit dependency on this stream.
            // Producers on other non-blocking streams still require the
            // caller's existing fence before submission (ATOM uses
            // producer_fenced=1).
            if (!Check(runtime_.RecordEvent(entry.event, nullptr),
                       "record event", device) ||
                !Check(runtime_.WaitEvent(entry.stream, entry.event, 0),
                       "wait event", device))
                return false;
        }

        std::vector<void*> dsts, srcs;
        std::vector<size_t> sizes;
        dsts.reserve(pieces.size());
        srcs.reserve(pieces.size());
        sizes.reserve(pieces.size());
        for (const auto& piece : pieces) {
            dsts.push_back(piece.dst);
            srcs.push_back(const_cast<void*>(piece.src));
            sizes.push_back(piece.length);
        }
        bool ok = true;
        if (!runtime_.UseBatch()) {
            // Batching off (MC_HIP_MEMCPY_BATCH=0): one async copy per piece
            // on the same ordered stream. A refused piece stops further
            // submissions; what was queued before it is drained, never
            // resubmitted.
            for (size_t i = 0; ok && i < pieces.size(); ++i) {
                ok = Check(runtime_.CopyAsync(dsts[i], srcs[i], sizes[i],
                                              entry.stream),
                           "enqueue piece copy", device);
            }
            return Drain(entry.stream, device) && ok;
        }
        for (size_t begin = 0; ok && begin < pieces.size();
             begin += kMaxCopiesPerBatch) {
            const size_t count =
                std::min(kMaxCopiesPerBatch, pieces.size() - begin);
            size_t failed = count;
            const hipError_t error =
                count == 1
                    ? runtime_.CopyAsync(dsts[begin], srcs[begin], sizes[begin],
                                         entry.stream)
                    : runtime_.CopyBatch(
                          dsts.data() + begin, srcs.data() + begin,
                          sizes.data() + begin, count, &failed, entry.stream);
            if (Check(error, "enqueue copy", device)) continue;
            // A failed submission can have queued a prefix. Confirm its
            // completion before retrying the refused suffix. An uncertain
            // drain is never followed by a retry, even if it later settles.
            if (!Drain(entry.stream, device)) return false;
            // An unspecified failed index retries the whole chunk only
            // after the successful drain. The source-readiness contract
            // keeps its bytes unchanged, so these settled writes are safe
            // to repeat.
            for (size_t i = begin + (failed < count ? failed : 0);
                 ok && i < begin + count; ++i) {
                ok = Check(runtime_.CopyAsync(dsts[i], srcs[i], sizes[i],
                                              entry.stream),
                           "enqueue suffix copy", device);
            }
        }
        return Drain(entry.stream, device) && ok;
    }

   private:
    // hipMemcpyBatchAsync faults inside the runtime above this many copies.
    static constexpr size_t kMaxCopiesPerBatch = 8192;
    struct Entry {
        hipStream_t stream = nullptr;
        hipEvent_t event = nullptr;
    };

    bool Check(hipError_t error, const char* phase, int32_t device) {
        if (error == hipSuccess) return true;
        runtime_.ClearError();
        runtime_.ReportError(phase, device, error);
        return false;
    }

    bool Drain(hipStream_t stream, int32_t device) {
        auto error = runtime_.Synchronize(stream);
        if (error == hipSuccess) return true;
        Check(error, "completion unknown, retaining buffers", device);
        // Keep this call and its worker, slot and serving request alive.
        // Returning an error here would permit copyPieces or an RPC caller
        // to retry while this stream may still access the same memory.
        auto delay = std::chrono::milliseconds(1);
        do {
            runtime_.WaitBeforeRetry(delay);
            delay = std::min(delay * 2, std::chrono::milliseconds(100));
            error = runtime_.Synchronize(stream);
            if (error != hipSuccess) runtime_.ClearError();
        } while (error != hipSuccess);
        return false;
    }

    Runtime& runtime_;
    std::unordered_map<int32_t, Entry> entries_;
};

}  // namespace mooncake::store::device_relay_detail
