#pragma once

#include "relay_trace_sample.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace mooncake::store::device_relay_detail {

// MC_HIP_MEMCPY_BATCH as the HIP transport reads it: unset, or any value but
// empty or "0", keeps hipMemcpyBatchAsync.
inline bool RelayUseBatch(const char* env) {
    return env == nullptr || (env[0] != '\0' && std::strcmp(env, "0") != 0);
}

// MC_RELAY_COPY_TRACE_MS: unset, empty or not a whole number >= 0 turns the
// trace off (-1); N reports every copy call that took N ms or more.
inline int64_t RelayCopyTraceThresholdMs(const char* env) {
    if (env == nullptr || env[0] == '\0') return -1;
    const char* end = env + std::strlen(env);
    int64_t value = -1;
    const auto result = std::from_chars(env, end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0) return -1;
    return value;
}

// Who a copy is for, set by the caller around copyBatch on the same thread.
struct RelayCopyTraceContext {
    const char* path = "";  // "onehop", "owner-slot", "requester-slot"
    const std::string* requester = nullptr;
    uint64_t sequence = 0;
    bool write = false;
};

inline RelayCopyTraceContext& CurrentRelayCopyTraceContext() {
    thread_local RelayCopyTraceContext context;
    return context;
}

class RelayCopyTraceScope {
   public:
    RelayCopyTraceScope(const char* path, const std::string& requester,
                        uint64_t sequence, bool write)
        : saved_(CurrentRelayCopyTraceContext()) {
        CurrentRelayCopyTraceContext() = {path, &requester, sequence, write};
    }
    ~RelayCopyTraceScope() { CurrentRelayCopyTraceContext() = saved_; }
    RelayCopyTraceScope(const RelayCopyTraceScope&) = delete;
    RelayCopyTraceScope& operator=(const RelayCopyTraceScope&) = delete;

   private:
    RelayCopyTraceContext saved_;
};

// Host-side phase times of one Copy call, in nanoseconds. Nothing here
// measures the device; drain_ns is how long the host waited for it.
struct RelayCopyTrace {
    RelayCopyTraceContext context;
    int32_t device = -1;
    bool batch = false;
    bool ok = false;
    bool skip_producer_event = false;
    // NoCU enqueue attempts, including a refused submission. A successful
    // enqueue accepts the request. Completion is established by Drain.
    size_t nocu_attempted_pieces = 0;
    bool owner_ready_effective = false;
    bool bytes_overflow = false;
    size_t pieces = 0;
    uint64_t bytes = 0;
    size_t enqueue_calls = 0;
    int64_t begin_ns = 0;
    int64_t end_ns = 0;
    int64_t total_ns = 0;
    int64_t set_device_ns = 0;
    int64_t init_ns = 0;  // stream/event creation, first call per device
    int64_t record_ns = 0;
    int64_t wait_ns = 0;
    int64_t enqueue_sum_ns = 0;
    int64_t enqueue_max_ns = 0;
    int64_t drain_ns = 0;  // all Drain calls, retries included
    uint64_t sample_period = 0;
    uint64_t sample_key = 0;
    bool sampled = false;
};

// Internal to the HIP relay. Runtime supplies HIP calls and the retry wait so
// CPU tests can exercise ordering and unresolved completion without a device.
// MC_RELAY_D2D_NOCU: unset, empty or "0" is off. Otherwise, with batching
// off, a relay piece whose source and destination are both device memory is
// submitted with hipMemcpyDeviceToDeviceNoCU. Every
// other piece, and every piece while batching, keeps hipMemcpyDefault.
inline bool RelayUseD2DNoCU(const char* env) {
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

// What the runtime reports for one relay pointer. Unknown covers a failed
// query and memory that is neither plain host nor plain device memory.
enum class RelayPointerKind { kUnknown, kHost, kDevice };

// The NoCU kind applies only when both ends are known device memory.
inline bool RelayPieceUsesNoCU(RelayPointerKind dst, RelayPointerKind src) {
    return dst == RelayPointerKind::kDevice && src == RelayPointerKind::kDevice;
}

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

    // Only staged requester READ after the owner has completed production of
    // its source slot. The caller holds an exclusively writable destination
    // whose previous accesses completed, through this copy's completion.
    template <class Piece>
    bool CopyOutToReadyDestination(int32_t device,
                                   const std::vector<Piece>& pieces) {
        return CopyImpl(device, pieces, true);
    }

    // Only staged owner one-hop requests establish both sides ready.
    // Direct caller buffers retain the existing producer ordering.
    template <class Piece>
    bool CopyOwnerOneHop(int32_t device, const std::vector<Piece>& pieces,
                         bool buffers_ready_opt_in, bool direct) {
        const bool ready = buffers_ready_opt_in && !direct;
        return CopyImpl(device, pieces, ready, ready);
    }

   private:
    template <class Piece>
    bool CopyImpl(int32_t device, const std::vector<Piece>& pieces,
                  bool source_ready, bool owner_ready = false) {
        if (pieces.empty()) return true;
        const int64_t threshold_ms = runtime_.TraceThresholdMs();
        const uint64_t period = runtime_.TraceSamplePeriod();
        const auto& context = CurrentRelayCopyTraceContext();
        uint64_t sample_key = 0;
        bool sampled = false;
        if (period != 0 && context.requester != nullptr &&
            (RelayTraceOwnerPath(context.path) ||
             (context.path != nullptr &&
              std::strcmp(context.path, "requester-slot") == 0))) {
            sample_key =
                RelayTraceSampleKey(*context.requester, context.sequence);
            sampled = RelayTraceSampled(sample_key, period);
        }
        if (threshold_ms < 0 && !sampled)
            return CopyPhases(device, pieces, source_ready, nullptr);
        RelayCopyTrace trace;
        trace.context = context;
        trace.sample_period = period;
        trace.sample_key = sample_key;
        trace.sampled = sampled;
        trace.device = device;
        trace.batch = runtime_.UseBatch();
        trace.skip_producer_event = source_ready;
        trace.owner_ready_effective = owner_ready;
        trace.pieces = pieces.size();
        for (const auto& piece : pieces) {
            if (piece.length >
                std::numeric_limits<uint64_t>::max() - trace.bytes) {
                trace.bytes = std::numeric_limits<uint64_t>::max();
                trace.bytes_overflow = true;
            } else {
                trace.bytes += piece.length;
            }
        }
        trace.begin_ns = runtime_.NowNs();
        trace.ok = CopyPhases(device, pieces, source_ready, &trace);
        trace.end_ns = runtime_.NowNs();
        trace.total_ns = trace.end_ns - trace.begin_ns;
        // Division avoids overflowing an accepted large millisecond threshold.
        if (sampled || (threshold_ms >= 0 &&
                        trace.total_ns / 1000000 >= threshold_ms))
            runtime_.ReportTrace(trace);
        return trace.ok;
    }

   private:
    // Runs `call` and, when tracing, adds its host time to `*slot`.
    template <class Call>
    auto Timed(RelayCopyTrace* trace, int64_t RelayCopyTrace::* slot,
               Call&& call) {
        if (!trace) return call();
        const int64_t start = runtime_.NowNs();
        auto result = call();
        trace->*slot += runtime_.NowNs() - start;
        return result;
    }

    hipError_t Enqueue(RelayCopyTrace* trace, void** dsts, void** srcs,
                       size_t* sizes, size_t count, size_t* failed,
                       hipStream_t stream, bool nocu = false) {
        auto call = [&] {
            if (count == 1 && nocu)
                return runtime_.CopyAsyncNoCU(dsts[0], srcs[0], sizes[0],
                                              stream);
            return count == 1
                       ? runtime_.CopyAsync(dsts[0], srcs[0], sizes[0], stream)
                       : runtime_.CopyBatch(dsts, srcs, sizes, count, failed,
                                            stream);
        };
        if (!trace) return call();
        const int64_t start = runtime_.NowNs();
        const hipError_t error = call();
        const int64_t spent = runtime_.NowNs() - start;
        trace->enqueue_sum_ns += spent;
        trace->enqueue_max_ns = std::max(trace->enqueue_max_ns, spent);
        ++trace->enqueue_calls;
        return error;
    }

    template <class Piece>
    bool CopyPhases(int32_t device, const std::vector<Piece>& pieces,
                    bool source_ready, RelayCopyTrace* trace) {
        if (!Check(Timed(trace, &RelayCopyTrace::set_device_ns,
                         [&] { return runtime_.SetDevice(device); }),
                   "select copy device", device))
            return false;
        auto& entry = entries_[device];
        if (!entry.stream) {
            hipStream_t stream = nullptr;
            if (!Check(Timed(trace, &RelayCopyTrace::init_ns,
                             [&] {
                                 return runtime_.CreateStream(
                                     &stream, hipStreamNonBlocking);
                             }),
                       "create stream", device))
                return false;
            entry.stream = stream;
        }
        if (!source_ready) {
            if (!entry.event) {
                hipEvent_t event = nullptr;
                if (!Check(Timed(trace, &RelayCopyTrace::init_ns,
                                 [&] {
                                     return runtime_.CreateEvent(
                                         &event, hipEventDisableTiming);
                                 }),
                           "create event", device))
                    return false;
                entry.event = event;
            }
            // Only previously submitted producer work orders this batch. Later
            // null-stream work has no implicit dependency on this stream.
            // Other non-blocking producers still require the caller's fence.
            if (!Check(Timed(trace, &RelayCopyTrace::record_ns,
                             [&] {
                                 return runtime_.RecordEvent(entry.event,
                                                             nullptr);
                             }),
                       "record event", device) ||
                !Check(Timed(trace, &RelayCopyTrace::wait_ns,
                             [&] {
                                 return runtime_.WaitEvent(entry.stream,
                                                           entry.event, 0);
                             }),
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
            // MC_RELAY_D2D_NOCU selects the NoCU API kind for device-to-device
            // pieces. The pointers are classified only when it is on.
            const bool d2d_nocu = runtime_.D2DNoCU();
            for (size_t i = 0; ok && i < pieces.size(); ++i) {
                const bool nocu =
                    d2d_nocu &&
                    RelayPieceUsesNoCU(runtime_.ClassifyPointer(dsts[i]),
                                       runtime_.ClassifyPointer(srcs[i]));
                ok = Check(Enqueue(trace, &dsts[i], &srcs[i], &sizes[i], 1,
                                   nullptr, entry.stream, nocu),
                           "enqueue piece copy", device);
                if (nocu && trace) ++trace->nocu_attempted_pieces;
            }
            return Drain(entry.stream, device, trace) && ok;
        }
        for (size_t begin = 0; ok && begin < pieces.size();
             begin += kMaxCopiesPerBatch) {
            const size_t count =
                std::min(kMaxCopiesPerBatch, pieces.size() - begin);
            size_t failed = count;
            const hipError_t error =
                Enqueue(trace, dsts.data() + begin, srcs.data() + begin,
                        sizes.data() + begin, count, &failed, entry.stream);
            if (Check(error, "enqueue copy", device)) continue;
            // A failed submission can have queued a prefix. Confirm its
            // completion before retrying the refused suffix. An uncertain
            // drain is never followed by a retry, even if it later settles.
            if (!Drain(entry.stream, device, trace)) return false;
            // An unspecified failed index retries the whole chunk only
            // after the successful drain. The source-readiness contract
            // keeps its bytes unchanged, so these settled writes are safe
            // to repeat.
            for (size_t i = begin + (failed < count ? failed : 0);
                 ok && i < begin + count; ++i) {
                ok = Check(Enqueue(trace, &dsts[i], &srcs[i], &sizes[i], 1,
                                   nullptr, entry.stream),
                           "enqueue suffix copy", device);
            }
        }
        return Drain(entry.stream, device, trace) && ok;
    }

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

    bool Drain(hipStream_t stream, int32_t device, RelayCopyTrace* trace) {
        if (!trace) return DrainStream(stream, device);
        const int64_t start = runtime_.NowNs();
        const bool drained = DrainStream(stream, device);
        trace->drain_ns += runtime_.NowNs() - start;
        return drained;
    }

    bool DrainStream(hipStream_t stream, int32_t device) {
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
