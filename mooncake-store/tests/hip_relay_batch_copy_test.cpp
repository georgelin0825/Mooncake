#include "../src/hip_relay_batch_copy.h"

#include <gtest/gtest.h>

#include <condition_variable>
#include <cstring>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mooncake::store::device_relay_detail {
namespace {

struct Piece {
    void* dst;
    const void* src;
    size_t length;
};

class FakeHipRuntime {
   public:
    hipError_t SetDevice(int32_t device) {
        Add("device " + std::to_string(device));
        if (fail == "device") return hipErrorInvalidValue;
        current_device = device;
        return hipSuccess;
    }
    int CurrentDevice() { return current_device; }
    hipError_t CreateStream(hipStream_t* stream, unsigned int flags) {
        Add("stream " + std::to_string(flags));
        *stream = reinterpret_cast<hipStream_t>(++next_handle_);
        return fail == "stream" ? hipErrorInvalidValue : hipSuccess;
    }
    hipError_t CreateEvent(hipEvent_t* event, unsigned int flags) {
        Add("event " + std::to_string(flags));
        *event = reinterpret_cast<hipEvent_t>(++next_handle_);
        return fail == "event" ? hipErrorInvalidValue : hipSuccess;
    }
    hipError_t RecordEvent(hipEvent_t, hipStream_t stream) {
        Add(stream ? "record other" : "record null");
        return fail == "record" ? hipErrorInvalidValue : hipSuccess;
    }
    hipError_t WaitEvent(hipStream_t, hipEvent_t, unsigned int flags) {
        Add("wait " + std::to_string(flags));
        return fail == "wait" ? hipErrorInvalidValue : hipSuccess;
    }
    hipError_t CopyAsync(void* dst, const void* src, size_t size,
                         hipStream_t stream) {
        {
            std::lock_guard lock(mutex_);
            copy_streams_.push_back(stream);
        }
        Add("async " + std::to_string(size));
        if (fail == "async") return hipErrorInvalidValue;
        if (++async_calls_ == async_fail_at) return hipErrorInvalidValue;
        SubmitCopy(dst, src, size);
        return hipSuccess;
    }
    hipError_t CopyBatch(void** dsts, void** srcs, size_t* sizes, size_t count,
                         size_t* failed, hipStream_t) {
        Add("batch " + std::to_string(count));
        const size_t prefix =
            fail == "batch" ? std::min(fail_index, count) : count;
        for (size_t i = 0; i < prefix; ++i)
            SubmitCopy(dsts[i], srcs[i], sizes[i]);
        if (fail == "batch") {
            *failed = fail_index;
            return hipErrorInvalidValue;
        }
        return hipSuccess;
    }
    hipError_t Synchronize(hipStream_t) {
        std::lock_guard lock(mutex_);
        events_.push_back("sync");
        clock_ns_ += sync_cost_ns;
        const hipError_t result = next_sync_ < sync_results.size()
                                      ? sync_results[next_sync_++]
                                      : hipSuccess;
        if (result == hipSuccess) {
            for (const auto& piece : pending_)
                std::memcpy(piece.dst, piece.src, piece.length);
            pending_.clear();
        }
        return result;
    }
    hipError_t DestroyStream(hipStream_t) {
        Add("destroy stream");
        return fail == "destroy" ? hipErrorInvalidValue : hipSuccess;
    }
    hipError_t DestroyEvent(hipEvent_t) {
        Add("destroy event");
        return fail == "destroy" ? hipErrorInvalidValue : hipSuccess;
    }
    void ClearError() { Add("clear"); }
    void ReportError(const char* phase, int32_t, hipError_t) {
        Add(std::string("error ") + phase);
    }
    void WaitBeforeRetry(std::chrono::milliseconds delay) {
        std::unique_lock lock(mutex_);
        events_.push_back("pause " + std::to_string(delay.count()));
        ++waits_;
        cv_.notify_all();
        cv_.wait(lock, [&] { return !gate_retries || permits_ >= waits_; });
    }
    bool Alive() const { return alive; }
    bool UseBatch() const { return use_batch; }
    bool D2DNoCU() const { return d2d_nocu; }
    RelayPointerKind ClassifyPointer(const void* ptr) {
        std::lock_guard lock(mutex_);
        ++classify_calls_;
        auto it = kinds.find(ptr);
        return it == kinds.end() ? RelayPointerKind::kUnknown : it->second;
    }
    hipError_t CopyAsyncNoCU(void* dst, const void* src, size_t size,
                             hipStream_t stream) {
        {
            std::lock_guard lock(mutex_);
            copy_streams_.push_back(stream);
        }
        Add("nocu " + std::to_string(size));
        if (fail == "async") return hipErrorInvalidValue;
        if (++async_calls_ == async_fail_at) return hipErrorInvalidValue;
        SubmitCopy(dst, src, size);
        return hipSuccess;
    }
    size_t ClassifyCalls() {
        std::lock_guard lock(mutex_);
        return classify_calls_;
    }
    std::vector<hipStream_t> CopyStreams() {
        std::lock_guard lock(mutex_);
        return copy_streams_;
    }
    int64_t TraceThresholdMs() const { return trace_threshold_ms; }
    uint64_t TraceSamplePeriod() const { return trace_sample_period; }
    // Each reading advances the fake clock by 1 ns; a drain adds
    // sync_cost_ns.
    int64_t NowNs() {
        std::lock_guard lock(mutex_);
        ++clock_reads_;
        return ++clock_ns_;
    }
    void ReportTrace(const RelayCopyTrace& trace) {
        std::lock_guard lock(mutex_);
        traces_.push_back(trace);
        requesters_.push_back(trace.context.requester ? *trace.context.requester
                                                      : std::string("-"));
    }
    std::vector<RelayCopyTrace> Traces() {
        std::lock_guard lock(mutex_);
        return traces_;
    }
    std::vector<std::string> TraceRequesters() {
        std::lock_guard lock(mutex_);
        return requesters_;
    }
    size_t ClockReads() {
        std::lock_guard lock(mutex_);
        return clock_reads_;
    }

    bool WaitForRetries(size_t count) {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5),
                            [&] { return waits_ >= count; });
    }
    void PermitRetries(size_t count) {
        {
            std::lock_guard lock(mutex_);
            permits_ = count;
        }
        cv_.notify_all();
    }
    std::vector<std::string> Events() {
        std::lock_guard lock(mutex_);
        return events_;
    }
    void ClearEvents() {
        std::lock_guard lock(mutex_);
        events_.clear();
    }

    size_t PendingCopies() {
        std::lock_guard lock(mutex_);
        return pending_.size();
    }

    bool defer_payload = false;
    std::string fail;
    size_t fail_index = 1;
    std::vector<hipError_t> sync_results;
    bool gate_retries = false;
    bool alive = true;
    bool use_batch = true;
    size_t async_fail_at = 0;  // 1-based CopyAsync call to refuse; 0: none
    bool d2d_nocu = false;
    std::unordered_map<const void*, RelayPointerKind> kinds;
    int64_t trace_threshold_ms = -1;
    uint64_t trace_sample_period = 0;
    int64_t sync_cost_ns = 0;
    int current_device = 0;

   private:
    void SubmitCopy(void* dst, const void* src, size_t size) {
        std::lock_guard lock(mutex_);
        if (defer_payload)
            pending_.push_back({dst, src, size});
        else
            std::memcpy(dst, src, size);
    }
    void Add(std::string event) {
        std::lock_guard lock(mutex_);
        events_.push_back(std::move(event));
    }
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::string> events_;
    std::vector<Piece> pending_;
    uintptr_t next_handle_ = 0;
    size_t next_sync_ = 0;
    size_t waits_ = 0;
    size_t permits_ = 0;
    size_t async_calls_ = 0;
    std::vector<hipStream_t> copy_streams_;
    size_t classify_calls_ = 0;
    int64_t clock_ns_ = 0;
    size_t clock_reads_ = 0;
    std::vector<RelayCopyTrace> traces_;
    std::vector<std::string> requesters_;
};

using Events = std::vector<std::string>;
using Copier = HipRelayBatchCopier<FakeHipRuntime>;

class HipRelayBatchCopyTest : public ::testing::Test {
   protected:
    std::vector<Piece> Pieces(size_t count = 3) {
        return std::vector<Piece>(count, {destination, source, sizeof(source)});
    }
    FakeHipRuntime runtime;
    char source[4] = {'t', 'e', 's', 't'};
    char destination[4] = {};
};

TEST_F(HipRelayBatchCopyTest, NonblockingStreamOrdersBatchAfterProducerEvent) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(1, Pieces()));
    EXPECT_TRUE(runtime.CopyStreams().empty());
    EXPECT_EQ(
        runtime.Events(),
        (Events{"device 1", "stream " + std::to_string(hipStreamNonBlocking),
                "event " + std::to_string(hipEventDisableTiming), "record null",
                "wait 0", "batch 3", "sync"}));
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    runtime.ClearEvents();
    EXPECT_TRUE(copier.Copy(1, Pieces()));
    EXPECT_EQ(runtime.Events(),
              (Events{"device 1", "record null", "wait 0", "batch 3", "sync"}));
}

TEST_F(HipRelayBatchCopyTest, SinglePieceUsesAsyncCopyOnOrderedStream) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces(1)));
    const auto events = runtime.Events();
    EXPECT_EQ(events[3], "record null");
    EXPECT_EQ(events[4], "wait 0");
    EXPECT_EQ(events[5], "async 4");
    EXPECT_EQ(events[6], "sync");
}

TEST_F(HipRelayBatchCopyTest, RuntimeLimitSplitsBatchesWithoutExtraOrdering) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces(8194)));
    const auto events = runtime.Events();
    EXPECT_EQ(events[5], "batch 8192");
    EXPECT_EQ(events[6], "batch 2");
    EXPECT_EQ(events[7], "sync");
    EXPECT_EQ(events.size(), 8u);
}

TEST_F(HipRelayBatchCopyTest, CreationAndOrderingFailuresNeverCopy) {
    for (const auto* phase : {"device", "stream", "event", "record", "wait"}) {
        SCOPED_TRACE(phase);
        FakeHipRuntime failing;
        failing.fail = phase;
        Copier copier(failing);
        EXPECT_FALSE(copier.Copy(0, Pieces()));
        for (const auto& event : failing.Events()) {
            EXPECT_NE(event.substr(0, 5), "batch");
            EXPECT_NE(event.substr(0, 5), "async");
            EXPECT_NE(event, "sync");
        }
    }
}

TEST_F(HipRelayBatchCopyTest, FailedCreationDoesNotRetainInvalidOutputHandle) {
    Copier copier(runtime);
    for (const auto* phase : {"stream", "event"}) {
        runtime.fail = phase;
        EXPECT_FALSE(copier.Copy(2, Pieces()));
        runtime.ClearEvents();
    }
    runtime.fail.clear();
    EXPECT_TRUE(copier.Copy(2, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(events[1], "event " + std::to_string(hipEventDisableTiming));
}

TEST_F(HipRelayBatchCopyTest, FailedPrefixDrainsBeforeRetryingSuffix) {
    runtime.fail = "batch";
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(events[5], "batch 3");
    EXPECT_EQ(events[8], "sync");
    EXPECT_EQ(events[9], "async 4");
    EXPECT_EQ(events[10], "async 4");
    EXPECT_EQ(events[11], "sync");
    EXPECT_EQ(events.size(), 12u);
}

TEST_F(HipRelayBatchCopyTest, UnspecifiedFailureIndexRetriesOnlyAfterDrain) {
    runtime.fail = "batch";
    runtime.fail_index = 3;
    runtime.defer_payload = true;
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    const auto events = runtime.Events();
    const auto first_sync = std::find(events.begin(), events.end(), "sync");
    const auto first_retry = std::find(events.begin(), events.end(), "async 4");
    EXPECT_LT(first_sync, first_retry);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayBatchCopyTest, AsyncFailureIsDrainedBeforeReturningFailure) {
    runtime.fail = "async";
    Copier copier(runtime);
    EXPECT_FALSE(copier.Copy(0, Pieces(1)));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
    EXPECT_EQ(events.back(), "sync");
}

TEST_F(HipRelayBatchCopyTest,
       UnknownCompletionRetainsCallUntilSameStreamSettles) {
    runtime.sync_results = {hipErrorUnknown, hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.Copy(0, Pieces());
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    runtime.PermitRetries(1);
    EXPECT_TRUE(runtime.WaitForRetries(2));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    const auto held = runtime.Events();
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    EXPECT_EQ(std::string(destination, sizeof(destination)),
              std::string(4, '\0'));
    EXPECT_EQ(std::count(held.begin(), held.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(held.begin(), held.end(), "destroy stream"), 0);
    EXPECT_EQ(std::count(held.begin(), held.end(), "destroy event"), 0);
    // The test supplies terminal confirmation only after checking that a
    // repeatedly unresolved stream cannot return or destroy its resources.
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 1);
}

TEST_F(HipRelayBatchCopyTest, UnknownPrefixDrainNeverRetriesTheCopy) {
    runtime.fail = "batch";
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    Copier copier(runtime);
    EXPECT_FALSE(copier.Copy(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 0);
}

TEST_F(HipRelayBatchCopyTest, CleanupSelectsEachDeviceAndRestoresContext) {
    {
        Copier copier(runtime);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
        EXPECT_TRUE(copier.Copy(1, Pieces()));
        runtime.current_device = 7;
        runtime.ClearEvents();
    }
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 2);
    EXPECT_EQ(events.back(), "device 7");
    EXPECT_EQ(runtime.current_device, 7);
}

TEST_F(HipRelayBatchCopyTest, CleanupSkipsTornDownRuntime) {
    {
        Copier copier(runtime);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
        runtime.ClearEvents();
        runtime.alive = false;
    }
    EXPECT_TRUE(runtime.Events().empty());
}

TEST_F(HipRelayBatchCopyTest, CleanupFailureIsReportedWithoutRetryLoop) {
    {
        Copier copier(runtime);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
        runtime.ClearEvents();
        runtime.fail = "destroy";
    }
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "clear"), 2);
}

TEST_F(HipRelayBatchCopyTest, EmptyBatchNeedsNoRuntimeCalls) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces(0)));
    EXPECT_TRUE(runtime.Events().empty());
}

TEST_F(HipRelayBatchCopyTest, ReadySourceSkipsOrderingAndCompletesPayload) {
    runtime.defer_payload = true;
    Copier copier(runtime);
    for (size_t count : {1u, 3u, 8194u}) {
        SCOPED_TRACE(count);
        std::memset(destination, 0, sizeof(destination));
        runtime.ClearEvents();
        EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces(count)));
        const auto events = runtime.Events();
        EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
        EXPECT_EQ(runtime.PendingCopies(), 0u);
        EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    }
}

TEST_F(HipRelayBatchCopyTest, OrdinaryCallsAfterReadyReestablishOrdering) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces()));
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces()));
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 4);
}

TEST_F(HipRelayBatchCopyTest, ReadySourceDoesNotUseProducerEventResources) {
    for (const auto* phase : {"event", "record", "wait"}) {
        SCOPED_TRACE(phase);
        FakeHipRuntime runtime;
        runtime.fail = phase;
        Copier copier(runtime);
        EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces()));
        EXPECT_EQ(runtime.Events(),
                  (Events{"device 0",
                          "stream " + std::to_string(hipStreamNonBlocking),
                          "batch 3", "sync"}));
    }
}

TEST_F(HipRelayBatchCopyTest, ReadySourceCreationFailureNeverCopies) {
    for (const auto* phase : {"device", "stream"}) {
        SCOPED_TRACE(phase);
        FakeHipRuntime runtime;
        runtime.fail = phase;
        Copier copier(runtime);
        EXPECT_FALSE(copier.CopyInFromReadySource(0, Pieces()));
        const auto events = runtime.Events();
        EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 0);
    }
}

TEST_F(HipRelayBatchCopyTest, ReadySourceFailedPrefixDrainsBeforeSuffixRetry) {
    runtime.fail = "batch";
    runtime.defer_payload = true;
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces()));
    const auto events = runtime.Events();
    const auto first_sync = std::find(events.begin(), events.end(), "sync");
    const auto first_retry = std::find(events.begin(), events.end(), "async 4");
    EXPECT_LT(first_sync, first_retry);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayBatchCopyTest,
       ReadySourceUnknownCompletionRetainsCallAndStream) {
    runtime.sync_results = {hipErrorUnknown, hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.CopyInFromReadySource(0, Pieces());
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    runtime.PermitRetries(1);
    EXPECT_TRUE(runtime.WaitForRetries(2));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    const auto held = runtime.Events();
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    EXPECT_EQ(std::string(destination, sizeof(destination)),
              std::string(4, '\0'));
    EXPECT_EQ(std::count(held.begin(), held.end(), "destroy stream"), 0);
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 0);
}

TEST_F(HipRelayBatchCopyTest, ReadySourceUnknownPrefixDrainNeverRetries) {
    runtime.fail = "batch";
    runtime.defer_payload = true;
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    Copier copier(runtime);
    EXPECT_FALSE(copier.CopyInFromReadySource(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 0);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST_F(HipRelayBatchCopyTest,
       ReadySourceCleanupSelectsDeviceAndSkipsUnusedEvent) {
    {
        Copier copier(runtime);
        EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces()));
        EXPECT_TRUE(copier.CopyInFromReadySource(1, Pieces()));
        runtime.current_device = 7;
        runtime.ClearEvents();
    }
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 0);
    EXPECT_EQ(events.back(), "device 7");
}

TEST_F(HipRelayBatchCopyTest, ReadySourceEmptyBatchNeedsNoRuntimeCalls) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces(0)));
    EXPECT_TRUE(runtime.Events().empty());
}

TEST_F(HipRelayBatchCopyTest, BatchingOffCopiesEachPieceOnTheOrderedStream) {
    runtime.use_batch = false;
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(1, Pieces()));
    EXPECT_EQ(runtime.CopyStreams(),
              (std::vector<hipStream_t>(3, reinterpret_cast<hipStream_t>(1))));
    EXPECT_EQ(
        runtime.Events(),
        (Events{"device 1", "stream " + std::to_string(hipStreamNonBlocking),
                "event " + std::to_string(hipEventDisableTiming), "record null",
                "wait 0", "async 4", "async 4", "async 4", "sync"}));
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayBatchCopyTest, BatchingOffNeverCallsTheBatchApi) {
    runtime.use_batch = false;
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces(8194)));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count_if(events.begin(), events.end(),
                            [](const std::string& e) {
                                return e.rfind("batch", 0) == 0;
                            }),
              0);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 8194);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
}

TEST_F(HipRelayBatchCopyTest, BatchingOffRefusedPieceDrainsPrefixWithoutRetry) {
    // The second of three per-piece copies is refused: the first is drained,
    // nothing is resubmitted, the third is never submitted, and the call fails.
    runtime.use_batch = false;
    runtime.defer_payload = true;
    runtime.async_fail_at = 2;
    Copier copier(runtime);
    EXPECT_FALSE(copier.Copy(0, Pieces(3)));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
    EXPECT_EQ(events.back(), "sync");
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST(HipRelayUseBatchTest, FollowsTheHipTransportSetting) {
    EXPECT_TRUE(RelayUseBatch(nullptr));
    EXPECT_TRUE(RelayUseBatch("1"));
    EXPECT_TRUE(RelayUseBatch("yes"));
    EXPECT_FALSE(RelayUseBatch("0"));
    EXPECT_FALSE(RelayUseBatch(""));
}

TEST_F(HipRelayBatchCopyTest, BatchingOffUnknownCompletionRetainsCall) {
    runtime.use_batch = false;
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.Copy(0, Pieces());
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
}

TEST_F(HipRelayBatchCopyTest, ReadySourceBatchingOffUsesOnlyAsyncCopies) {
    runtime.use_batch = false;
    runtime.defer_payload = true;
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyInFromReadySource(0, Pieces()));
    EXPECT_EQ(
        runtime.Events(),
        (Events{"device 0", "stream " + std::to_string(hipStreamNonBlocking),
                "async 4", "async 4", "async 4", "sync"}));
    EXPECT_EQ(runtime.CopyStreams(),
              (std::vector<hipStream_t>(3, reinterpret_cast<hipStream_t>(1))));
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayBatchCopyTest, ReadySourceBatchingOffRefusedPrefixDrains) {
    runtime.use_batch = false;
    runtime.defer_payload = true;
    runtime.async_fail_at = 2;
    Copier copier(runtime);
    EXPECT_FALSE(copier.CopyInFromReadySource(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 0);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST_F(HipRelayBatchCopyTest,
       ReadySourceBatchingOffUnknownCompletionRetainsCall) {
    runtime.use_batch = false;
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.CopyInFromReadySource(0, Pieces());
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    const auto held = runtime.Events();
    EXPECT_EQ(std::count(held.begin(), held.end(), "destroy stream"), 0);
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 0);
}

TEST_F(HipRelayBatchCopyTest,
       ReadyOwnerOneHopSkipsOrderingAndCompletesPayload) {
    runtime.defer_payload = true;
    Copier copier(runtime);
    for (size_t count : {1u, 3u, 8194u}) {
        SCOPED_TRACE(count);
        std::memset(destination, 0, sizeof(destination));
        runtime.ClearEvents();
        EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(count), true, false));
        const auto events = runtime.Events();
        EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
        EXPECT_EQ(runtime.PendingCopies(), 0u);
        EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    }
}

TEST_F(HipRelayBatchCopyTest, OwnerOneHopRequiresOptInAndExcludesDirect) {
    for (const bool opt_in : {false, true}) {
        for (const bool direct : {false, true}) {
            SCOPED_TRACE(::testing::Message() << opt_in << "/" << direct);
            FakeHipRuntime runtime;
            Copier copier(runtime);
            EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), opt_in, direct));
            const auto events = runtime.Events();
            const auto ordered = !opt_in || direct ? 1 : 0;
            EXPECT_EQ(std::count(events.begin(), events.end(), "record null"),
                      ordered);
            EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"),
                      ordered);
            EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
        }
    }
}

TEST_F(HipRelayBatchCopyTest, OrdinaryAndDirectAfterReadyReestablishOrdering) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
    EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, true));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(),
                         "stream " + std::to_string(hipStreamNonBlocking)),
              1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 4);
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerDoesNotUseProducerEventResources) {
    for (const auto* phase : {"event", "record", "wait"}) {
        SCOPED_TRACE(phase);
        FakeHipRuntime runtime;
        runtime.fail = phase;
        Copier copier(runtime);
        EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
        EXPECT_EQ(runtime.Events(),
                  (Events{"device 0",
                          "stream " + std::to_string(hipStreamNonBlocking),
                          "batch 3", "sync"}));
    }
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerCreationFailureNeverCopies) {
    for (const auto* phase : {"device", "stream"}) {
        SCOPED_TRACE(phase);
        FakeHipRuntime runtime;
        runtime.fail = phase;
        Copier copier(runtime);
        EXPECT_FALSE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
        const auto events = runtime.Events();
        EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 0);
    }
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerFailedPrefixDrainsBeforeSuffixRetry) {
    runtime.fail = "batch";
    runtime.defer_payload = true;
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
    const auto events = runtime.Events();
    const auto first_sync = std::find(events.begin(), events.end(), "sync");
    const auto first_retry = std::find(events.begin(), events.end(), "async 4");
    EXPECT_LT(first_sync, first_retry);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerUnknownCompletionRetainsCallAndStream) {
    runtime.sync_results = {hipErrorUnknown, hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.CopyOwnerOneHop(0, Pieces(), true, false);
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    runtime.PermitRetries(1);
    EXPECT_TRUE(runtime.WaitForRetries(2));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    const auto held = runtime.Events();
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    EXPECT_EQ(std::string(destination, sizeof(destination)),
              std::string(4, '\0'));
    EXPECT_EQ(std::count(held.begin(), held.end(), "destroy stream"), 0);
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 0);
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerUnknownPrefixDrainNeverRetries) {
    runtime.fail = "batch";
    runtime.defer_payload = true;
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    Copier copier(runtime);
    EXPECT_FALSE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 0);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST_F(HipRelayBatchCopyTest,
       ReadyOwnerCleanupSelectsDeviceAndSkipsUnusedEvent) {
    {
        Copier copier(runtime);
        EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
        EXPECT_TRUE(copier.CopyOwnerOneHop(1, Pieces(), true, false));
        runtime.current_device = 7;
        runtime.ClearEvents();
    }
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 0);
    EXPECT_EQ(events.back(), "device 7");
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerEmptyBatchNeedsNoRuntimeCalls) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(0), true, false));
    EXPECT_TRUE(runtime.Events().empty());
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerBatchingOffUsesOnlyAsyncCopies) {
    runtime.use_batch = false;
    runtime.defer_payload = true;
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
    EXPECT_EQ(
        runtime.Events(),
        (Events{"device 0", "stream " + std::to_string(hipStreamNonBlocking),
                "async 4", "async 4", "async 4", "sync"}));
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerBatchingOffStillOrdersDirect) {
    runtime.use_batch = false;
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOwnerOneHop(0, Pieces(), true, true));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerBatchingOffRefusedPrefixDrains) {
    runtime.use_batch = false;
    runtime.defer_payload = true;
    runtime.async_fail_at = 2;
    Copier copier(runtime);
    EXPECT_FALSE(copier.CopyOwnerOneHop(0, Pieces(), true, false));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 0);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST_F(HipRelayBatchCopyTest,
       ReadyOwnerBatchingOffUnknownCompletionRetainsCall) {
    runtime.use_batch = false;
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.CopyOwnerOneHop(0, Pieces(), true, false);
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 0);
}

TEST(HipRelayCopyTraceTest, ThresholdParsesOnlyWholeNonNegativeMs) {
    EXPECT_EQ(RelayCopyTraceThresholdMs(nullptr), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs(""), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs("x"), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs("-1"), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs("5ms"), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs("0"), 0);
    EXPECT_EQ(RelayCopyTraceThresholdMs("100"), 100);
}

TEST_F(HipRelayBatchCopyTest, TraceOffReadsNoClockAndReportsNothing) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    EXPECT_EQ(runtime.ClockReads(), 0u);
    EXPECT_TRUE(runtime.Traces().empty());
}

TEST_F(HipRelayBatchCopyTest, TraceLeavesTheCallSequenceUnchanged) {
    runtime.use_batch = false;
    Copier plain(runtime);
    EXPECT_TRUE(plain.Copy(1, Pieces()));
    const auto expected = runtime.Events();
    FakeHipRuntime traced_runtime;
    traced_runtime.use_batch = false;
    traced_runtime.trace_threshold_ms = 0;
    Copier traced(traced_runtime);
    EXPECT_TRUE(traced.Copy(1, Pieces()));
    EXPECT_EQ(traced_runtime.Events(), expected);
}

TEST_F(HipRelayBatchCopyTest, TraceReportsPhasesAndRequestContext) {
    runtime.use_batch = false;
    runtime.trace_threshold_ms = 0;
    runtime.sync_cost_ns = 5000000;
    const std::string requester = "p-requester";
    Copier copier(runtime);
    {
        RelayCopyTraceScope scope("onehop", requester, 42, true);
        EXPECT_TRUE(copier.Copy(2, Pieces()));
    }
    const auto traces = runtime.Traces();
    ASSERT_EQ(traces.size(), 1u);
    const auto& t = traces[0];
    EXPECT_STREQ(t.context.path, "onehop");
    EXPECT_EQ(runtime.TraceRequesters()[0], requester);
    EXPECT_EQ(t.context.sequence, 42u);
    EXPECT_TRUE(t.context.write);
    EXPECT_EQ(t.device, 2);
    EXPECT_FALSE(t.batch);
    EXPECT_TRUE(t.ok);
    EXPECT_EQ(t.pieces, 3u);
    EXPECT_EQ(t.bytes, 3 * sizeof(source));
    EXPECT_EQ(t.enqueue_calls, 3u);
    EXPECT_GE(t.drain_ns, 5000000);
    EXPECT_LT(t.drain_ns, 5000100);
    EXPECT_GT(t.set_device_ns, 0);
    EXPECT_GT(t.init_ns, 0);
    EXPECT_GT(t.record_ns, 0);
    EXPECT_GT(t.wait_ns, 0);
    EXPECT_GE(t.enqueue_sum_ns, t.enqueue_max_ns);
    EXPECT_GT(t.enqueue_max_ns, 0);
    EXPECT_GE(t.total_ns, t.set_device_ns + t.init_ns + t.record_ns +
                              t.wait_ns + t.enqueue_sum_ns + t.drain_ns);
    EXPECT_STREQ(CurrentRelayCopyTraceContext().path, "");
}

TEST_F(HipRelayBatchCopyTest, TraceThresholdSkipsFastCalls) {
    runtime.trace_threshold_ms = 1;
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    EXPECT_TRUE(runtime.Traces().empty());
    runtime.sync_cost_ns = 2000000;
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    ASSERT_EQ(runtime.Traces().size(), 1u);
    EXPECT_TRUE(runtime.Traces()[0].batch);
    EXPECT_EQ(runtime.Traces()[0].enqueue_calls, 1u);
}

TEST_F(HipRelayBatchCopyTest, TraceCountsRetriedSuffixAndBothDrains) {
    runtime.trace_threshold_ms = 0;
    runtime.sync_cost_ns = 1000;
    runtime.fail = "batch";
    runtime.fail_index = 1;
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    ASSERT_EQ(runtime.Traces().size(), 1u);
    const auto t = runtime.Traces()[0];
    EXPECT_EQ(t.enqueue_calls, 3u);  // the batch, then two suffix pieces
    EXPECT_GE(t.drain_ns, 2000);
    EXPECT_TRUE(t.ok);
}

TEST_F(HipRelayBatchCopyTest, TraceReportsFailedCallWithoutContext) {
    runtime.trace_threshold_ms = 0;
    runtime.fail = "record";
    Copier copier(runtime);
    EXPECT_FALSE(copier.Copy(0, Pieces()));
    ASSERT_EQ(runtime.Traces().size(), 1u);
    const auto t = runtime.Traces()[0];
    EXPECT_FALSE(t.ok);
    EXPECT_EQ(t.enqueue_calls, 0u);
    EXPECT_EQ(t.drain_ns, 0);
    EXPECT_STREQ(t.context.path, "");
    EXPECT_EQ(runtime.TraceRequesters()[0], "-");
}

TEST(HipRelayCopyTraceTest, NestedScopesRestoreTheOuterContext) {
    const std::string outer = "outer", inner = "inner";
    {
        RelayCopyTraceScope a("owner-slot", outer, 1, false);
        {
            RelayCopyTraceScope b("onehop", inner, 2, true);
            EXPECT_EQ(*CurrentRelayCopyTraceContext().requester, inner);
        }
        EXPECT_STREQ(CurrentRelayCopyTraceContext().path, "owner-slot");
        EXPECT_EQ(*CurrentRelayCopyTraceContext().requester, outer);
        EXPECT_EQ(CurrentRelayCopyTraceContext().sequence, 1u);
    }
    EXPECT_EQ(CurrentRelayCopyTraceContext().requester, nullptr);
}

TEST(HipRelayCopyTraceTest, ThresholdRejectsOverflowWithoutMultiplication) {
    EXPECT_EQ(RelayCopyTraceThresholdMs("9223372036854775808"), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs("999999999999999999999999999"), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs(" 1"), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs("1 "), -1);
    EXPECT_EQ(RelayCopyTraceThresholdMs("9223372036854775807"),
              std::numeric_limits<int64_t>::max());
}

TEST_F(HipRelayBatchCopyTest, LargeTraceThresholdDoesNotOverflow) {
    runtime.trace_threshold_ms = std::numeric_limits<int64_t>::max();
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    EXPECT_TRUE(runtime.Traces().empty());
}

TEST_F(HipRelayBatchCopyTest, TraceReadinessMatrixKeepsTheHipSequence) {
    for (const bool batch : {false, true}) {
        for (int mode = 0; mode < 5; ++mode) {
            SCOPED_TRACE(::testing::Message() << batch << "/" << mode);
            const auto invoke = [&](Copier& copier) {
                if (mode == 0) return copier.Copy(0, Pieces());
                if (mode == 1) return copier.CopyInFromReadySource(0, Pieces());
                return copier.CopyOwnerOneHop(0, Pieces(), mode != 4,
                                              mode == 3);
            };
            FakeHipRuntime plain_runtime, traced_runtime;
            plain_runtime.use_batch = traced_runtime.use_batch = batch;
            traced_runtime.trace_threshold_ms = 0;
            Copier plain(plain_runtime), traced(traced_runtime);
            EXPECT_TRUE(invoke(plain));
            EXPECT_TRUE(invoke(traced));
            EXPECT_EQ(plain_runtime.Events(), traced_runtime.Events());
            EXPECT_EQ(plain_runtime.ClockReads(), 0u);
            ASSERT_EQ(traced_runtime.Traces().size(), 1u);
            const auto trace = traced_runtime.Traces()[0];
            const bool skip = mode == 1 || mode == 2;
            EXPECT_EQ(trace.skip_producer_event, skip);
            EXPECT_EQ(trace.owner_ready_effective, mode == 2);
            EXPECT_EQ(trace.record_ns == 0, skip);
            EXPECT_EQ(trace.wait_ns == 0, skip);
            EXPECT_EQ(trace.total_ns, trace.end_ns - trace.begin_ns);
            EXPECT_GT(trace.begin_ns, 0);
            EXPECT_FALSE(trace.bytes_overflow);
        }
    }
}

TEST_F(HipRelayBatchCopyTest, TraceRecordsFailedInitialization) {
    for (const auto* failed : {"stream", "event"}) {
        SCOPED_TRACE(failed);
        FakeHipRuntime failed_runtime;
        failed_runtime.fail = failed;
        failed_runtime.trace_threshold_ms = 0;
        Copier copier(failed_runtime);
        EXPECT_FALSE(copier.Copy(0, Pieces()));
        ASSERT_EQ(failed_runtime.Traces().size(), 1u);
        const auto trace = failed_runtime.Traces()[0];
        EXPECT_FALSE(trace.ok);
        EXPECT_GT(trace.init_ns, 0);
        EXPECT_EQ(trace.enqueue_calls, 0u);
    }
}

TEST_F(HipRelayBatchCopyTest, ReadyOwnerTraceWaitsForUnknownCompletion) {
    runtime.trace_threshold_ms = 0;
    runtime.use_batch = false;
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.CopyOwnerOneHop(0, Pieces(), true, false);
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_TRUE(runtime.Traces().empty());
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    ASSERT_EQ(runtime.Traces().size(), 1u);
    const auto trace = runtime.Traces()[0];
    EXPECT_FALSE(trace.ok);
    EXPECT_TRUE(trace.owner_ready_effective);
    EXPECT_TRUE(trace.skip_producer_event);
    EXPECT_EQ(trace.enqueue_calls, 3u);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST_F(HipRelayBatchCopyTest, TraceByteCounterSaturatesOnInvalidHugeInput) {
    runtime.trace_threshold_ms = 0;
    runtime.fail = "device";
    auto pieces = Pieces(2);
    pieces[0].length = std::numeric_limits<uint64_t>::max();
    pieces[1].length = 1;
    Copier copier(runtime);
    EXPECT_FALSE(copier.Copy(0, pieces));
    ASSERT_EQ(runtime.Traces().size(), 1u);
    EXPECT_TRUE(runtime.Traces()[0].bytes_overflow);
    EXPECT_EQ(runtime.Traces()[0].bytes, std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(runtime.Traces()[0].enqueue_calls, 0u);
}

TEST(HipRelayTraceSampleTest, PeriodParsesWholeNumbersOnly) {
    EXPECT_EQ(RelayTraceSamplePeriod(nullptr), 0u);
    EXPECT_EQ(RelayTraceSamplePeriod(""), 0u);
    EXPECT_EQ(RelayTraceSamplePeriod("0"), 0u);
    EXPECT_EQ(RelayTraceSamplePeriod("1"), 1u);
    EXPECT_EQ(RelayTraceSamplePeriod("256"), 256u);
    EXPECT_EQ(RelayTraceSamplePeriod("18446744073709551615"), UINT64_MAX);
    for (const char* bad : {"-1", "+2", " 2", "2 ", "x", "2k", "1.5",
                            "18446744073709551616"})
        EXPECT_EQ(RelayTraceSamplePeriod(bad), 0u) << bad;
}

TEST(HipRelayTraceSampleTest, KeyDependsOnlyOnRequesterAndSequence) {
    const uint64_t key = RelayTraceSampleKey("p-requester", 42);
    EXPECT_EQ(key, RelayTraceSampleKey("p-requester", 42));
    EXPECT_NE(key, RelayTraceSampleKey("p-requester", 43));
    EXPECT_NE(key, RelayTraceSampleKey("q-requester", 42));
    // Same request on another thread: same key, same decision.
    uint64_t other = 0;
    std::thread([&] { other = RelayTraceSampleKey("p-requester", 42); })
        .join();
    EXPECT_EQ(other, key);
    // Extremes still hash.
    EXPECT_NE(RelayTraceSampleKey("", 0), RelayTraceSampleKey("", UINT64_MAX));
    EXPECT_FALSE(RelayTraceSampled(key, 0));
    EXPECT_TRUE(RelayTraceSampled(key, 1));
}

TEST(HipRelayTraceSampleTest, PicksAboutOneInPeriodSpreadOverSequences) {
    for (uint64_t period : {128u, 256u}) {
        size_t picked = 0;
        const size_t total = 1 << 18;
        for (const char* requester : {"pA", "pB"}) {
            for (uint64_t seq = 0; seq < total / 2; ++seq)
                picked += RelayTraceSampled(
                    RelayTraceSampleKey(requester, seq), period);
        }
        const double expected = double(total) / period;
        EXPECT_GT(picked, expected * 0.85) << period;
        EXPECT_LT(picked, expected * 1.15) << period;
    }
}

TEST(HipRelayTraceSampleTest, OnlyOwnerPathsCount) {
    EXPECT_TRUE(RelayTraceOwnerPath("onehop"));
    EXPECT_TRUE(RelayTraceOwnerPath("owner-slot"));
    EXPECT_FALSE(RelayTraceOwnerPath("requester-slot"));
    EXPECT_FALSE(RelayTraceOwnerPath(""));
    EXPECT_FALSE(RelayTraceOwnerPath(nullptr));
}

TEST_F(HipRelayBatchCopyTest, SamplingOffKeepsTheThresholdSelection) {
    runtime.trace_threshold_ms = 0;
    const std::string requester = "p";
    Copier copier(runtime);
    {
        RelayCopyTraceScope scope("onehop", requester, 7, false);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
    }
    ASSERT_EQ(runtime.Traces().size(), 1u);
    const auto t = runtime.Traces()[0];
    EXPECT_FALSE(t.sampled);
    EXPECT_EQ(t.sample_period, 0u);
    EXPECT_EQ(t.sample_key, 0u);
}

TEST_F(HipRelayBatchCopyTest, SampledOwnerCopyIsReportedWithoutThreshold) {
    runtime.trace_sample_period = 1;  // every owner-side request
    const std::string requester = "p";
    Copier copier(runtime);
    for (const char* path : {"onehop", "owner-slot"}) {
        RelayCopyTraceScope scope(path, requester, 9, true);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
    }
    const auto traces = runtime.Traces();
    ASSERT_EQ(traces.size(), 2u);
    for (const auto& t : traces) {
        EXPECT_TRUE(t.sampled);
        EXPECT_EQ(t.sample_period, 1u);
        EXPECT_EQ(t.sample_key, RelayTraceSampleKey(requester, 9));
        EXPECT_EQ(t.context.sequence, 9u);
        EXPECT_EQ(t.enqueue_calls, 1u);
    }
}

TEST_F(HipRelayBatchCopyTest, RequesterCopiesAreSampledBelowSlowThreshold) {
    runtime.trace_sample_period = 1;
    runtime.trace_threshold_ms = 100;
    const std::string requester = "p";
    Copier copier(runtime);
    {
        RelayCopyTraceScope scope("requester-slot", requester, 9, false);
        EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces()));
    }
    ASSERT_EQ(runtime.Traces().size(), 1u);
    EXPECT_TRUE(runtime.Traces()[0].sampled);
    EXPECT_TRUE(runtime.Traces()[0].skip_producer_event);
    EXPECT_FALSE(runtime.Traces()[0].owner_ready_effective);
    EXPECT_EQ(runtime.Traces()[0].sample_key,
              RelayTraceSampleKey(requester, 9));
    EXPECT_LT(runtime.Traces()[0].total_ns, 100000000);
    runtime.trace_threshold_ms = -1;
    const auto reads = runtime.ClockReads();
    EXPECT_TRUE(copier.Copy(0, Pieces()));  // no scope
    EXPECT_EQ(runtime.Traces().size(), 1u);
    EXPECT_EQ(runtime.ClockReads(), reads);
}

TEST_F(HipRelayBatchCopyTest, UnsampledRequesterCopiesStayUntimed) {
    runtime.trace_sample_period = 128;
    const std::string requester = "p";
    uint64_t sequence = 0;
    while (RelayTraceSampled(RelayTraceSampleKey(requester, sequence), 128))
        ++sequence;
    RelayCopyTraceScope scope("requester-slot", requester, sequence, false);
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces()));
    EXPECT_TRUE(runtime.Traces().empty());
    EXPECT_EQ(runtime.ClockReads(), 0u);
}

TEST_F(HipRelayBatchCopyTest, RequesterSamplingPreservesCopyCalls) {
    FakeHipRuntime plain;
    Copier baseline(plain);
    EXPECT_TRUE(baseline.CopyOutToReadyDestination(0, Pieces()));
    runtime.trace_sample_period = 1;
    const std::string requester = "p";
    RelayCopyTraceScope scope("requester-slot", requester, 9, false);
    Copier sampled(runtime);
    EXPECT_TRUE(sampled.CopyOutToReadyDestination(0, Pieces()));
    EXPECT_EQ(runtime.Events(), plain.Events());
    ASSERT_EQ(runtime.Traces().size(), 1u);
}

TEST_F(HipRelayBatchCopyTest, UnsampledOwnerCopiesAreNotTimed) {
    runtime.trace_sample_period = 256;
    const std::string requester = "p";
    // Find one sequence that is picked and one that is not.
    uint64_t picked = UINT64_MAX, skipped = UINT64_MAX;
    for (uint64_t seq = 0; picked == UINT64_MAX || skipped == UINT64_MAX;
         ++seq) {
        const bool s = RelayTraceSampled(RelayTraceSampleKey(requester, seq),
                                         256);
        (s ? picked : skipped) = std::min(s ? picked : skipped, seq);
    }
    Copier copier(runtime);
    {
        RelayCopyTraceScope scope("onehop", requester, skipped, false);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
    }
    EXPECT_EQ(runtime.ClockReads(), 0u);
    {
        RelayCopyTraceScope scope("onehop", requester, picked, false);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
    }
    ASSERT_EQ(runtime.Traces().size(), 1u);
    EXPECT_EQ(runtime.Traces()[0].context.sequence, picked);
    EXPECT_TRUE(runtime.Traces()[0].sampled);
}

TEST_F(HipRelayBatchCopyTest, SlowCallsStayReportedWhenNotSampled) {
    runtime.trace_threshold_ms = 1;
    runtime.trace_sample_period = 256;
    runtime.sync_cost_ns = 2000000;
    const std::string requester = "p";
    uint64_t skipped = 0;
    while (RelayTraceSampled(RelayTraceSampleKey(requester, skipped), 256))
        ++skipped;
    Copier copier(runtime);
    {
        RelayCopyTraceScope scope("onehop", requester, skipped, false);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
    }
    {
        // Requester side keeps the threshold too.
        RelayCopyTraceScope scope("requester-slot", requester, skipped, false);
        EXPECT_TRUE(copier.Copy(0, Pieces()));
    }
    const auto traces = runtime.Traces();
    ASSERT_EQ(traces.size(), 2u);
    for (const auto& t : traces) EXPECT_FALSE(t.sampled);
}

TEST(HipRelayTraceSampleTest, AsciiWhitespaceAndSignsAreRejected) {
    for (const char* space : {" ", "\t", "\n", "\r", "\v", "\f"}) {
        for (const char* token : {"2", "+2", "-1"}) {
            const std::string value = std::string(space) + token;
            EXPECT_EQ(RelayTraceSamplePeriod(value.c_str()), 0u);
        }
        const std::string trailing = std::string("2") + space;
        EXPECT_EQ(RelayTraceSamplePeriod(trailing.c_str()), 0u);
    }
}

TEST(HipRelayD2DNoCUTest, FlagParsesLikeAnOptIn) {
    EXPECT_FALSE(RelayUseD2DNoCU(nullptr));
    EXPECT_FALSE(RelayUseD2DNoCU(""));
    EXPECT_FALSE(RelayUseD2DNoCU("0"));
    EXPECT_TRUE(RelayUseD2DNoCU("1"));
    EXPECT_TRUE(RelayUseD2DNoCU("on"));
}

TEST(HipRelayD2DNoCUTest, OnlyDeviceToDeviceQualifies) {
    using K = RelayPointerKind;
    EXPECT_TRUE(RelayPieceUsesNoCU(K::kDevice, K::kDevice));
    for (K a : {K::kUnknown, K::kHost, K::kDevice})
        for (K b : {K::kUnknown, K::kHost})
            EXPECT_FALSE(RelayPieceUsesNoCU(a, b));
    EXPECT_FALSE(RelayPieceUsesNoCU(K::kHost, K::kDevice));
    EXPECT_FALSE(RelayPieceUsesNoCU(K::kUnknown, K::kDevice));
}

class HipRelayD2DNoCUCopyTest : public HipRelayBatchCopyTest {
   protected:
    void MarkDevice(const void* p) { runtime.kinds[p] = RelayPointerKind::kDevice; }
    void MarkHost(const void* p) { runtime.kinds[p] = RelayPointerKind::kHost; }
    std::vector<std::string> Baseline(bool batch) {
        FakeHipRuntime plain;
        plain.use_batch = batch;
        char src[4] = {'t', 'e', 's', 't'};
        char dst[4] = {};
        Copier copier(plain);
        EXPECT_TRUE(copier.Copy(
            1, std::vector<Piece>(3, Piece{dst, src, sizeof(src)})));
        return plain.Events();
    }
};

TEST_F(HipRelayD2DNoCUCopyTest, FlagOffKeepsTheCallSequenceAndNeverClassifies) {
    runtime.use_batch = false;
    MarkDevice(destination);
    MarkDevice(source);
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(1, Pieces()));
    EXPECT_EQ(runtime.Events(), Baseline(false));
    EXPECT_EQ(runtime.ClassifyCalls(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayD2DNoCUCopyTest, BatchingKeepsItsPathWithTheFlagOn) {
    runtime.use_batch = true;
    runtime.d2d_nocu = true;
    MarkDevice(destination);
    MarkDevice(source);
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(1, Pieces()));
    EXPECT_EQ(runtime.Events(), Baseline(true));
    EXPECT_EQ(runtime.ClassifyCalls(), 0u);
}

TEST_F(HipRelayD2DNoCUCopyTest, DeviceToDevicePiecesUseNoCUOnTheSameStream) {
    runtime.use_batch = false;
    runtime.d2d_nocu = true;
    MarkDevice(destination);
    MarkDevice(source);
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(1, Pieces()));
    EXPECT_EQ(
        runtime.Events(),
        (Events{"device 1", "stream " + std::to_string(hipStreamNonBlocking),
                "event " + std::to_string(hipEventDisableTiming), "record null",
                "wait 0", "nocu 4", "nocu 4", "nocu 4", "sync"}));
    const auto streams = runtime.CopyStreams();
    ASSERT_EQ(streams.size(), 3u);
    EXPECT_EQ(streams[0], streams[1]);
    EXPECT_EQ(streams[1], streams[2]);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayD2DNoCUCopyTest, MixedPiecesChooseEachKindInOrder) {
    runtime.use_batch = false;
    runtime.d2d_nocu = true;
    char host_src[4] = {'h', 'o', 's', 't'};
    char unknown_dst[4] = {};
    MarkDevice(destination);
    MarkDevice(source);
    MarkHost(host_src);
    std::vector<Piece> pieces = {{destination, source, 4},
                                 {destination, host_src, 3},
                                 {unknown_dst, source, 2},
                                 {destination, source, 1}};
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, pieces));
    const auto events = runtime.Events();
    std::vector<std::string> copies;
    for (const auto& e : events)
        if (e.rfind("nocu", 0) == 0 || e.rfind("async", 0) == 0)
            copies.push_back(e);
    EXPECT_EQ(copies,
              (Events{"nocu 4", "async 3", "async 2", "nocu 1"}));
    EXPECT_EQ(runtime.ClassifyCalls(), 8u);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
}

TEST_F(HipRelayD2DNoCUCopyTest, UnknownPointersFallBackToTheDefaultKind) {
    runtime.use_batch = false;
    runtime.d2d_nocu = true;  // nothing marked: every query is unknown
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "nocu 4"), 0);
}

TEST_F(HipRelayD2DNoCUCopyTest, RefusedNoCUPieceDrainsPrefixWithoutRetry) {
    runtime.use_batch = false;
    runtime.d2d_nocu = true;
    runtime.defer_payload = true;
    runtime.async_fail_at = 2;
    MarkDevice(destination);
    MarkDevice(source);
    Copier copier(runtime);
    EXPECT_FALSE(copier.Copy(0, Pieces(3)));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "nocu 4"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
    EXPECT_EQ(events.back(), "sync");
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST_F(HipRelayD2DNoCUCopyTest, TraceCountsNoCUAttempts) {
    runtime.use_batch = false;
    runtime.d2d_nocu = true;
    runtime.trace_threshold_ms = 0;
    char host_src[4] = {'h', 'o', 's', 't'};
    MarkDevice(destination);
    MarkDevice(source);
    MarkHost(host_src);
    std::vector<Piece> pieces = {{destination, source, 4},
                                 {destination, host_src, 4}};
    Copier copier(runtime);
    EXPECT_TRUE(copier.Copy(0, pieces));
    ASSERT_EQ(runtime.Traces().size(), 1u);
    EXPECT_EQ(runtime.Traces()[0].nocu_attempted_pieces, 1u);
    EXPECT_EQ(runtime.Traces()[0].enqueue_calls, 2u);
}

TEST_F(HipRelayBatchCopyTest,
       ReadyDestinationSkipsOrderingAndCompletesPayload) {
    runtime.defer_payload = true;
    Copier copier(runtime);
    for (size_t count : {1u, 3u, 8194u}) {
        SCOPED_TRACE(count);
        std::memset(destination, 0, sizeof(destination));
        runtime.ClearEvents();
        EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces(count)));
        const auto events = runtime.Events();
        EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 1);
        EXPECT_EQ(runtime.PendingCopies(), 0u);
        EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    }
}

TEST_F(HipRelayBatchCopyTest,
       OrdinaryCallsAfterReadyDestinationReestablishOrdering) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces()));
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces()));
    EXPECT_TRUE(copier.Copy(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "record null"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "wait 0"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 4);
}

TEST_F(HipRelayBatchCopyTest,
       ReadyDestinationDoesNotUseProducerEventResources) {
    for (const auto* phase : {"event", "record", "wait"}) {
        SCOPED_TRACE(phase);
        FakeHipRuntime runtime;
        runtime.fail = phase;
        Copier copier(runtime);
        EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces()));
        EXPECT_EQ(runtime.Events(),
                  (Events{"device 0",
                          "stream " + std::to_string(hipStreamNonBlocking),
                          "batch 3", "sync"}));
    }
}

TEST_F(HipRelayBatchCopyTest, ReadyDestinationCreationFailureNeverCopies) {
    for (const auto* phase : {"device", "stream"}) {
        SCOPED_TRACE(phase);
        FakeHipRuntime runtime;
        runtime.fail = phase;
        Copier copier(runtime);
        EXPECT_FALSE(copier.CopyOutToReadyDestination(0, Pieces()));
        const auto events = runtime.Events();
        EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 0);
        EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 0);
    }
}

TEST_F(HipRelayBatchCopyTest,
       ReadyDestinationFailedPrefixDrainsBeforeSuffixRetry) {
    runtime.fail = "batch";
    runtime.defer_payload = true;
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces()));
    const auto events = runtime.Events();
    const auto first_sync = std::find(events.begin(), events.end(), "sync");
    const auto first_retry = std::find(events.begin(), events.end(), "async 4");
    EXPECT_LT(first_sync, first_retry);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 2);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
}

TEST_F(HipRelayBatchCopyTest,
       ReadyDestinationUnknownCompletionRetainsCallAndStream) {
    runtime.sync_results = {hipErrorUnknown, hipErrorUnknown, hipSuccess};
    runtime.gate_retries = true;
    runtime.defer_payload = true;
    auto worker = std::async(std::launch::async, [&] {
        Copier copier(runtime);
        return copier.CopyOutToReadyDestination(0, Pieces());
    });
    EXPECT_TRUE(runtime.WaitForRetries(1));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    runtime.PermitRetries(1);
    EXPECT_TRUE(runtime.WaitForRetries(2));
    EXPECT_EQ(worker.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);
    const auto held = runtime.Events();
    EXPECT_EQ(runtime.PendingCopies(), 3u);
    EXPECT_EQ(std::string(destination, sizeof(destination)),
              std::string(4, '\0'));
    EXPECT_EQ(std::count(held.begin(), held.end(), "destroy stream"), 0);
    runtime.PermitRetries(SIZE_MAX);
    EXPECT_FALSE(worker.get());
    EXPECT_EQ(runtime.PendingCopies(), 0u);
    EXPECT_EQ(std::memcmp(destination, source, sizeof(source)), 0);
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "sync"), 3);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 0);
}

TEST_F(HipRelayBatchCopyTest, ReadyDestinationUnknownPrefixDrainNeverRetries) {
    runtime.fail = "batch";
    runtime.defer_payload = true;
    runtime.sync_results = {hipErrorUnknown, hipSuccess};
    Copier copier(runtime);
    EXPECT_FALSE(copier.CopyOutToReadyDestination(0, Pieces()));
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "batch 3"), 1);
    EXPECT_EQ(std::count(events.begin(), events.end(), "async 4"), 0);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

TEST_F(HipRelayBatchCopyTest,
       ReadyDestinationCleanupSelectsDeviceAndSkipsUnusedEvent) {
    {
        Copier copier(runtime);
        EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces()));
        EXPECT_TRUE(copier.CopyOutToReadyDestination(1, Pieces()));
        runtime.current_device = 7;
        runtime.ClearEvents();
    }
    const auto events = runtime.Events();
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy stream"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "destroy event"), 0);
    EXPECT_EQ(events.back(), "device 7");
}

TEST_F(HipRelayBatchCopyTest, ReadyDestinationEmptyBatchNeedsNoRuntimeCalls) {
    Copier copier(runtime);
    EXPECT_TRUE(copier.CopyOutToReadyDestination(0, Pieces(0)));
    EXPECT_TRUE(runtime.Events().empty());
}

TEST_F(HipRelayD2DNoCUCopyTest, TraceIncludesRefusedNoCUAttempt) {
    runtime.use_batch = false;
    runtime.d2d_nocu = true;
    runtime.defer_payload = true;
    runtime.async_fail_at = 2;
    runtime.trace_threshold_ms = 0;
    char targets[3][4] = {};
    MarkDevice(source);
    std::vector<Piece> pieces;
    for (auto& target : targets) {
        MarkDevice(target);
        pieces.push_back({target, source, sizeof(source)});
    }
    Copier copier(runtime);
    EXPECT_FALSE(copier.Copy(0, pieces));
    ASSERT_EQ(runtime.Traces().size(), 1u);
    EXPECT_EQ(runtime.Traces()[0].nocu_attempted_pieces, 2u);
    EXPECT_EQ(runtime.Traces()[0].enqueue_calls, 2u);
    EXPECT_FALSE(runtime.Traces()[0].ok);
    EXPECT_EQ(runtime.ClassifyCalls(), 4u);
    EXPECT_EQ(std::memcmp(targets[0], source, sizeof(source)), 0);
    EXPECT_EQ(targets[1][0], 0);
    EXPECT_EQ(targets[2][0], 0);
    EXPECT_EQ(runtime.PendingCopies(), 0u);
}

}  // namespace
}  // namespace mooncake::store::device_relay_detail
