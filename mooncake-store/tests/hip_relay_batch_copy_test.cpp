#include "../src/hip_relay_batch_copy.h"

#include <gtest/gtest.h>

#include <condition_variable>
#include <cstring>
#include <future>
#include <mutex>
#include <string>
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
    std::vector<hipStream_t> CopyStreams() {
        std::lock_guard lock(mutex_);
        return copy_streams_;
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
    size_t async_fail_at = 0;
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

}  // namespace
}  // namespace mooncake::store::device_relay_detail
