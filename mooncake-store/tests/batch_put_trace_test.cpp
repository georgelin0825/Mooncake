#include "../src/batch_put_trace.h"

#include <gtest/gtest.h>

#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mooncake::batch_put_trace {
namespace {

thread_local uint64_t fake_now = 100;
thread_local uint64_t clock_calls = 0;
std::mutex records_mutex;
std::vector<Record> records;

uint64_t FakeClock() noexcept {
    ++clock_calls;
    return fake_now;
}
void Capture(const Record& record) {
    std::lock_guard<std::mutex> lock(records_mutex);
    records.push_back(record);
}
void ThrowingSink(const Record&) { throw std::runtime_error("sink failed"); }

class BatchPutTraceTest : public ::testing::Test {
   protected:
    void SetUp() override {
        ASSERT_EQ(current, nullptr);
        records.clear();
        fake_now = 100;
        clock_calls = 0;
    }
    void TearDown() override { EXPECT_EQ(current, nullptr); }
    Config enabled{true, 0};
    Hooks hooks{FakeClock, Capture};
};

TEST_F(BatchPutTraceTest, DisabledDoesNotReadClockAllocateIdOrEmit) {
    const auto id = next_id.load();
    {
        Scope scope(Api::kRealBatchPutFrom, 17, Config{}, hooks);
        ScopedPhase phase(Phase::kPrepare, scope.state());
        scope.AddBytes(1000);
        scope.ResultsReturned(
            std::vector<int>{0, -200}, [](int c) { return c; }, -200);
        EXPECT_EQ(scope.record(), nullptr);
        EXPECT_EQ(current, nullptr);
    }
    EXPECT_EQ(clock_calls, 0);
    EXPECT_EQ(next_id.load(), id);
    EXPECT_TRUE(records.empty());
}

TEST_F(BatchPutTraceTest, JoinedClientEmitsOneRecordWithResultsAndPhases) {
    {
        Scope outer(Api::kRealBatchPutFrom, 3, enabled, hooks);
        outer.AddBytes(90);
        {
            Scope client(Api::kClientBatchPut, 3, enabled, hooks);
            EXPECT_EQ(client.state(), outer.state());
            ScopedPhase phase(Phase::kClient, client.state());
            fake_now += 200;
            client.ResultsReturned(
                std::vector<int>{0, 0, -200}, [](int c) { return c; }, -200);
        }
        fake_now += 50;
    }
    ASSERT_EQ(records.size(), 1);
    const auto& r = records.front();
    EXPECT_TRUE(r.client_entered);
    EXPECT_TRUE(r.results_known);
    EXPECT_EQ(r.requested_bytes, 90);
    EXPECT_EQ(r.key_count, 3);
    EXPECT_EQ(r.result_count, 3);
    EXPECT_EQ(r.ok_count, 2);
    EXPECT_EQ(r.error_count, 1);
    EXPECT_EQ(r.no_available_handle_count, 1);
    EXPECT_EQ(r.end_ns - r.begin_ns, 250);
    EXPECT_EQ(r.phases[static_cast<size_t>(Phase::kClient)].duration_ns, 200);
    EXPECT_EQ(r.phases[static_cast<size_t>(Phase::kStart)].calls, 0);
    EXPECT_EQ(r.pid, getpid());
    EXPECT_EQ(r.native_tid, syscall(SYS_gettid));
}

TEST_F(BatchPutTraceTest, ThresholdIncludesBoundaryAndSuppressesFastCalls) {
    for (const auto duration : {9, 10, 11}) {
        Scope scope(Api::kClientBatchPut, 1, Config{true, 10}, hooks);
        fake_now += duration;
    }
    ASSERT_EQ(records.size(), 2);
    EXPECT_EQ(records[0].end_ns - records[0].begin_ns, 10);
    EXPECT_EQ(records[1].end_ns - records[1].begin_ns, 11);
}

TEST_F(BatchPutTraceTest, EarlyReturnStillEmitsResult) {
    const auto call = [&] {
        Scope scope(Api::kRealBatchPutFrom, 1, enabled, hooks);
        fake_now += 20;
        const std::vector<int> failed{-1};
        scope.ResultsReturned(failed, [](int c) { return c; }, -200);
        return failed;
    };
    EXPECT_EQ(call(), std::vector<int>{-1});
    ASSERT_EQ(records.size(), 1);
    EXPECT_FALSE(records[0].client_entered);
    EXPECT_TRUE(records[0].results_known);
    EXPECT_EQ(records[0].error_count, 1);
}

TEST_F(BatchPutTraceTest, ExceptionClosesPhaseAndDoesNotClaimReturnedResults) {
    EXPECT_THROW(
        {
            Scope scope(Api::kClientBatchPut, 1, enabled, hooks);
            scope.ResultsReturned(
                std::vector<int>{0}, [](int c) { return c; }, -200);
            ScopedPhase phase(Phase::kWait, scope.state());
            fake_now += 2000;
            throw std::runtime_error("business exception");
        },
        std::runtime_error);
    ASSERT_EQ(records.size(), 1);
    EXPECT_TRUE(records[0].exception);
    EXPECT_FALSE(records[0].results_known);
    const auto& phase = records[0].phases[static_cast<size_t>(Phase::kWait)];
    EXPECT_EQ(phase.exceptions, 1);
    EXPECT_EQ(phase.duration_ns, 2000);
}

TEST_F(BatchPutTraceTest, LoggingFailureDoesNotEscapeNormalOrExceptionalExit) {
    EXPECT_NO_THROW({
        Scope scope(Api::kClientBatchPut, 1, enabled,
                    Hooks{FakeClock, ThrowingSink});
        fake_now += 10;
    });
    EXPECT_THROW(
        {
            Scope scope(Api::kClientBatchPut, 1, enabled,
                        Hooks{FakeClock, ThrowingSink});
            throw std::logic_error("original");
        },
        std::logic_error);
}

TEST_F(BatchPutTraceTest, NestedCallsRestoreParentContext) {
    uint64_t parent_id;
    {
        Scope parent(Api::kClientBatchPut, 1, enabled, hooks);
        parent_id = parent.record()->batch_id;
        {
            Scope nested(Api::kClientBatchPut, 2, enabled, hooks);
            EXPECT_NE(nested.state(), parent.state());
            EXPECT_EQ(nested.record()->parent_batch_id, parent_id);
            fake_now += 7;
        }
        EXPECT_EQ(current, parent.state());
        fake_now += 3;
    }
    ASSERT_EQ(records.size(), 2);
    EXPECT_EQ(records[0].parent_batch_id, parent_id);
    EXPECT_EQ(records[1].batch_id, parent_id);
    EXPECT_EQ(records[1].parent_batch_id, 0);
}

TEST_F(BatchPutTraceTest, RepeatedRpcKeepsSumSeparateFromEnclosingSpan) {
    {
        Scope scope(Api::kClientBatchPut, 1, enabled, hooks);
        ScopedPhase start(Phase::kStart, scope.state());
        {
            ScopedPhase rpc(Phase::kStartRpc);
            fake_now += 20;
        }
        fake_now += 10;
        {
            ScopedPhase rpc(Phase::kStartRpc);
            fake_now += 30;
        }
    }
    ASSERT_EQ(records.size(), 1);
    const auto& rpc = records[0].phases[static_cast<size_t>(Phase::kStartRpc)];
    EXPECT_EQ(rpc.calls, 2);
    EXPECT_EQ(rpc.duration_ns, 50);
    EXPECT_EQ(rpc.end_ns - rpc.begin_ns, 60);
    EXPECT_EQ(records[0].phases[static_cast<size_t>(Phase::kStart)].duration_ns,
              60);
}

TEST_F(BatchPutTraceTest, ExplicitPhaseEndIsIdempotent) {
    {
        Scope scope(Api::kClientBatchPut, 1, enabled, hooks);
        ScopedPhase phase(Phase::kPrepare, scope.state());
        fake_now += 5;
        phase.End();
        phase.End();
        fake_now += 8;
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_EQ(
        records[0].phases[static_cast<size_t>(Phase::kPrepare)].duration_ns, 5);
}

TEST_F(BatchPutTraceTest, ByteOverflowIsExplicit) {
    {
        Scope scope(Api::kClientBatchPut, 2, enabled, hooks);
        scope.AddBytes(std::numeric_limits<uint64_t>::max());
        scope.AddBytes(1);
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_FALSE(records[0].requested_bytes_valid);
    EXPECT_EQ(records[0].requested_bytes, std::numeric_limits<uint64_t>::max());
}

TEST_F(BatchPutTraceTest, ClockRegressionIsExplicit) {
    {
        Scope scope(Api::kClientBatchPut, 1, enabled, hooks);
        ScopedPhase phase(Phase::kWait, scope.state());
        fake_now -= 10;
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_FALSE(records[0].clock_valid);
}

TEST_F(BatchPutTraceTest, ConcurrentCallsHaveUniqueIdsAndThreadLocalContexts) {
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([&] {
            for (int j = 0; j < 100; ++j) {
                Scope scope(Api::kClientBatchPut, 1, enabled,
                            Hooks{MonotonicNs, Capture});
                EXPECT_EQ(current, scope.state());
            }
            EXPECT_EQ(current, nullptr);
        });
    }
    for (auto& thread : threads) thread.join();
    ASSERT_EQ(records.size(), 400);
    std::set<uint64_t> ids;
    std::set<long> tids;
    for (const auto& r : records) {
        EXPECT_TRUE(r.clock_valid);
        EXPECT_EQ(r.parent_batch_id, 0);
        ids.insert(r.batch_id);
        tids.insert(r.native_tid);
    }
    EXPECT_EQ(ids.size(), 400);
    EXPECT_EQ(tids.size(), 4);
}

TEST_F(BatchPutTraceTest, FormattingIncludesClockAndNullUnvisitedPhases) {
    Record record;
    const auto text = Format(record);
    EXPECT_NE(text.find("[BATCH-PUT-TRACE] {"), std::string::npos);
    EXPECT_NE(text.find("\"clock_domain\":\"CLOCK_MONOTONIC\""),
              std::string::npos);
    EXPECT_NE(text.find("\"start_rpc\":null"), std::string::npos);
    EXPECT_NE(text.find("\"results_known\":false"), std::string::npos);
    EXPECT_EQ(text.find("buffer_address"), std::string::npos);
}

class EnvGuard {
   public:
    explicit EnvGuard(const char* name) : name_(name) {
        if (const char* value = std::getenv(name)) old_ = value;
    }
    ~EnvGuard() {
        if (old_)
            setenv(name_, old_->c_str(), 1);
        else
            unsetenv(name_);
    }

   private:
    const char* name_;
    std::optional<std::string> old_;
};

TEST_F(BatchPutTraceTest, EnvironmentDefaultsAndExplicitOptIn) {
    EnvGuard enabled_guard("MC_STORE_BATCH_PUT_TRACE");
    EnvGuard threshold_guard("MC_STORE_BATCH_PUT_TRACE_SLOW_US");
    unsetenv("MC_STORE_BATCH_PUT_TRACE");
    unsetenv("MC_STORE_BATCH_PUT_TRACE_SLOW_US");
    EXPECT_FALSE(Config::FromEnvironment().enabled);
    EXPECT_EQ(Config::FromEnvironment().slow_ns, 100000000);
    for (const char* value : {"1", "true", "on"}) {
        setenv("MC_STORE_BATCH_PUT_TRACE", value, 1);
        EXPECT_TRUE(Config::FromEnvironment().enabled);
    }
    for (const char* value : {"0", "false", "off", "invalid", ""}) {
        setenv("MC_STORE_BATCH_PUT_TRACE", value, 1);
        EXPECT_FALSE(Config::FromEnvironment().enabled);
    }
}

TEST_F(BatchPutTraceTest,
       EnvironmentThresholdUsesMicrosecondsAndRejectsOverflow) {
    EnvGuard threshold_guard("MC_STORE_BATCH_PUT_TRACE_SLOW_US");
    setenv("MC_STORE_BATCH_PUT_TRACE_SLOW_US", "123", 1);
    EXPECT_EQ(Config::FromEnvironment().slow_ns, 123000);
    setenv("MC_STORE_BATCH_PUT_TRACE_SLOW_US", "0", 1);
    EXPECT_EQ(Config::FromEnvironment().slow_ns, 0);
    for (const char* value :
         {"-1", "abc", "10ms", "18446744073709551615", ""}) {
        setenv("MC_STORE_BATCH_PUT_TRACE_SLOW_US", value, 1);
        EXPECT_EQ(Config::FromEnvironment().slow_ns, 100000000);
    }
}

}  // namespace
}  // namespace mooncake::batch_put_trace
