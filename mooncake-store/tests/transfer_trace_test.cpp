#include "../src/transfer_trace.h"

#include <gtest/gtest.h>

#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace mooncake::transfer_trace {
namespace {

std::atomic<uint64_t> now_ns{100};
std::atomic<uint64_t> clock_calls{0};
std::mutex records_mutex;
std::vector<Record> records;

uint64_t FakeClock() noexcept {
    clock_calls.fetch_add(1);
    return now_ns.load();
}
void Capture(const Record& record) {
    std::lock_guard<std::mutex> lock(records_mutex);
    records.push_back(record);
}
void ThrowingSink(const Record&) { throw std::runtime_error("sink failed"); }

class TransferTraceTest : public ::testing::Test {
   protected:
    void SetUp() override {
        ASSERT_EQ(current, nullptr);
        ASSERT_EQ(batch_get_call_id, 0);
        now_ns = 100;
        clock_calls = 0;
        records.clear();
    }
    void TearDown() override {
        EXPECT_EQ(current, nullptr);
        EXPECT_EQ(batch_get_call_id, 0);
    }
    Config enabled{true, 0};
    Hooks hooks{FakeClock, Capture};
};

TEST_F(TransferTraceTest, EnvironmentValuesAreStrictAndOverflowSafe) {
    const char* old_enabled = std::getenv("MC_STORE_TRANSFER_TRACE");
    const char* old_slow = std::getenv("MC_STORE_TRANSFER_TRACE_SLOW_US");
    const std::optional<std::string> saved_enabled =
        old_enabled ? std::optional<std::string>(old_enabled) : std::nullopt;
    const std::optional<std::string> saved_slow =
        old_slow ? std::optional<std::string>(old_slow) : std::nullopt;
    for (const char* value : {"1", "true", "on"}) {
        setenv("MC_STORE_TRANSFER_TRACE", value, 1);
        EXPECT_TRUE(Config::FromEnvironment().enabled);
    }
    setenv("MC_STORE_TRANSFER_TRACE", "TRUE", 1);
    EXPECT_FALSE(Config::FromEnvironment().enabled);
    for (const char* value : {"-1", "9x", "18446744073709552"}) {
        setenv("MC_STORE_TRANSFER_TRACE_SLOW_US", value, 1);
        EXPECT_EQ(Config::FromEnvironment().slow_ns, 100000000ULL);
    }
    setenv("MC_STORE_TRANSFER_TRACE_SLOW_US", "0", 1);
    EXPECT_EQ(Config::FromEnvironment().slow_ns, 0ULL);
    setenv("MC_STORE_TRANSFER_TRACE_SLOW_US", "123", 1);
    EXPECT_EQ(Config::FromEnvironment().slow_ns, 123000ULL);
    if (saved_enabled)
        setenv("MC_STORE_TRANSFER_TRACE", saved_enabled->c_str(), 1);
    else
        unsetenv("MC_STORE_TRANSFER_TRACE");
    if (saved_slow)
        setenv("MC_STORE_TRANSFER_TRACE_SLOW_US", saved_slow->c_str(), 1);
    else
        unsetenv("MC_STORE_TRANSFER_TRACE_SLOW_US");
}

TEST_F(TransferTraceTest, DisabledDoesNotReadClockAllocateIdOrEmit) {
    const auto id = next_id.load();
    {
        BatchGetScope api(Config{});
        Scope scope(true, true, 1, Config{}, hooks);
        scope.AddTransfer("local:1", "remote:2", 10, 2);
        SetPath("TRANSFER_ENGINE");
        SetBatch(123);
        EXPECT_EQ(current, nullptr);
    }
    EXPECT_EQ(next_id.load(), id);
    EXPECT_EQ(clock_calls.load(), 0);
    EXPECT_TRUE(records.empty());
}

TEST_F(TransferTraceTest, DisabledNestedScopeDoesNotBindItsParent) {
    Scope outer(true, true, 1, enabled, hooks);
    const auto parent = current;
    {
        Scope disabled(true, true, 1, Config{}, hooks);
        EXPECT_EQ(current, nullptr);
    }
    EXPECT_EQ(current, parent);
    EXPECT_FALSE(parent->bound());
    parent->Bind();
}

TEST_F(TransferTraceTest, ReadDirectionKeepsProcessEndpointsSeparate) {
    {
        Scope scope(true, true, 1, enabled, hooks);
        scope.AddTransfer("host:111", "host:222", 9, 2);
        scope.AddTransfer("host:111", "host:222", 7, 1);
        scope.AddTransfer("host:111", "host:333", 5, 1);
        SetPath("TRANSFER_ENGINE");
        SetBatch(12345);
        current->Bind();
        now_ns = 200;
        current->Publish(0, true);
        current->EmitPublished();
    }
    ASSERT_EQ(records.size(), 1);
    const auto& record = records[0];
    ASSERT_EQ(record.transfers.size(), 2);
    EXPECT_EQ(record.transfers[0].source_endpoint, "host:222");
    EXPECT_EQ(record.transfers[0].destination_endpoint, "host:111");
    EXPECT_EQ(record.transfers[0].bytes, 16);
    EXPECT_EQ(record.transfers[0].slice_count, 3);
    EXPECT_EQ(record.bytes, 21);
    EXPECT_EQ(record.slice_count, 4);
    EXPECT_EQ(record.te_batch_id, 12345);
    EXPECT_EQ(record.result_published_ns, 200);
    EXPECT_EQ(record.backend_terminal, true);
}

TEST_F(TransferTraceTest, WriteDirectionAndUnknownBackend) {
    {
        Scope scope(true, false, 0, enabled, hooks);
        scope.AddTransfer("local", "remote", 4, 1);
        SetPath("DEVICE_RELAY");
        current->Bind();
        current->Publish(-1, std::nullopt);
        current->EmitPublished();
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_EQ(records[0].transfers[0].source_endpoint, "local");
    EXPECT_EQ(records[0].transfers[0].destination_endpoint, "remote");
    EXPECT_FALSE(records[0].backend_terminal.has_value());
}

TEST_F(TransferTraceTest, TimeoutPublishesStoreFailureWithoutDmaCompletion) {
    {
        Scope scope(true, true, 0, Config{true, UINT64_MAX}, hooks);
        SetPath("TRANSFER_ENGINE");
        current->Bind();
        now_ns = 60000000100ULL;
        current->Publish(-700, false, true);
        current->EmitPublished();
        // A late observation cannot replace the result that Store published.
        current->Publish(0, true);
        current->EmitPublished();
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_TRUE(records[0].timed_out);
    EXPECT_EQ(records[0].backend_terminal, false);
    EXPECT_EQ(records[0].error_code, -700);
    const auto json = Format(records[0]);
    EXPECT_EQ(json.find("completion_ns"), std::string::npos);
    EXPECT_NE(json.find("\"backend_terminal\":false"), std::string::npos);
}

TEST_F(TransferTraceTest, SlowThresholdFiltersSuccessAndPreservesError) {
    for (int error : {0, -1}) {
        Scope scope(true, true, 0, Config{true, 100}, hooks);
        current->Bind();
        current->Publish(error, true);
        current->EmitPublished();
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_EQ(records[0].error_code, -1);
    {
        Scope scope(true, true, 0, Config{true, 100}, hooks);
        current->Bind();
        now_ns += 100;
        current->Publish(0, true);
        current->EmitPublished();
    }
    ASSERT_EQ(records.size(), 2);
}

TEST_F(TransferTraceTest, SubmitFailureHasNoPublishedResultOrTerminalClaim) {
    {
        Scope scope(true, true, 0, Config{true, UINT64_MAX}, hooks);
        scope.AddTransfer("local", "remote", 10, 1);
        SetPath("TRANSFER_ENGINE");
        SetBatch(900);
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_STREQ(records[0].event, "submission_failed");
    EXPECT_FALSE(records[0].result_published_ns);
    EXPECT_FALSE(records[0].error_code);
    EXPECT_FALSE(records[0].backend_terminal);
    EXPECT_EQ(records[0].te_batch_id, 900);
}

TEST_F(TransferTraceTest, RejectedRelayCanContinueThroughEngine) {
    {
        Scope scope(true, true, 0, enabled, hooks);
        SetPath("DEVICE_RELAY");
        current->Bind();
        current->Unbind();
        SetPath("TRANSFER_ENGINE");
        current->Bind();
        current->Publish(0, true);
        current->EmitPublished();
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_STREQ(records[0].path, "TRANSFER_ENGINE");
}

TEST_F(TransferTraceTest, BatchGetScopeSharesCallIdAcrossOverloads) {
    uint64_t call_id;
    {
        BatchGetScope outer(enabled);
        call_id = batch_get_call_id;
        {
            BatchGetScope inner(enabled);
            EXPECT_EQ(batch_get_call_id, call_id);
            Scope scope(true, true, 1, enabled, hooks);
            current->Bind();
            current->Publish(0, true);
            current->EmitPublished();
        }
        EXPECT_EQ(batch_get_call_id, call_id);
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_STREQ(records[0].api, "BatchGet");
    EXPECT_EQ(records[0].api_call_id, call_id);
}

TEST_F(TransferTraceTest, SplitChildrenPreserveParentAndBatchPutIds) {
    batch_put_trace::State batch;
    batch.record.api = batch_put_trace::Api::kRealBatchPutFrom;
    batch.record.batch_id = 40;
    batch.record.parent_batch_id = 12;
    batch_put_trace::current = &batch;
    uint64_t parent_id;
    {
        Scope outer(true, false, 0, enabled, hooks);
        parent_id = current->submission().task_id;
        current->Bind();
        {
            Scope child(true, false, 0, enabled, hooks);
            child.AddTransfer("local", "remote", 9, 1);
            SetPath("LOCAL_MEMCPY");
            current->Bind();
            current->Publish(0, true);
            current->EmitPublished();
        }
    }
    batch_put_trace::current = nullptr;
    ASSERT_EQ(records.size(), 1);
    EXPECT_EQ(records[0].parent_task_id, parent_id);
    EXPECT_EQ(records[0].batch_put_id, 40);
    EXPECT_EQ(records[0].parent_batch_put_id, 12);
}

TEST_F(TransferTraceTest,
       RelayWorkerUsesCapturedContextAfterSubmittingTlsEnds) {
    std::shared_ptr<State> parent;
    {
        batch_put_trace::State batch;
        batch.record.api = batch_put_trace::Api::kClientBatchPut;
        batch.record.batch_id = 74;
        batch_put_trace::current = &batch;
        Scope scope(true, false, 0, enabled, hooks);
        scope.AddTransfer("local", "remote", 64, 2);
        SetPath("DEVICE_RELAY");
        parent = current;
        parent->Bind();
        batch_put_trace::current = nullptr;
    }
    const long submit_tid = parent->submission().submit_tid;
    std::thread worker([&] {
        batch_put_trace::State unrelated;
        unrelated.record.batch_id = 999;
        batch_put_trace::current = &unrelated;
        parent->MarkFallback();
        {
            Scope fallback(parent, enabled, hooks);
            SetBatch(456);
            current->Bind();
            current->Publish(-1, false, true);
            current->EmitPublished();
        }
        parent->Publish(-1, std::nullopt);
        parent->EmitPublished();
        batch_put_trace::current = nullptr;
    });
    worker.join();
    ASSERT_EQ(records.size(), 2);
    EXPECT_EQ(records[0].batch_put_id, 74);
    EXPECT_EQ(records[0].submit_tid, submit_tid);
    EXPECT_NE(records[0].context_tid, submit_tid);
    EXPECT_EQ(records[0].parent_task_id, parent->submission().task_id);
    EXPECT_STREQ(records[0].path, "TRANSFER_ENGINE");
    EXPECT_EQ(records[0].te_batch_id, 456);
    EXPECT_TRUE(records[1].relay_fallback);
    EXPECT_STREQ(records[1].path, "DEVICE_RELAY");
    EXPECT_FALSE(records[1].backend_terminal);
}

TEST_F(TransferTraceTest, EarlyChildFailureDoesNotInheritParentPathOrBatch) {
    {
        Scope outer(true, true, 1, enabled, hooks);
        SetPath("SPLIT");
        SetBatch(88);
        current->Bind();
        {
            Scope child(true, true, 1, enabled, hooks);
            child.AddTransfer("local:1", "remote:2", 9, 1);
        }
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_STREQ(records[0].event, "submission_failed");
    EXPECT_STREQ(records[0].path, "UNKNOWN");
    EXPECT_FALSE(records[0].te_batch_id);
    EXPECT_FALSE(records[0].result_published_ns);
    EXPECT_EQ(records[0].transfers[0].source_endpoint, "remote:2");
    EXPECT_EQ(records[0].transfers[0].destination_endpoint, "local:1");
    EXPECT_NE(records[0].parent_task_id, 0ULL);
}

TEST_F(TransferTraceTest, SharedObserversEmitOnlyOnce) {
    Scope scope(true, true, 0, enabled, hooks);
    auto state = current;
    state->Bind();
    std::promise<void> published;
    auto ready = published.get_future().share();
    std::vector<std::thread> observers;
    for (int i = 0; i < 8; ++i) {
        observers.emplace_back([state, ready] {
            ready.wait();
            state->EmitPublished();
        });
    }
    state->Publish(0, true);
    published.set_value();
    for (auto& observer : observers) observer.join();
    ASSERT_EQ(records.size(), 1);
}

std::mutex outer_mutex;
void ReenterOuterMutex(const Record& record) {
    const bool acquired = outer_mutex.try_lock();
    EXPECT_TRUE(acquired);
    if (acquired) outer_mutex.unlock();
    Capture(record);
}

TEST_F(TransferTraceTest, NestedEmissionScopesFlushAfterOuterMutexRelease) {
    Scope scope(true, true, 0, enabled, Hooks{FakeClock, ReenterOuterMutex});
    current->Bind();
    current->Publish(0, true);
    {
        EmissionScope after_unlock;
        std::lock_guard<std::mutex> lock(outer_mutex);
        {
            EmissionScope nested;
            current->EmitPublished();
            current->EmitPublished();
        }
        EXPECT_TRUE(records.empty());
    }
    ASSERT_EQ(records.size(), 1);
}

TEST_F(TransferTraceTest, JsonEscapesEndpointControlCharacters) {
    Record record;
    record.transfers.push_back({"a\"\\\n\t\r\x01", "b", 1, 1});
    const auto json = Format(record);
    EXPECT_NE(json.find("a\\\"\\\\\\u000a\\u0009\\u000d\\u0001"),
              std::string::npos);
    EXPECT_NE(json.find("\"backend_terminal\":null"), std::string::npos);
    EXPECT_NE(json.find("\"result_published_ns\":null"), std::string::npos);
}

TEST_F(TransferTraceTest, OverflowMarksMetadataInvalid) {
    Scope scope(true, false, 0, enabled, hooks);
    scope.AddTransfer("local", "remote", UINT64_MAX, 1);
    scope.AddTransfer("local", "remote", 1, 1);
    EXPECT_FALSE(current->submission().metadata_valid);
    current->Bind();
}

TEST_F(TransferTraceTest, InvalidClockCannotProduceValidDuration) {
    for (const uint64_t end : {0ULL, 99ULL}) {
        now_ns = 100;
        Scope scope(true, true, 0, Config{true, UINT64_MAX}, hooks);
        current->Bind();
        now_ns = end;
        current->Publish(0, true);
        current->EmitPublished();
    }
    ASSERT_EQ(records.size(), 2);
    EXPECT_FALSE(records[0].clock_valid);
    EXPECT_FALSE(records[1].clock_valid);
    now_ns = 0;
    {
        Scope scope(true, true, 0, enabled, hooks);
    }
    ASSERT_EQ(records.size(), 3);
    EXPECT_FALSE(records[2].clock_valid);
}

TEST_F(TransferTraceTest, SinkExceptionsDoNotEscapePublicationOrScope) {
    {
        Scope scope(true, true, 0, enabled, Hooks{FakeClock, ThrowingSink});
        current->Bind();
        current->Publish(0, true);
        EXPECT_NO_THROW(current->EmitPublished());
    }
    EXPECT_NO_THROW({
        Scope scope(true, true, 0, enabled, Hooks{FakeClock, ThrowingSink});
    });
}

TEST_F(TransferTraceTest, MissingMemcpyPhasesStayNull) {
    Scope scope(true, true, 0, enabled, hooks);
    SetPath("TRANSFER_ENGINE");
    current->Bind();
    current->Publish(0, true);
    current->EmitPublished();
    ASSERT_EQ(records.size(), 1);
    EXPECT_FALSE(records[0].local_memcpy);
    EXPECT_NE(Format(records[0]).find("\"local_memcpy\":null"),
              std::string::npos);
}

TEST_F(TransferTraceTest, MemcpyPhaseSnapshotAndJsonOrderAreStable) {
    Scope scope(true, false, 0, enabled, hooks);
    current->Bind();
    MemcpyPhases phases{110, 120, 130, 140, 150, std::nullopt, std::nullopt};
    now_ns = 160;
    current->Publish(0, true, false, &phases);
    phases.dequeued_ns = 999;
    current->EmitPublished();
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    EXPECT_EQ(records[0].local_memcpy->dequeued_ns, 110);
    EXPECT_TRUE(records[0].clock_valid);
    EXPECT_NE(Format(records[0])
                  .find("\"local_memcpy\":{\"dequeued_ns\":110,"
                        "\"copy_started_ns\":120,\"copy_returned_ns\":130,"
                        "\"sync_started_ns\":140,\"sync_returned_ns\":150,"
                        "\"cleanup_sync_started_ns\":null,"
                        "\"cleanup_sync_returned_ns\":null}"),
              std::string::npos);
}

TEST_F(TransferTraceTest, IncompleteMemcpyPhasesDoNotInventReturnTimes) {
    Scope scope(true, false, 0, enabled, hooks);
    current->Bind();
    MemcpyPhases phases;
    phases.dequeued_ns = 110;
    phases.copy_started_ns = 120;
    phases.cleanup_sync_started_ns = 130;
    phases.cleanup_sync_returned_ns = 140;
    now_ns = 150;
    current->Publish(-1, std::nullopt, false, &phases);
    current->EmitPublished();
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    EXPECT_FALSE(records[0].local_memcpy->copy_returned_ns);
    EXPECT_FALSE(records[0].local_memcpy->sync_started_ns);
    EXPECT_FALSE(records[0].local_memcpy->sync_returned_ns);
    EXPECT_TRUE(records[0].clock_valid);
}

TEST_F(TransferTraceTest, InvalidMemcpyPhaseClocksBypassSlowThreshold) {
    for (const uint64_t invalid : {0ULL, 99ULL, 109ULL, 201ULL}) {
        Scope scope(true, false, 0, Config{true, UINT64_MAX}, hooks);
        current->Bind();
        MemcpyPhases phases;
        phases.dequeued_ns = 110;
        phases.copy_started_ns = invalid;
        now_ns = 200;
        current->Publish(0, true, false, &phases);
        current->EmitPublished();
        now_ns = 100;
    }
    ASSERT_EQ(records.size(), 4);
    for (const auto& record : records) EXPECT_FALSE(record.clock_valid);
}

TEST_F(TransferTraceTest,
       ConcurrentPublishersAndObserversKeepOnePhaseSnapshot) {
    Scope scope(true, false, 0, enabled, hooks);
    const auto state = current;
    state->Bind();
    now_ns = 200;
    std::promise<void> start;
    const auto ready = start.get_future().share();
    std::atomic<int> completed{0};
    std::vector<std::thread> threads;
    for (int id = 0; id < 2; ++id) {
        threads.emplace_back([state, ready, id, &completed] {
            ready.wait();
            MemcpyPhases phases;
            phases.dequeued_ns = 110 + id;
            phases.copy_started_ns = 120 + id;
            phases.copy_returned_ns = 130 + id;
            state->Publish(-1 - id, std::nullopt, false, &phases);
            ++completed;
        });
    }
    for (int id = 0; id < 8; ++id) {
        threads.emplace_back([state, ready, &completed] {
            ready.wait();
            while (completed.load() != 2) {
                state->EmitPublished();
                std::this_thread::yield();
            }
            state->EmitPublished();
        });
    }
    start.set_value();
    for (auto& thread : threads) thread.join();
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const int id = -1 - *records[0].error_code;
    ASSERT_GE(id, 0);
    ASSERT_LE(id, 1);
    EXPECT_EQ(records[0].local_memcpy->dequeued_ns, 110 + id);
    EXPECT_EQ(records[0].local_memcpy->copy_started_ns, 120 + id);
    EXPECT_EQ(records[0].local_memcpy->copy_returned_ns, 130 + id);
    EXPECT_TRUE(records[0].clock_valid);
}

}  // namespace
}  // namespace mooncake::transfer_trace
