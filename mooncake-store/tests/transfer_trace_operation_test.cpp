#include "transfer_task.h"
#include "../src/transfer_trace.h"

#include <gtest/gtest.h>

#include <future>
#include <mutex>
#include <thread>

namespace mooncake {

class TransferTraceTestPeer {
   public:
    static void StopQueue(MemcpyWorkerPool& pool) {
        {
            std::lock_guard<std::mutex> lock(pool.queue_mutex_);
            pool.shutdown_.store(true);
        }
        pool.queue_cv_.notify_all();
    }
};

namespace {

std::mutex records_mutex;
std::vector<transfer_trace::Record> records;

void Capture(const transfer_trace::Record& record) {
    std::lock_guard<std::mutex> lock(records_mutex);
    records.push_back(record);
}

TEST(TransferTraceOperationTest,
     MemcpyPublicationSurvivesScopeAndSharedFuture) {
    records.clear();
    std::shared_ptr<MemcpyOperationState> state;
    {
        transfer_trace::Scope scope(
            true, false, 0, transfer_trace::Config{true, 0},
            transfer_trace::Hooks{batch_put_trace::MonotonicNs, Capture});
        scope.AddTransfer("local:1", "local:1", 16, 1);
        transfer_trace::SetPath("LOCAL_MEMCPY");
        state = std::make_shared<MemcpyOperationState>();
    }
    TransferFuture first(state);
    auto second = first.share();
    std::promise<void> start;
    auto ready = start.get_future().share();
    auto worker = std::async(std::launch::async, [state, ready] {
        ready.wait();
        state->set_completed(ErrorCode::OK);
    });
    EXPECT_FALSE(first.isReady());
    start.set_value();
    EXPECT_EQ(first.get(), ErrorCode::OK);
    EXPECT_EQ(second.get(), ErrorCode::OK);
    worker.get();
    ASSERT_EQ(records.size(), 1);
    EXPECT_EQ(records[0].error_code, static_cast<int>(ErrorCode::OK));
    EXPECT_EQ(records[0].backend_terminal, true);
    EXPECT_TRUE(records[0].result_published_ns.has_value());
}

TEST(TransferTraceOperationTest, UnobservedMemcpyFailureStillEmits) {
    records.clear();
    std::shared_ptr<MemcpyOperationState> state;
    {
        transfer_trace::Scope scope(
            true, false, 0, transfer_trace::Config{true, UINT64_MAX},
            transfer_trace::Hooks{batch_put_trace::MonotonicNs, Capture});
        transfer_trace::SetPath("LOCAL_MEMCPY");
        state = std::make_shared<MemcpyOperationState>();
    }
    std::thread worker(
        [state] { state->set_completed(ErrorCode::TRANSFER_FAIL); });
    worker.join();
    ASSERT_EQ(records.size(), 1);
    EXPECT_EQ(records[0].error_code,
              static_cast<int>(ErrorCode::TRANSFER_FAIL));
    EXPECT_FALSE(records[0].backend_terminal.has_value());
}

std::weak_ptr<MemcpyOperationState> published_state;
void ReenterState(const transfer_trace::Record& record) {
    auto state = published_state.lock();
    ASSERT_NE(state, nullptr);
    // The sink runs on the publishing worker. Reentering these methods would
    // deadlock if set_completed still held mutex_.
    EXPECT_TRUE(state->is_completed());
    EXPECT_EQ(state->get_result(), ErrorCode::OK);
    Capture(record);
}

TEST(TransferTraceOperationTest, PublicationSinkCanReenterOperationState) {
    records.clear();
    transfer_trace::Scope scope(
        true, false, 0, transfer_trace::Config{true, 0},
        transfer_trace::Hooks{batch_put_trace::MonotonicNs, ReenterState});
    auto state = std::make_shared<MemcpyOperationState>();
    published_state = state;
    state->set_completed(ErrorCode::OK);
    ASSERT_EQ(records.size(), 1);
    published_state.reset();
}

MemcpyWorkerPool* rejected_pool = nullptr;
std::shared_ptr<MemcpyOperationState> untraced_rejection;
void ReenterQueue(const transfer_trace::Record& record) {
    // This reacquires the same queue mutex on the calling thread. The test's
    // CTest timeout bounds a regression that emits under that mutex.
    rejected_pool->submitTask(MemcpyTask({}, untraced_rejection));
    EXPECT_EQ(untraced_rejection->get_result(), ErrorCode::TRANSFER_FAIL);
    Capture(record);
}

TEST(TransferTraceOperationTest, ShutdownRejectionSinkCanReenterQueue) {
    records.clear();
    MemcpyWorkerPool pool;
    TransferTraceTestPeer::StopQueue(pool);
    untraced_rejection = std::make_shared<MemcpyOperationState>();
    rejected_pool = &pool;
    {
        transfer_trace::Scope scope(
            true, false, 0, transfer_trace::Config{true, 0},
            transfer_trace::Hooks{batch_put_trace::MonotonicNs, ReenterQueue});
        auto state = std::make_shared<MemcpyOperationState>();
        pool.submitTask(MemcpyTask({}, state));
        EXPECT_EQ(state->get_result(), ErrorCode::TRANSFER_FAIL);
    }
    ASSERT_EQ(records.size(), 1);
    rejected_pool = nullptr;
    untraced_rejection.reset();
}

TEST(TransferTraceOperationTest, DisabledPublicationHasNoSink) {
    records.clear();
    transfer_trace::Scope scope(
        true, false, 0, transfer_trace::Config{},
        transfer_trace::Hooks{batch_put_trace::MonotonicNs, Capture});
    auto state = std::make_shared<MemcpyOperationState>();
    TransferFuture future(state);
    state->set_completed(ErrorCode::OK);
    EXPECT_EQ(future.get(), ErrorCode::OK);
    EXPECT_TRUE(records.empty());
}

}  // namespace
}  // namespace mooncake
