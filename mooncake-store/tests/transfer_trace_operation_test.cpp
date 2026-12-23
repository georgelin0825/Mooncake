#include "transfer_task.h"
#include "device/accelerator_registry.h"
#include "../src/transfer_trace.h"

#include <gtest/gtest.h>

#include <array>
#include <future>
#include <stdexcept>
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

std::atomic<uint64_t> worker_clock{100};
std::atomic<uint64_t> worker_clock_calls{0};
uint64_t WorkerClock() noexcept {
    ++worker_clock_calls;
    return worker_clock.fetch_add(10);
}

class PhaseCopyDevice final : public device::AcceleratorDevice {
   public:
    enum class Failure {
        kNone,
        kQueryThrow,
        kCopyFalse,
        kCopyThrow,
        kSyncFalse,
        kSyncThrow
    };
    device::AcceleratorVendor Vendor() const override {
        return device::AcceleratorVendor::kIntel;
    }
    bool Available(bool) const override { return true; }
    device::PointerInfo QueryPointer(const void* pointer) const override {
        const auto address = reinterpret_cast<uintptr_t>(pointer);
        const auto begin = reinterpret_cast<uintptr_t>(arena.data());
        if (address >= begin && address < begin + arena.size()) {
            if (failure == Failure::kQueryThrow)
                throw std::runtime_error("pointer query test exception");
            return {device::MemoryKind::kDevice, 0};
        }
        return {device::MemoryKind::kHost, -1};
    }
    int32_t CurrentDeviceId() const override { return 0; }
    void SetContext(int32_t) const override {}
    bool Copy(void* dst, const void* src, size_t size,
              device::CopyDirection) const override {
        std::memcpy(dst, src, size);
        return true;
    }
    bool CopyAsync(void* dst, const void* src, size_t size,
                   device::CopyDirection) const override {
        ++copy_calls;
        if (copy_calls == 2) {
            if (failure == Failure::kCopyThrow)
                throw std::runtime_error("copy test exception");
            if (failure == Failure::kCopyFalse) return false;
        }
        pending.emplace_back(dst, src, size);
        return true;
    }
    bool SynchronizeCopies() const override {
        ++sync_calls;
        if (entered) {
            entered->set_value();
            entered = nullptr;
            gate.wait();
        }
        if (failure == Failure::kSyncThrow && sync_calls == 1)
            throw std::runtime_error("sync test exception");
        for (const auto& op : pending) std::memcpy(op.dest, op.src, op.size);
        pending.clear();
        return failure != Failure::kSyncFalse;
    }
    PinnedHostBuffer AllocatePinnedHost(size_t) const override { return {}; }

    std::array<char, 12> arena{};
    Failure failure = Failure::kNone;
    mutable int copy_calls = 0;
    mutable int sync_calls = 0;
    mutable std::vector<MemcpyOperation> pending;
    mutable std::promise<void>* entered = nullptr;
    std::shared_future<void> gate;
};

PhaseCopyDevice phase_device;
const device::AcceleratorDeviceRegistrar phase_registrar(phase_device);

class MemcpyPhaseTraceTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (const auto* workers = std::getenv("MC_STORE_MEMCPY_WORKERS"))
            old_workers = workers;
        setenv("MC_STORE_MEMCPY_WORKERS", "1", 1);
        records.clear();
        worker_clock = 100;
        worker_clock_calls = 0;
        phase_device.failure = PhaseCopyDevice::Failure::kNone;
        phase_device.copy_calls = phase_device.sync_calls = 0;
        phase_device.pending.clear();
        phase_device.entered = nullptr;
        phase_device.gate = {};
        phase_device.arena.fill('x');
    }
    void TearDown() override {
        if (old_workers)
            setenv("MC_STORE_MEMCPY_WORKERS", old_workers->c_str(), 1);
        else
            unsetenv("MC_STORE_MEMCPY_WORKERS");
    }
    std::shared_ptr<MemcpyOperationState> State(bool enabled = true) {
        transfer_trace::Scope scope(
            true, false, 0, transfer_trace::Config{enabled, 0},
            transfer_trace::Hooks{WorkerClock, Capture});
        transfer_trace::SetPath("LOCAL_MEMCPY");
        return std::make_shared<MemcpyOperationState>();
    }
    void Run(PhaseCopyDevice::Failure failure, ErrorCode expected) {
        phase_device.failure = failure;
        {
            MemcpyWorkerPool pool;
            auto state = State();
            pool.submitTask(MemcpyTask(
                {{destination.data(), phase_device.arena.data(), 4},
                 {destination.data() + 4, phase_device.arena.data() + 4, 4},
                 {destination.data() + 8, phase_device.arena.data() + 8, 4}},
                state));
            state->wait_for_completion();
            EXPECT_EQ(state->get_result(), expected);
        }
        ASSERT_EQ(records.size(), 1);
        ASSERT_TRUE(records[0].local_memcpy);
        EXPECT_TRUE(records[0].clock_valid);
        EXPECT_EQ(records[0].error_code, static_cast<int>(expected));
        EXPECT_TRUE(phase_device.pending.empty());
    }
    std::optional<std::string> old_workers;
    std::array<char, 12> destination{};
};

TEST_F(MemcpyPhaseTraceTest, DeviceSuccessRecordsOrderedCpuPhases) {
    Run(PhaseCopyDevice::Failure::kNone, ErrorCode::OK);
    ASSERT_EQ(records.size(), 1);
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const auto& phase = *records[0].local_memcpy;
    EXPECT_EQ(phase.dequeued_ns, 110);
    EXPECT_EQ(phase.copy_started_ns, 120);
    EXPECT_EQ(phase.copy_returned_ns, 130);
    EXPECT_EQ(phase.sync_started_ns, 140);
    EXPECT_EQ(phase.sync_returned_ns, 150);
    EXPECT_EQ(records[0].result_published_ns, 160);
    EXPECT_FALSE(phase.cleanup_sync_started_ns);
    EXPECT_FALSE(phase.cleanup_sync_returned_ns);
    EXPECT_EQ(destination, phase_device.arena);
    EXPECT_EQ(phase_device.copy_calls, 3);
    EXPECT_EQ(phase_device.sync_calls, 1);
}

TEST_F(MemcpyPhaseTraceTest, PartialCopyFailureStillRecordsItsDrain) {
    Run(PhaseCopyDevice::Failure::kCopyFalse, ErrorCode::TRANSFER_FAIL);
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const auto& phase = *records[0].local_memcpy;
    EXPECT_TRUE(phase.copy_returned_ns);
    EXPECT_TRUE(phase.sync_started_ns);
    EXPECT_TRUE(phase.sync_returned_ns);
    EXPECT_FALSE(phase.cleanup_sync_started_ns);
    EXPECT_EQ(phase_device.copy_calls, 2);
    EXPECT_EQ(phase_device.sync_calls, 1);
    EXPECT_EQ(destination[0], 'x');
    EXPECT_EQ(destination[4], 0);
}

TEST_F(MemcpyPhaseTraceTest, EarlyQueryExceptionLeavesUnenteredPhasesNull) {
    Run(PhaseCopyDevice::Failure::kQueryThrow, ErrorCode::TRANSFER_FAIL);
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const auto& phase = *records[0].local_memcpy;
    EXPECT_TRUE(phase.dequeued_ns);
    EXPECT_TRUE(phase.copy_started_ns);
    EXPECT_FALSE(phase.copy_returned_ns);
    EXPECT_FALSE(phase.sync_started_ns);
    EXPECT_FALSE(phase.sync_returned_ns);
    EXPECT_FALSE(phase.cleanup_sync_started_ns);
    EXPECT_FALSE(phase.cleanup_sync_returned_ns);
    EXPECT_EQ(phase_device.copy_calls, 0);
    EXPECT_EQ(phase_device.sync_calls, 0);
}

TEST_F(MemcpyPhaseTraceTest, CopyExceptionRecordsOnlyCleanupDrain) {
    Run(PhaseCopyDevice::Failure::kCopyThrow, ErrorCode::TRANSFER_FAIL);
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const auto& phase = *records[0].local_memcpy;
    EXPECT_FALSE(phase.copy_returned_ns);
    EXPECT_FALSE(phase.sync_started_ns);
    EXPECT_FALSE(phase.sync_returned_ns);
    EXPECT_TRUE(phase.cleanup_sync_started_ns);
    EXPECT_TRUE(phase.cleanup_sync_returned_ns);
    EXPECT_EQ(phase_device.copy_calls, 2);
    EXPECT_EQ(phase_device.sync_calls, 1);
    EXPECT_EQ(destination[0], 'x');
}

TEST_F(MemcpyPhaseTraceTest, FailedSynchronizationStillHasReturnTimestamp) {
    Run(PhaseCopyDevice::Failure::kSyncFalse, ErrorCode::TRANSFER_FAIL);
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const auto& phase = *records[0].local_memcpy;
    EXPECT_TRUE(phase.sync_started_ns);
    EXPECT_TRUE(phase.sync_returned_ns);
    EXPECT_FALSE(phase.cleanup_sync_started_ns);
    EXPECT_FALSE(records[0].backend_terminal);
    EXPECT_EQ(phase_device.sync_calls, 1);
}

TEST_F(MemcpyPhaseTraceTest, ThrowingSynchronizationKeepsCleanupSeparate) {
    Run(PhaseCopyDevice::Failure::kSyncThrow, ErrorCode::TRANSFER_FAIL);
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const auto& phase = *records[0].local_memcpy;
    EXPECT_TRUE(phase.sync_started_ns);
    EXPECT_FALSE(phase.sync_returned_ns);
    EXPECT_TRUE(phase.cleanup_sync_started_ns);
    EXPECT_TRUE(phase.cleanup_sync_returned_ns);
    EXPECT_EQ(phase_device.sync_calls, 2);
    EXPECT_EQ(destination, phase_device.arena);
}

TEST_F(MemcpyPhaseTraceTest, HostCopyDoesNotInventDeviceSynchronization) {
    const std::array<char, 4> source{'c', 'o', 'p', 'y'};
    {
        MemcpyWorkerPool pool;
        auto state = State();
        pool.submitTask(
            MemcpyTask({{destination.data(), source.data(), 4}}, state));
        state->wait_for_completion();
        EXPECT_EQ(state->get_result(), ErrorCode::OK);
    }
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    ASSERT_EQ(records.size(), 1);
    ASSERT_TRUE(records[0].local_memcpy);
    const auto& phase = *records[0].local_memcpy;
    EXPECT_TRUE(phase.dequeued_ns);
    EXPECT_TRUE(phase.copy_returned_ns);
    EXPECT_FALSE(phase.sync_started_ns);
    EXPECT_FALSE(phase.sync_returned_ns);
    EXPECT_FALSE(phase.cleanup_sync_started_ns);
    EXPECT_EQ(std::memcmp(destination.data(), source.data(), 4), 0);
}

TEST_F(MemcpyPhaseTraceTest, RejectedQueueHasNoWorkerPhase) {
    {
        MemcpyWorkerPool pool;
        TransferTraceTestPeer::StopQueue(pool);
        auto state = State();
        pool.submitTask(MemcpyTask({}, state));
        EXPECT_EQ(state->get_result(), ErrorCode::TRANSFER_FAIL);
    }
    ASSERT_EQ(records.size(), 1);
    EXPECT_FALSE(records[0].local_memcpy);
    EXPECT_EQ(worker_clock_calls.load(), 2);
}

TEST_F(MemcpyPhaseTraceTest, DisabledWorkerDoesNotReadClockOrEmit) {
    {
        MemcpyWorkerPool pool;
        auto state = State(false);
        pool.submitTask(MemcpyTask(
            {{destination.data(), phase_device.arena.data(), 4}}, state));
        state->wait_for_completion();
        EXPECT_EQ(state->get_result(), ErrorCode::OK);
    }
    EXPECT_EQ(worker_clock_calls.load(), 0);
    EXPECT_TRUE(records.empty());
    EXPECT_EQ(destination[0], 'x');
}

TEST_F(MemcpyPhaseTraceTest, QueueWaitEndsAfterPreviousTasksSynchronization) {
    std::promise<void> entered, release;
    auto started = entered.get_future();
    phase_device.entered = &entered;
    phase_device.gate = release.get_future().share();
    {
        MemcpyWorkerPool pool;
        auto first = State();
        pool.submitTask(MemcpyTask(
            {{destination.data(), phase_device.arena.data(), 4}}, first));
        started.get();
        auto second = State();
        pool.submitTask(MemcpyTask(
            {{destination.data() + 4, phase_device.arena.data() + 4, 4}},
            second));
        EXPECT_FALSE(first->is_completed());
        EXPECT_FALSE(second->is_completed());
        release.set_value();
        second->wait_for_completion();
    }
    ASSERT_EQ(records.size(), 2);
    ASSERT_TRUE(records[0].local_memcpy);
    ASSERT_TRUE(records[1].local_memcpy);
    EXPECT_LT(records[1].submit_ns, *records[0].local_memcpy->sync_returned_ns);
    EXPECT_LT(*records[0].result_published_ns,
              *records[1].local_memcpy->dequeued_ns);
    EXPECT_LT(records[1].submit_ns, *records[1].local_memcpy->dequeued_ns);
}

}  // namespace
}  // namespace mooncake
