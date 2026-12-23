#include "../src/relay_phase_trace.h"
#include "rpc_worker_pool_test.cpp"

#include <mutex>
#include <stdexcept>

namespace mooncake {
namespace {

std::atomic<uint64_t> clock_calls{0};
uint64_t FakeClock() noexcept { return 100 + 100 * clock_calls.fetch_add(1); }

TEST(RelayPhaseTraceTest, DisabledHelpersReadNoClockAndHaveNoRecord) {
    clock_calls = 0;
    EXPECT_EQ(relay_phase_trace::Now(false, FakeClock), 0);
    {
        relay_phase_trace::Timer timer(nullptr, FakeClock);
        relay_phase_trace::Round round;
        relay_phase_trace::RpcTimer rpc(round, 17, false, FakeClock);
    }
    EXPECT_EQ(relay_phase_trace::NewRequester(
                  "requester", false, transfer_trace::Config{}, FakeClock),
              nullptr);
    EXPECT_EQ(clock_calls, 0);
    EXPECT_FALSE(relay_phase_trace::ShouldEmit(false, 0, 1000, true, 0));
}

TEST(RelayPhaseTraceTest, TimersAndMergedRoundSumsHaveExplicitRpcIdentity) {
    clock_calls = 0;
    relay_phase_trace::Round first;
    first.enabled = true;
    {
        relay_phase_trace::Timer copy(&first.copy_out_ns, FakeClock);
    }
    {
        relay_phase_trace::RpcTimer rpc(first, 71, false, FakeClock);
    }
    relay_phase_trace::Round second;
    second.enabled = true;
    {
        relay_phase_trace::RpcTimer rpc(second, 92, true, FakeClock);
        (void)FakeClock();
    }
    relay_phase_trace::Requester result;
    result.Add(first);
    result.Add(second);
    EXPECT_EQ(result.totals.copy_out_ns, 100);
    EXPECT_EQ(result.totals.rpc_ns, 300);
    EXPECT_EQ(result.totals.rpc_calls, 2);
    EXPECT_EQ(result.totals.direct_calls, 1);
    EXPECT_EQ(result.totals.max_rpc_ns, 200);
    EXPECT_EQ(result.totals.max_rpc_sequence, 92);
}

TEST(RelayPhaseTraceTest, ErrorAndThresholdSelection) {
    EXPECT_FALSE(relay_phase_trace::ShouldEmit(true, 100, 199, false, 100));
    EXPECT_TRUE(relay_phase_trace::ShouldEmit(true, 100, 200, false, 100));
    EXPECT_TRUE(relay_phase_trace::ShouldEmit(true, 100, 101, true, 100));
    EXPECT_TRUE(relay_phase_trace::ShouldEmit(true, 100, 99, false, 100));
    EXPECT_EQ(relay_phase_trace::Elapsed(0, 123), 0);
    EXPECT_EQ(relay_phase_trace::Elapsed(123, 122), 0);
}

TEST(RelayPhaseTraceTest, CapturesTaskContextByOwnedValue) {
    auto request = relay_phase_trace::NewRequester(
        "outside", false, transfer_trace::Config{true, 0}, FakeClock);
    EXPECT_EQ(request->task_id, 0);
    uint64_t expected = 0;
    {
        transfer_trace::Scope scope(true, true, 0,
                                    transfer_trace::Config{true, UINT64_MAX});
        expected = transfer_trace::current->submission().task_id;
        request = relay_phase_trace::NewRequester(
            "owner\"escaped", false, transfer_trace::Config{true, 0},
            FakeClock);
    }
    ASSERT_NE(expected, 0);
    EXPECT_EQ(request->task_id, expected);
    EXPECT_EQ(request->requester, "owner\"escaped");
    EXPECT_NE(relay_phase_trace::Format(*request).find("owner\\\"escaped"),
              std::string::npos);
}

TEST(RelayPhaseTraceTest, CapturesNestedBatchGetChildAndParentIdentifiers) {
    transfer_trace::Config config{true, UINT64_MAX};
    transfer_trace::BatchGetScope batch(config);
    transfer_trace::Scope parent(true, true, 0, config);
    const auto parent_id = transfer_trace::current->submission().task_id;
    const auto api_id = transfer_trace::current->submission().api_call_id;
    transfer_trace::SetPath("SPLIT");
    transfer_trace::Scope child(true, true, 0, config);
    transfer_trace::SetPath("DEVICE_RELAY");
    auto trace =
        relay_phase_trace::NewRequester("requester", false, config, FakeClock);
    ASSERT_NE(trace, nullptr);
    EXPECT_NE(trace->task_id, parent_id);
    EXPECT_EQ(trace->parent_task_id, parent_id);
    EXPECT_NE(api_id, 0);
    EXPECT_EQ(trace->api_call_id, api_id);
    EXPECT_EQ(trace->batch_get_call_id, api_id);
}

class TimingService {
   public:
    uint64_t Check(uint64_t identity, int mode) {
        const auto* context = current_rpc_worker_timing;
        if (mode == 0) return context ? 999 : identity;
        if (!context) throw std::runtime_error("missing timing context");
        const auto before = *context;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (current_rpc_worker_timing != context ||
            context->queued_ns != before.queued_ns ||
            context->started_ns != before.started_ns)
            throw std::runtime_error("timing context changed");
        {
            std::lock_guard<std::mutex> lock(mutex);
            identities.emplace_back(identity, before);
        }
        if (mode == 1) throw std::runtime_error("intentional handler error");
        return identity;
    }
    std::mutex mutex;
    std::vector<std::pair<uint64_t, RpcWorkerTiming>> identities;
};
using TimingHandler =
    rpc_worker_pool_detail::PooledHandler<&TimingService::Check, TimingService>;

TEST(RpcWorkerTimingTest, DisabledHandlerCallsNoClock) {
    clock_calls = 0;
    TimingService service;
    asio::thread_pool pool(1);
    TimingHandler handler(service, pool.get_executor(),
                          RpcWorkerTimingConfig{false, FakeClock});
    EXPECT_EQ(async_simple::coro::syncAwait(handler.Handle(81, 0)), 81);
    pool.join();
    EXPECT_EQ(clock_calls, 0);
    EXPECT_TRUE(service.identities.empty());
}

TEST(RpcWorkerTimingTest, ConcurrentHandlersRetainTheirOwnContext) {
    clock_calls = 0;
    TimingService service;
    asio::thread_pool pool(4);
    TimingHandler handler(service, pool.get_executor(),
                          RpcWorkerTimingConfig{true, FakeClock});
    std::vector<std::future<uint64_t>> futures;
    for (uint64_t i = 0; i < 12; ++i)
        futures.push_back(std::async(std::launch::async, [&handler, i] {
            return async_simple::coro::syncAwait(handler.Handle(i, 2));
        }));
    for (uint64_t i = 0; i < futures.size(); ++i)
        EXPECT_EQ(futures[i].get(), i);
    pool.join();
    EXPECT_EQ(clock_calls, 24);
    ASSERT_EQ(service.identities.size(), 12);
    for (const auto& [id, timing] : service.identities) {
        EXPECT_LT(id, 12);
        EXPECT_LT(timing.queued_ns, timing.started_ns);
    }
    EXPECT_EQ(current_rpc_worker_timing, nullptr);
}

TEST(RpcWorkerTimingTest, ExceptionRestoresWorkerContextBeforeNextHandler) {
    TimingService service;
    asio::thread_pool pool(1);
    TimingHandler timed(service, pool.get_executor(),
                        RpcWorkerTimingConfig{true, FakeClock});
    TimingHandler plain(service, pool.get_executor(),
                        RpcWorkerTimingConfig{false, FakeClock});
    EXPECT_ANY_THROW(async_simple::coro::syncAwait(timed.Handle(17, 1)));
    EXPECT_EQ(async_simple::coro::syncAwait(plain.Handle(18, 0)), 18);
    pool.join();
    EXPECT_EQ(current_rpc_worker_timing, nullptr);
}

uint64_t QueueClock() noexcept {
    ++clock_calls;
    return RpcWorkerTimingNow();
}

TEST(RpcWorkerTimingTest, MeasuresWaitingForBusyWorker) {
    class QueueService {
       public:
        std::promise<void> arrived;
        std::shared_future<void> released;
        uint64_t second_wait = 0;
        uint64_t Call(uint64_t id) {
            if (id == 1) {
                arrived.set_value();
                released.wait();
            } else if (current_rpc_worker_timing) {
                second_wait = current_rpc_worker_timing->started_ns -
                              current_rpc_worker_timing->queued_ns;
            }
            return id;
        }
    } service;
    std::promise<void> release;
    service.released = release.get_future().share();
    asio::thread_pool pool(1);
    clock_calls = 0;
    rpc_worker_pool_detail::PooledHandler<&QueueService::Call, QueueService>
        handler(service, pool.get_executor(),
                RpcWorkerTimingConfig{true, QueueClock});
    auto first = std::async(std::launch::async, [&] {
        return async_simple::coro::syncAwait(handler.Handle(1));
    });
    service.arrived.get_future().wait();
    auto second = std::async(std::launch::async, [&] {
        return async_simple::coro::syncAwait(handler.Handle(2));
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (clock_calls < 3 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_GE(clock_calls, 3);
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    release.set_value();
    EXPECT_EQ(first.get(), 1);
    EXPECT_EQ(second.get(), 2);
    pool.join();
    EXPECT_GE(service.second_wait, 20'000'000);
}

TEST(RpcWorkerTimingTest, NestedScopeRestoresParentOnException) {
    RpcWorkerTiming outer{12, 23}, inner{34, 45};
    {
        ScopedRpcWorkerTiming scope(outer);
        try {
            ScopedRpcWorkerTiming nested(inner);
            EXPECT_EQ(current_rpc_worker_timing, &inner);
            throw std::runtime_error("test");
        } catch (const std::runtime_error&) {
        }
        EXPECT_EQ(current_rpc_worker_timing, &outer);
    }
    EXPECT_EQ(current_rpc_worker_timing, nullptr);
}

}  // namespace
}  // namespace mooncake
