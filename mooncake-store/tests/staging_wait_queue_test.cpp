#include "staging_wait_queue.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mooncake {
namespace {

using namespace std::chrono_literals;
using Clock = StagingWaitQueue::Clock;

// Staging space as a counter: all or nothing, like AllocateBatch.
struct Space {
    std::atomic<int> free;
    bool Take(int n) {
        int seen = free.load();
        while (seen >= n) {
            if (free.compare_exchange_weak(seen, seen - n)) return true;
        }
        return false;
    }
    void Give(int n, StagingWaitQueue& queue) {
        free.fetch_add(n);
        queue.NotifyReleased();
    }
};

void WaitForWaiters(const StagingWaitQueue& queue, size_t count) {
    const auto deadline = Clock::now() + 10s;
    while (queue.waiters() != count && Clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    ASSERT_EQ(queue.waiters(), count);
}

TEST(StagingWaitQueueTest, FreeSpaceIsTakenWithoutWaiting) {
    StagingWaitQueue queue(1);
    int attempts = 0;
    EXPECT_TRUE(queue.Acquire([&] { return ++attempts == 1; }, Clock::now()));
    EXPECT_EQ(attempts, 1);
    EXPECT_EQ(queue.waiters(), 0u);
}

TEST(StagingWaitQueueTest, GivesUpAtTheDeadline) {
    StagingWaitQueue queue(1);
    const auto start = Clock::now();
    EXPECT_FALSE(queue.Acquire([] { return false; }, start + 120ms));
    EXPECT_GE(Clock::now() - start, 120ms);
    EXPECT_EQ(queue.waiters(), 0u);
}

TEST(StagingWaitQueueTest, ReleaseWakesTheWaiter) {
    StagingWaitQueue queue(1);
    Space space{0};
    std::thread waiter([&] {
        EXPECT_TRUE(
            queue.Acquire([&] { return space.Take(3); }, Clock::now() + 30s));
    });
    WaitForWaiters(queue, 1);
    space.Give(2, queue);  // not enough
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(queue.waiters(), 1u);
    space.Give(1, queue);
    waiter.join();
    EXPECT_EQ(space.free, 0);
}

// A release wakes the waiter itself; it does not sit out the retry period.
TEST(StagingWaitQueueTest, HandOverIsPrompt) {
    constexpr int kHandOvers = 100;
    StagingWaitQueue queue(1);
    Space space{0};
    const auto start = Clock::now();
    std::thread reader([&] {
        for (int i = 0; i < kHandOvers; ++i) {
            EXPECT_TRUE(queue.Acquire([&] { return space.Take(1); },
                                      Clock::now() + 30s));
        }
    });
    for (int i = 0; i < kHandOvers; ++i) {
        WaitForWaiters(queue, 1);
        std::this_thread::sleep_for(1ms);  // past its first attempts
        space.Give(1, queue);
        while (space.free != 0) std::this_thread::yield();
    }
    reader.join();
    // 50 ms each without the wake-up.
    EXPECT_LT(Clock::now() - start, kHandOvers * 25ms);
}

// Space can also come back without a release call: an expired lease is
// collected by the next attempt.
TEST(StagingWaitQueueTest, RetriesWithoutARelease) {
    StagingWaitQueue queue(1);
    const auto start = Clock::now();
    EXPECT_TRUE(queue.Acquire([&] { return Clock::now() >= start + 100ms; },
                              start + 30s));
    EXPECT_LT(Clock::now() - start, 10s);
}

// A small read that arrives after a large one does not take the space the
// large one is waiting for, even if it would fit.
TEST(StagingWaitQueueTest, FirstComeFirstServed) {
    StagingWaitQueue queue(4);
    Space space{1};
    std::atomic<int> order{0};
    int large_turn = 0;
    int small_turn = 0;
    std::thread large([&] {
        EXPECT_TRUE(queue.Acquire(
            [&] {
                if (!space.Take(4)) return false;
                large_turn = ++order;
                return true;
            },
            Clock::now() + 30s));
    });
    WaitForWaiters(queue, 1);
    std::thread small([&] {
        EXPECT_TRUE(queue.Acquire(
            [&] {
                if (!space.Take(1)) return false;
                small_turn = ++order;
                return true;
            },
            Clock::now() + 30s));
    });
    WaitForWaiters(queue, 2);
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(queue.waiters(), 2u);
    EXPECT_EQ(space.free, 1);
    space.Give(4, queue);
    large.join();
    small.join();
    EXPECT_EQ(large_turn, 1);
    EXPECT_EQ(small_turn, 2);
}

// The one behind gets its turn when the first gives up.
TEST(StagingWaitQueueTest, TimedOutWaiterMakesWay) {
    StagingWaitQueue queue(4);
    Space space{1};
    std::thread large([&] {
        EXPECT_FALSE(
            queue.Acquire([&] { return space.Take(9); }, Clock::now() + 300ms));
    });
    WaitForWaiters(queue, 1);
    EXPECT_TRUE(
        queue.Acquire([&] { return space.Take(1); }, Clock::now() + 30s));
    large.join();
}

TEST(StagingWaitQueueTest, CallersBeyondTheLimitFailAtOnce) {
    StagingWaitQueue queue(1);
    Space space{0};
    std::thread waiter([&] {
        EXPECT_TRUE(
            queue.Acquire([&] { return space.Take(1); }, Clock::now() + 30s));
    });
    WaitForWaiters(queue, 1);
    const auto start = Clock::now();
    EXPECT_FALSE(queue.Acquire([&] { return space.Take(1); }, start + 30s));
    EXPECT_LT(Clock::now() - start, 10s);
    space.Give(1, queue);
    waiter.join();
}

TEST(StagingWaitQueueTest, ThrowingAttemptLeavesTheQueue) {
    StagingWaitQueue queue(1);
    int attempts = 0;
    EXPECT_THROW(queue.Acquire(
                     [&]() -> bool {
                         if (++attempts == 2) throw std::runtime_error("no");
                         return false;
                     },
                     Clock::now() + 30s),
                 std::runtime_error);
    EXPECT_EQ(queue.waiters(), 0u);
    EXPECT_TRUE(queue.Acquire([] { return true; }, Clock::now()));
}

TEST(StagingWaitQueueTest, ManyReadersAllGetTheirTurn) {
    constexpr int kThreads = 16;
    constexpr int kSpace = 7;
    StagingWaitQueue queue(kThreads);
    Space space{kSpace};
    std::atomic<int> served{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < 200; ++i) {
                const int need = 1 + (t + i) % kSpace;
                if (!queue.Acquire([&] { return space.Take(need); },
                                   Clock::now() + 60s))
                    continue;
                std::this_thread::yield();
                space.Give(need, queue);
                ++served;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(served, kThreads * 200);
    EXPECT_EQ(space.free, kSpace);
    EXPECT_EQ(queue.waiters(), 0u);
}

}  // namespace
}  // namespace mooncake
