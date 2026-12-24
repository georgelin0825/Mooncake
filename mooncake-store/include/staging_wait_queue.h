#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <utility>

namespace mooncake {

// Bounded, first-come first-served wait for space in the SSD offload staging
// buffer (MOONCAKE_OFFLOAD_STAGING_WAIT_MS).
//
// A waiter must hold no staging of its own: `attempt` takes everything it needs
// or gives everything back. Then every byte a waiter needs is held by a read
// that can finish without it, so waiters cannot deadlock on each other, and the
// deadline covers a holder that never releases.
//
// Only the longest waiter tries. A large read is therefore not starved by small
// ones that arrive later, at the price of holding those back until it got its
// space or gave up.
class StagingWaitQueue {
   public:
    using Clock = std::chrono::steady_clock;

    // A waiter occupies its caller's thread, which for a remote read is one of
    // the RPC server's worker threads: callers beyond max_waiters fail at once.
    explicit StagingWaitQueue(size_t max_waiters) : max_waiters_(max_waiters) {}

    StagingWaitQueue(const StagingWaitQueue&) = delete;
    StagingWaitQueue& operator=(const StagingWaitQueue&) = delete;

    // Runs attempt() until it returns true or the deadline passes; returns
    // whether it did. attempt() runs without the queue's lock held.
    template <typename Attempt>
    bool Acquire(Attempt&& attempt, Clock::time_point deadline) {
        std::unique_lock lock(mutex_);
        if (waiters_.empty()) {
            lock.unlock();
            if (attempt()) return true;
            lock.lock();
        }
        if (waiters_.size() >= max_waiters_) return false;

        Turn turn(*this, lock);
        while (changed_.wait_until(lock, deadline,
                                   [&] { return turn.IsFirst(); })) {
            const uint64_t seen = releases_;
            lock.unlock();
            const bool done = attempt();
            lock.lock();
            if (done) return true;
            // A lease that expires frees nothing until a garbage collection
            // finds it, which attempt() runs, so also retry without a release.
            changed_.wait_until(lock,
                                std::min(deadline, Clock::now() + kRetryPeriod),
                                [&] { return releases_ != seen; });
            if (releases_ == seen && Clock::now() >= deadline) return false;
        }
        return false;
    }

    // Call after staging memory went back to the allocator.
    void NotifyReleased() {
        {
            std::lock_guard lock(mutex_);
            ++releases_;
            if (waiters_.empty()) return;
        }
        changed_.notify_all();
    }

    size_t waiters() const {
        std::lock_guard lock(mutex_);
        return waiters_.size();
    }

   private:
    static constexpr std::chrono::milliseconds kRetryPeriod{50};

    // A place in the queue, given up on every way out of Acquire.
    class Turn {
       public:
        Turn(StagingWaitQueue& queue, std::unique_lock<std::mutex>& lock)
            : queue_(queue),
              lock_(lock),
              place_(queue.waiters_.insert(queue.waiters_.end(), this)) {}
        ~Turn() {
            if (!lock_.owns_lock()) lock_.lock();
            queue_.waiters_.erase(place_);
            queue_.changed_.notify_all();
        }
        bool IsFirst() const { return queue_.waiters_.front() == this; }

       private:
        StagingWaitQueue& queue_;
        std::unique_lock<std::mutex>& lock_;
        std::list<const Turn*>::iterator place_;
    };

    const size_t max_waiters_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::list<const Turn*> waiters_;
    uint64_t releases_ = 0;
};

}  // namespace mooncake
