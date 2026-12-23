#pragma once

#include <chrono>
#include <cstdint>

namespace mooncake {

inline uint64_t RpcWorkerTimingNow() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct RpcWorkerTimingConfig {
    bool enabled = false;
    uint64_t (*now)() noexcept = RpcWorkerTimingNow;
};

struct RpcWorkerTiming {
    uint64_t queued_ns = 0;
    uint64_t started_ns = 0;
};

inline thread_local const RpcWorkerTiming* current_rpc_worker_timing = nullptr;

// The opt-in handler owns this stack value for the complete synchronous
// method call. Nested calls restore their enclosing timing on every exit.
class ScopedRpcWorkerTiming {
   public:
    explicit ScopedRpcWorkerTiming(const RpcWorkerTiming& timing) noexcept
        : previous_(current_rpc_worker_timing) {
        current_rpc_worker_timing = &timing;
    }
    ~ScopedRpcWorkerTiming() { current_rpc_worker_timing = previous_; }
    ScopedRpcWorkerTiming(const ScopedRpcWorkerTiming&) = delete;
    ScopedRpcWorkerTiming& operator=(const ScopedRpcWorkerTiming&) = delete;

   private:
    const RpcWorkerTiming* previous_;
};

}  // namespace mooncake
