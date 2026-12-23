#pragma once

#include "transfer_trace.h"
#include "relay_trace_sample.h"

namespace mooncake::relay_phase_trace {

using Clock = uint64_t (*)() noexcept;
inline uint64_t Now(bool enabled,
                    Clock clock = batch_put_trace::MonotonicNs) noexcept {
    return enabled ? clock() : 0;
}
inline uint64_t Elapsed(uint64_t begin, uint64_t end) noexcept {
    return begin && end >= begin ? end - begin : 0;
}

class Timer {
   public:
    explicit Timer(uint64_t* destination,
                   Clock clock = batch_put_trace::MonotonicNs) noexcept
        : destination_(destination),
          clock_(clock),
          begin_(Now(destination != nullptr, clock)) {}
    ~Timer() noexcept {
        if (destination_) *destination_ += Elapsed(begin_, clock_());
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;

   private:
    uint64_t* destination_;
    Clock clock_;
    uint64_t begin_;
};

struct Round {
    bool enabled = false;
    uint64_t wall_ns = 0;
    uint64_t completion_lock_wait_ns = 0;
    uint64_t lookup_ns = 0;
    uint64_t slot_wait_ns = 0;
    uint64_t copy_in_ns = 0;
    uint64_t rpc_ns = 0;
    uint64_t copy_out_ns = 0;
    uint64_t fence_ns = 0;
    uint64_t rpc_calls = 0;
    uint64_t direct_calls = 0;
    uint64_t max_rpc_ns = 0;
    uint64_t max_rpc_sequence = 0;
};

class RpcTimer {
   public:
    RpcTimer(Round& round, uint64_t sequence, bool direct,
             Clock clock = batch_put_trace::MonotonicNs) noexcept
        : round_(round),
          sequence_(sequence),
          clock_(clock),
          begin_(Now(round.enabled, clock)) {
        if (round_.enabled) {
            ++round_.rpc_calls;
            round_.direct_calls += direct;
        }
    }
    ~RpcTimer() noexcept {
        if (!round_.enabled) return;
        const auto elapsed = Elapsed(begin_, clock_());
        round_.rpc_ns += elapsed;
        if (elapsed >= round_.max_rpc_ns) {
            round_.max_rpc_ns = elapsed;
            round_.max_rpc_sequence = sequence_;
        }
    }

   private:
    Round& round_;
    uint64_t sequence_;
    Clock clock_;
    uint64_t begin_;
};

struct Requester {
    transfer_trace::Config config;
    std::string requester;
    uint64_t operation_id = 0;
    uint64_t task_id = 0;
    uint64_t parent_task_id = 0;
    uint64_t api_call_id = 0;
    uint64_t batch_get_call_id = 0;
    uint64_t submit_ns = 0;
    uint64_t completed_ns = 0;
    uint64_t queue_ns = 0;
    uint64_t plan_ns = 0;
    uint64_t plan_done_ns = 0;
    uint64_t plan_publish_wait_ns = 0;
    uint64_t scheduler_idle_ns = 0;
    uint64_t idle_begin_ns = 0;
    uint64_t fallback_ns = 0;
    uint64_t bytes = 0;
    uint64_t transfers = 0;
    uint64_t rounds_planned = 0;
    uint64_t rounds_started = 0;
    uint64_t rounds_completed = 0;
    uint64_t rounds_succeeded = 0;
    uint64_t peak_concurrent = 0;
    uint64_t dispatch_running_rounds_max = 0;
    uint64_t dispatch_running_operations_max = 0;
    uint64_t bound = 0;
    bool write = false;
    bool fallback = false;
    int result = 0;
    Round totals;

    // The caller holds the existing relay queue mutex. Round storage is local
    // to the running worker and is merged exactly once after it returns.
    void Add(const Round& r) noexcept {
        totals.wall_ns += r.wall_ns;
        totals.completion_lock_wait_ns += r.completion_lock_wait_ns;
        totals.lookup_ns += r.lookup_ns;
        totals.slot_wait_ns += r.slot_wait_ns;
        totals.copy_in_ns += r.copy_in_ns;
        totals.rpc_ns += r.rpc_ns;
        totals.copy_out_ns += r.copy_out_ns;
        totals.fence_ns += r.fence_ns;
        totals.rpc_calls += r.rpc_calls;
        totals.direct_calls += r.direct_calls;
        if (r.max_rpc_ns >= totals.max_rpc_ns) {
            totals.max_rpc_ns = r.max_rpc_ns;
            totals.max_rpc_sequence = r.max_rpc_sequence;
        }
    }
};

inline std::atomic<uint64_t> next_operation_id{1};
inline std::unique_ptr<Requester> NewRequester(
    const std::string& requester, bool write,
    const transfer_trace::Config& config = transfer_trace::GetConfig(),
    Clock clock = batch_put_trace::MonotonicNs) noexcept {
    if (!config.enabled) return nullptr;
    try {
        auto r = std::make_unique<Requester>();
        r->config = config;
        r->requester = requester;
        r->write = write;
        r->operation_id =
            next_operation_id.fetch_add(1, std::memory_order_relaxed);
        r->submit_ns = clock();
        if (transfer_trace::current) {
            const auto& parent = transfer_trace::current->submission();
            r->task_id = parent.task_id;
            r->parent_task_id = parent.parent_task_id;
            r->api_call_id = parent.api_call_id;
            if (std::string_view(parent.api) == "BatchGet")
                r->batch_get_call_id = parent.api_call_id;
        }
        return r;
    } catch (...) {
        return nullptr;
    }
}

inline bool ShouldEmit(bool enabled, uint64_t begin, uint64_t end, bool failed,
                       uint64_t slow_ns) noexcept {
    return enabled &&
           (failed || !begin || end < begin || end - begin >= slow_ns);
}

inline std::string Format(const Requester& r) {
    std::ostringstream out;
    out << "[STORE-RELAY-REQUESTER-TRACE] {\"schema_version\":1,\"pid\":"
        << getpid() << ",\"clock_domain\":\"CLOCK_MONOTONIC\",\"requester\":";
    transfer_trace::Quoted(out, r.requester);
    out << ",\"operation_id\":" << r.operation_id
        << ",\"task_id\":" << r.task_id
        << ",\"parent_task_id\":" << r.parent_task_id
        << ",\"api_call_id\":" << r.api_call_id
        << ",\"batch_get_call_id\":" << r.batch_get_call_id << ",\"op\":\""
        << (r.write ? "WRITE" : "READ") << "\",\"submit_ns\":" << r.submit_ns
        << ",\"completed_ns\":" << r.completed_ns
        << ",\"wall_ns\":" << Elapsed(r.submit_ns, r.completed_ns)
        << ",\"queue_ns\":" << r.queue_ns << ",\"plan_ns\":" << r.plan_ns
        << ",\"plan_publish_wait_ns\":" << r.plan_publish_wait_ns
        << ",\"scheduler_idle_ns\":" << r.scheduler_idle_ns
        << ",\"bytes\":" << r.bytes << ",\"transfers\":" << r.transfers
        << ",\"rounds_planned\":" << r.rounds_planned
        << ",\"rounds_started\":" << r.rounds_started
        << ",\"rounds_completed\":" << r.rounds_completed
        << ",\"rounds_succeeded\":" << r.rounds_succeeded
        << ",\"round_bound\":" << r.bound
        << ",\"peak_concurrent\":" << r.peak_concurrent
        << ",\"dispatch_running_rounds_max\":" << r.dispatch_running_rounds_max
        << ",\"dispatch_running_operations_max\":"
        << r.dispatch_running_operations_max
        << ",\"round_wall_sum_ns\":" << r.totals.wall_ns
        << ",\"round_completion_lock_wait_sum_ns\":"
        << r.totals.completion_lock_wait_ns
        << ",\"lookup_sum_ns\":" << r.totals.lookup_ns
        << ",\"outbound_slot_wait_sum_ns\":" << r.totals.slot_wait_ns
        << ",\"requester_copy_in_sum_ns\":" << r.totals.copy_in_ns
        << ",\"owner_rpc_sum_ns\":" << r.totals.rpc_ns
        << ",\"requester_copy_out_sum_ns\":" << r.totals.copy_out_ns
        << ",\"fence_sum_ns\":" << r.totals.fence_ns
        << ",\"rpc_calls\":" << r.totals.rpc_calls
        << ",\"direct_rpc_calls\":" << r.totals.direct_calls
        << ",\"max_rpc_ns\":" << r.totals.max_rpc_ns
        << ",\"max_rpc_sequence\":" << r.totals.max_rpc_sequence
        << ",\"fallback_ns\":" << r.fallback_ns
        << ",\"fallback\":" << std::boolalpha << r.fallback
        << ",\"result\":" << r.result << '}';
    return out.str();
}
inline void Emit(const Requester& r) noexcept {
    if (!ShouldEmit(r.config.enabled, r.submit_ns, r.completed_ns,
                    r.result != 0, r.config.slow_ns))
        return;
    try {
        LOG(INFO) << Format(r);
    } catch (...) {
    }
}

struct Owner {
    bool enabled = false;
    uint64_t sample_period = 0;
    uint64_t sample_key = 0;
    bool sampled = false;
    uint64_t begin_ns = 0;
    uint64_t end_ns = 0;
    uint64_t queue_wait_ns = 0;
    bool queue_observed = false;
    uint64_t enter_ns = 0;
    uint64_t regions_lock_ns = 0;
    uint64_t validate_lookup_ns = 0;
    uint64_t open_segment_ns = 0;
    uint64_t slot_wait_ns = 0;
    uint64_t one_hop_map_ns = 0;
    uint64_t one_hop_copy_ns = 0;
    uint64_t copy_ns = 0;
    uint64_t engine_ns = 0;
    uint64_t bytes = 0;
    uint64_t pieces = 0;
    uint64_t rounds = 0;
    bool one_hop = false;
    int32_t device = -1;
};

inline std::string FormatIdentity(const std::string& requester,
                                  const std::string& segment_name,
                                  const std::string& endpoint,
                                  const std::string& owner_name,
                                  uint64_t pid) {
    std::ostringstream out;
    out << "[STORE-RELAY-IDENTITY] {\"schema_version\":1,\"pid\":" << pid
        << ",\"requester\":";
    transfer_trace::Quoted(out, requester);
    out << ",\"segment_name\":";
    transfer_trace::Quoted(out, segment_name);
    out << ",\"advertised_endpoint\":";
    transfer_trace::Quoted(out, endpoint);
    out << ",\"owner_name\":";
    transfer_trace::Quoted(out, owner_name);
    out << '}';
    return out.str();
}

inline std::string Format(const Owner& r, const std::string& requester,
                          uint64_t sequence, bool write, bool direct, bool ok,
                          bool direct_failed) {
    std::ostringstream out;
    out << "[STORE-RELAY-OWNER-TRACE] {\"schema_version\":1,\"pid\":"
        << getpid() << ",\"clock_domain\":\"CLOCK_MONOTONIC\",\"requester\":";
    transfer_trace::Quoted(out, requester);
    out << ",\"sequence\":" << sequence << ",\"op\":\""
        << (write ? "WRITE" : "READ")
        << "\",\"sampled\":" << std::boolalpha << r.sampled
        << ",\"sample_period\":" << r.sample_period
        << ",\"sample_key\":\"" << std::hex << r.sample_key << std::dec
        << "\",\"handler_begin_ns\":" << r.begin_ns
        << ",\"handler_end_ns\":" << r.end_ns
        << ",\"handler_wall_ns\":" << Elapsed(r.begin_ns, r.end_ns)
        << ",\"queue_wait_ns\":" << r.queue_wait_ns
        << ",\"queue_observed\":" << std::boolalpha << r.queue_observed
        << ",\"enter_ns\":" << r.enter_ns
        << ",\"regions_lock_ns\":" << r.regions_lock_ns
        << ",\"validate_lookup_ns\":" << r.validate_lookup_ns
        << ",\"open_segment_ns\":" << r.open_segment_ns
        << ",\"inbound_slot_wait_ns\":" << r.slot_wait_ns
        << ",\"one_hop_map_ns\":" << r.one_hop_map_ns
        << ",\"one_hop_copy_ns\":" << r.one_hop_copy_ns
        << ",\"copy_sum_ns\":" << r.copy_ns
        << ",\"engine_sum_ns\":" << r.engine_ns
        << ",\"bytes_requested\":" << r.bytes << ",\"pieces\":" << r.pieces
        << ",\"owner_rounds\":" << r.rounds << ",\"device\":" << r.device
        << ",\"direct\":" << direct << ",\"one_hop\":" << r.one_hop
        << ",\"ok\":" << ok << ",\"direct_failed\":" << direct_failed << '}';
    return out.str();
}
inline void Emit(const Owner& r, const std::string& requester,
                 uint64_t sequence, bool write, bool direct, bool ok,
                 bool direct_failed,
                 const transfer_trace::Config& config =
                     transfer_trace::GetConfig()) noexcept {
    const auto handler = Elapsed(r.begin_ns, r.end_ns);
    if (!r.enabled || (!r.sampled && ok && r.begin_ns && r.end_ns >= r.begin_ns &&
                       handler < config.slow_ns &&
                       r.queue_wait_ns < config.slow_ns - handler))
        return;
    try {
        LOG(INFO) << Format(r, requester, sequence, write, direct, ok,
                            direct_failed);
    } catch (...) {
    }
}

}  // namespace mooncake::relay_phase_trace
