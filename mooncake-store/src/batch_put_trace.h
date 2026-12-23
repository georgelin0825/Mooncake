#pragma once

#include <glog/logging.h>

#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

namespace mooncake::batch_put_trace {

struct Config {
    bool enabled = false;
    uint64_t slow_ns = 100000000;

    static Config FromEnvironment() noexcept {
        Config config;
        if (const char* value = std::getenv("MC_STORE_BATCH_PUT_TRACE")) {
            const std::string_view text(value);
            config.enabled = text == "1" || text == "true" || text == "on";
        }
        if (const char* value =
                std::getenv("MC_STORE_BATCH_PUT_TRACE_SLOW_US")) {
            const std::string_view text(value);
            uint64_t us = 0;
            const auto parsed =
                std::from_chars(text.data(), text.data() + text.size(), us);
            if (parsed.ec == std::errc{} &&
                parsed.ptr == text.data() + text.size() &&
                us <= std::numeric_limits<uint64_t>::max() / 1000) {
                config.slow_ns = us * 1000;
            }
        }
        return config;
    }
};

inline const Config& GetConfig() noexcept {
    static const Config config = Config::FromEnvironment();
    return config;
}

enum class Api { kRealBatchPutFrom, kClientBatchPut };
enum class Phase : size_t {
    kClient,
    kPrepare,
    kStart,
    kStartRpc,
    kPreSubmit,
    kSubmit,
    kWait,
    kPostWait,
    kFinalize,
    kCollect,
    kCount
};

inline constexpr std::array<const char*, static_cast<size_t>(Phase::kCount)>
    kPhaseNames = {"client", "prepare", "start",     "start_rpc", "pre_submit",
                   "submit", "wait",    "post_wait", "finalize",  "collect"};

struct PhaseRecord {
    uint64_t begin_ns = 0;
    uint64_t end_ns = 0;
    uint64_t duration_ns = 0;
    uint64_t calls = 0;
    uint64_t exceptions = 0;
};

struct Record {
    Api api = Api::kClientBatchPut;
    uint64_t batch_id = 0;
    uint64_t parent_batch_id = 0;
    long pid = 0;
    long native_tid = 0;
    uint64_t begin_ns = 0;
    uint64_t end_ns = 0;
    uint64_t key_count = 0;
    uint64_t requested_bytes = 0;
    uint64_t slice_count = 0;
    uint64_t result_count = 0;
    uint64_t ok_count = 0;
    uint64_t error_count = 0;
    uint64_t already_exists_count = 0;
    uint64_t no_available_handle_count = 0;
    bool requested_bytes_valid = true;
    bool results_known = false;
    bool client_entered = false;
    bool exception = false;
    bool clock_valid = true;
    bool group_by_target = false;
    bool has_stager = false;
    bool has_cold = false;
    std::array<PhaseRecord, static_cast<size_t>(Phase::kCount)> phases{};
};

inline uint64_t MonotonicNs() noexcept {
    timespec value{};
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0;
    return static_cast<uint64_t>(value.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(value.tv_nsec);
}

inline std::string Format(const Record& r) {
    std::ostringstream line;
    line << std::boolalpha;
    line << "[BATCH-PUT-TRACE] {\"schema_version\":1,\"api\":\""
         << (r.api == Api::kRealBatchPutFrom ? "batch_put_from" : "BatchPut")
         << "\",\"clock_domain\":\"CLOCK_MONOTONIC\",\"pid\":" << r.pid
         << ",\"native_tid\":" << r.native_tid << ",\"batch_id\":" << r.batch_id
         << ",\"parent_batch_id\":" << r.parent_batch_id
         << ",\"mono_start_ns\":" << r.begin_ns
         << ",\"mono_end_ns\":" << r.end_ns << ",\"key_count\":" << r.key_count
         << ",\"requested_bytes\":" << r.requested_bytes
         << ",\"slice_count\":" << r.slice_count
         << ",\"result_count\":" << r.result_count
         << ",\"ok_count\":" << r.ok_count
         << ",\"error_count\":" << r.error_count
         << ",\"already_exists_count\":" << r.already_exists_count
         << ",\"no_available_handle_count\":" << r.no_available_handle_count
         << ",\"requested_bytes_valid\":" << r.requested_bytes_valid
         << ",\"results_known\":" << r.results_known
         << ",\"client_entered\":" << r.client_entered
         << ",\"exception\":" << r.exception
         << ",\"clock_valid\":" << r.clock_valid
         << ",\"group_by_target\":" << r.group_by_target
         << ",\"has_stager\":" << r.has_stager << ",\"has_cold\":" << r.has_cold
         << ",\"phases\":{";
    for (size_t i = 0; i < r.phases.size(); ++i) {
        if (i) line << ',';
        const auto& p = r.phases[i];
        line << '"' << kPhaseNames[i] << "\":";
        if (!p.calls) {
            line << "null";
        } else {
            line << "{\"mono_start_ns\":" << p.begin_ns
                 << ",\"mono_end_ns\":" << p.end_ns
                 << ",\"duration_ns\":" << p.duration_ns
                 << ",\"calls\":" << p.calls
                 << ",\"exceptions\":" << p.exceptions << '}';
        }
    }
    line << "}}";
    return line.str();
}

inline void Emit(const Record& r) { LOG(INFO) << Format(r); }

struct Hooks {
    uint64_t (*now)() noexcept = MonotonicNs;
    void (*emit)(const Record&) = Emit;
};

struct State {
    Record record;
    Hooks hooks;
};

inline thread_local State* current = nullptr;
inline std::atomic<uint64_t> next_id{1};

class ScopedPhase {
   public:
    explicit ScopedPhase(Phase phase, State* state = current) noexcept
        : state_(state), phase_(phase) {
        if (!state_) return;
        begin_ = state_->hooks.now();
        exceptions_ = std::uncaught_exceptions();
        auto& record = state_->record.phases[static_cast<size_t>(phase_)];
        if (!record.calls++) record.begin_ns = begin_;
    }
    ScopedPhase(const ScopedPhase&) = delete;
    ScopedPhase& operator=(const ScopedPhase&) = delete;
    ~ScopedPhase() noexcept { End(); }

    void End() noexcept {
        if (!state_) return;
        const uint64_t end = state_->hooks.now();
        auto& record = state_->record.phases[static_cast<size_t>(phase_)];
        record.end_ns = end;
        if (!begin_ || end < begin_) {
            state_->record.clock_valid = false;
        } else {
            record.duration_ns += end - begin_;
        }
        record.exceptions += std::uncaught_exceptions() > exceptions_;
        state_ = nullptr;
    }

   private:
    State* state_ = nullptr;
    Phase phase_;
    uint64_t begin_ = 0;
    int exceptions_ = 0;
};

class Scope {
   public:
    explicit Scope(Api api, uint64_t key_count,
                   const Config& config = GetConfig(),
                   Hooks hooks = {}) noexcept
        : config_(config) {
        if (!config.enabled) return;
        if (api == Api::kClientBatchPut && current &&
            current->record.api == Api::kRealBatchPutFrom &&
            !current->record.client_entered) {
            active_ = current;
            active_->record.client_entered = true;
            return;
        }
        previous_ = current;
        own_.emplace();
        own_->hooks = hooks;
        active_ = &*own_;
        owner_ = true;
        current = active_;
        auto& r = active_->record;
        r.api = api;
        r.batch_id = next_id.fetch_add(1, std::memory_order_relaxed);
        r.parent_batch_id = previous_ ? previous_->record.batch_id : 0;
        r.pid = getpid();
        r.native_tid = syscall(SYS_gettid);
        r.begin_ns = hooks.now();
        r.key_count = key_count;
        r.client_entered = api == Api::kClientBatchPut;
        exceptions_ = std::uncaught_exceptions();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() noexcept {
        if (!owner_) return;
        auto& r = own_->record;
        r.end_ns = own_->hooks.now();
        r.exception = std::uncaught_exceptions() > exceptions_;
        if (r.exception) r.results_known = false;
        r.clock_valid = r.clock_valid && r.begin_ns && r.end_ns >= r.begin_ns;
        current = previous_;
        if (!r.clock_valid || r.end_ns - r.begin_ns >= config_.slow_ns) {
            try {
                own_->hooks.emit(r);
            } catch (...) {
                // Observability must preserve the result and exception in
                // flight.
            }
        }
    }

    State* state() const noexcept { return active_; }
    Record* record() noexcept { return active_ ? &active_->record : nullptr; }

    void AddBytes(uint64_t bytes) noexcept {
        if (!active_) return;
        auto& r = active_->record;
        if (bytes > std::numeric_limits<uint64_t>::max() - r.requested_bytes) {
            r.requested_bytes_valid = false;
            return;
        }
        r.requested_bytes += bytes;
    }

    template <class Results, class Code>
    void ResultsReturned(const Results& results, Code code,
                         int no_available_handle) noexcept {
        if (!active_) return;
        auto& r = active_->record;
        r.result_count = results.size();
        r.ok_count = r.error_count = r.no_available_handle_count = 0;
        for (const auto& result : results) {
            const int value = code(result);
            r.ok_count += value == 0;
            r.error_count += value != 0;
            r.no_available_handle_count += value == no_available_handle;
        }
        r.results_known = true;
    }

   private:
    Config config_;
    std::optional<State> own_;
    State* active_ = nullptr;
    State* previous_ = nullptr;
    bool owner_ = false;
    int exceptions_ = 0;
};

}  // namespace mooncake::batch_put_trace
