#pragma once

#include "batch_put_trace.h"

#include <memory>
#include <string>
#include <vector>

namespace mooncake::transfer_trace {

struct Config {
    bool enabled = false;
    uint64_t slow_ns = 100000000;

    static Config FromEnvironment() noexcept {
        Config config;
        if (const char* value = std::getenv("MC_STORE_TRANSFER_TRACE")) {
            const std::string_view text(value);
            config.enabled = text == "1" || text == "true" || text == "on";
        }
        if (const char* value =
                std::getenv("MC_STORE_TRANSFER_TRACE_SLOW_US")) {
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

struct Transfer {
    std::string source_endpoint;
    std::string destination_endpoint;
    uint64_t bytes = 0;
    uint64_t slice_count = 0;
};

// Worker-local observations are copied once by the result publisher. Missing
// phases stay null, including a call that threw before returning.
struct MemcpyPhases {
    std::optional<uint64_t> dequeued_ns;
    std::optional<uint64_t> copy_started_ns;
    std::optional<uint64_t> copy_returned_ns;
    std::optional<uint64_t> sync_started_ns;
    std::optional<uint64_t> sync_returned_ns;
    std::optional<uint64_t> cleanup_sync_started_ns;
    std::optional<uint64_t> cleanup_sync_returned_ns;

    bool ClockValid(uint64_t begin, uint64_t end) const noexcept {
        for (const auto& time :
             {dequeued_ns, copy_started_ns, copy_returned_ns, sync_started_ns,
              sync_returned_ns, cleanup_sync_started_ns,
              cleanup_sync_returned_ns}) {
            if (!time) continue;
            if (!*time || *time < begin || *time > end) return false;
            begin = *time;
        }
        return true;
    }
};

struct Record {
    uint64_t task_id = 0;
    uint64_t parent_task_id = 0;
    long pid = 0;
    long submit_tid = 0;
    long context_tid = 0;
    const char* api = "unknown";
    uint64_t api_call_id = 0;
    uint64_t batch_put_id = 0;
    uint64_t parent_batch_put_id = 0;
    const char* op = "READ";
    const char* path = "UNKNOWN";
    int intent = 0;
    uint64_t bytes = 0;
    uint64_t slice_count = 0;
    std::vector<Transfer> transfers;
    uint64_t submit_ns = 0;
    uint64_t event_ns = 0;
    std::optional<uint64_t> result_published_ns;
    std::optional<MemcpyPhases> local_memcpy;
    const char* event = "result_published";
    std::optional<int> error_code;
    std::optional<bool> backend_terminal;
    bool timed_out = false;
    bool relay_fallback = false;
    std::optional<uint64_t> te_batch_id;
    bool metadata_valid = true;
    bool clock_valid = true;
};

inline void Quoted(std::ostream& out, const std::string& text) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') {
            out << '\\' << c;
        } else if (c < 0x20) {
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else {
            out << c;
        }
    }
    out << '"';
}

template <typename T>
inline void Nullable(std::ostream& out, const std::optional<T>& value) {
    if (value)
        out << *value;
    else
        out << "null";
}

inline std::string Format(const Record& r) {
    std::ostringstream out;
    out << std::boolalpha
        << "[STORE-TRANSFER-TRACE] {\"schema_version\":1,"
           "\"clock_domain\":\"CLOCK_MONOTONIC\",\"task_id\":"
        << r.task_id << ",\"parent_task_id\":" << r.parent_task_id
        << ",\"pid\":" << r.pid << ",\"submit_tid\":" << r.submit_tid
        << ",\"context_tid\":" << r.context_tid << ",\"api\":\"" << r.api
        << "\",\"api_call_id\":" << r.api_call_id
        << ",\"batch_put_id\":" << r.batch_put_id
        << ",\"parent_batch_put_id\":" << r.parent_batch_put_id << ",\"op\":\""
        << r.op << "\",\"path\":\"" << r.path << "\",\"intent\":" << r.intent
        << ",\"bytes\":" << r.bytes << ",\"slice_count\":" << r.slice_count
        << ",\"transfers\":[";
    for (size_t i = 0; i < r.transfers.size(); ++i) {
        if (i) out << ',';
        const auto& transfer = r.transfers[i];
        out << "{\"source_endpoint\":";
        Quoted(out, transfer.source_endpoint);
        out << ",\"destination_endpoint\":";
        Quoted(out, transfer.destination_endpoint);
        out << ",\"bytes\":" << transfer.bytes
            << ",\"slice_count\":" << transfer.slice_count << '}';
    }
    out << "],\"submit_ns\":" << r.submit_ns << ",\"event_ns\":" << r.event_ns
        << ",\"result_published_ns\":";
    Nullable(out, r.result_published_ns);
    out << ",\"local_memcpy\":";
    if (r.local_memcpy) {
        const auto& phases = *r.local_memcpy;
        out << "{\"dequeued_ns\":";
        Nullable(out, phases.dequeued_ns);
        out << ",\"copy_started_ns\":";
        Nullable(out, phases.copy_started_ns);
        out << ",\"copy_returned_ns\":";
        Nullable(out, phases.copy_returned_ns);
        out << ",\"sync_started_ns\":";
        Nullable(out, phases.sync_started_ns);
        out << ",\"sync_returned_ns\":";
        Nullable(out, phases.sync_returned_ns);
        out << ",\"cleanup_sync_started_ns\":";
        Nullable(out, phases.cleanup_sync_started_ns);
        out << ",\"cleanup_sync_returned_ns\":";
        Nullable(out, phases.cleanup_sync_returned_ns);
        out << '}';
    } else {
        out << "null";
    }
    out << ",\"event\":\"" << r.event << "\",\"error_code\":";
    Nullable(out, r.error_code);
    out << ",\"backend_terminal\":";
    Nullable(out, r.backend_terminal);
    out << ",\"timed_out\":" << r.timed_out
        << ",\"relay_fallback\":" << r.relay_fallback << ",\"te_batch_id\":";
    Nullable(out, r.te_batch_id);
    out << ",\"metadata_valid\":" << r.metadata_valid
        << ",\"clock_valid\":" << r.clock_valid << '}';
    return out.str();
}

inline void Emit(const Record& r) { LOG(INFO) << Format(r); }

struct Hooks {
    uint64_t (*now)() noexcept = batch_put_trace::MonotonicNs;
    void (*emit)(const Record&) = Emit;
};

inline std::atomic<uint64_t> next_id{1};
inline thread_local uint64_t batch_get_call_id = 0;

class BatchGetScope {
   public:
    explicit BatchGetScope(const Config& config = GetConfig()) noexcept
        : previous_(batch_get_call_id) {
        if (config.enabled && !batch_get_call_id)
            batch_get_call_id = next_id.fetch_add(1, std::memory_order_relaxed);
    }
    ~BatchGetScope() { batch_get_call_id = previous_; }
    BatchGetScope(const BatchGetScope&) = delete;
    BatchGetScope& operator=(const BatchGetScope&) = delete;

   private:
    uint64_t previous_;
};

class State;

// Aggregating a split batch calls child futures under collect_mutex_. Keep
// their shared diagnostic states alive and flush after that mutex is released.
class EmissionScope {
   public:
    EmissionScope() noexcept;
    ~EmissionScope() noexcept;
    EmissionScope(const EmissionScope&) = delete;
    EmissionScope& operator=(const EmissionScope&) = delete;
    void Add(std::shared_ptr<State> state) {
        pending_.push_back(std::move(state));
    }

   private:
    EmissionScope* previous_;
    std::vector<std::shared_ptr<State>> pending_;
};

inline thread_local EmissionScope* deferred_emission = nullptr;

class State : public std::enable_shared_from_this<State> {
   public:
    State(Record record, Config config, Hooks hooks)
        : record_(std::move(record)), config_(config), hooks_(hooks) {}

    // Submission metadata is initialized before the OperationState escapes to
    // a worker. Worker observations live separately and are published once.
    Record& submission() noexcept { return record_; }
    const Record& submission() const noexcept { return record_; }
    void Bind() noexcept { bound_ = true; }
    void Unbind() noexcept { bound_ = false; }
    bool bound() const noexcept { return bound_; }
    void MarkFallback() noexcept { fallback_.store(true); }
    uint64_t Now() const noexcept { return hooks_.now(); }

    // Called at the existing Store result publication point, under its mutex.
    // It records scalar values only and never formats or invokes the sink.
    void Publish(int error, std::optional<bool> terminal,
                 bool timed_out = false,
                 const MemcpyPhases* local_memcpy = nullptr) noexcept {
        if (publishing_.exchange(true)) return;
        error_ = error;
        terminal_ = terminal ? (*terminal ? 1 : 0) : -1;
        timed_out_ = timed_out;
        if (local_memcpy) local_memcpy_ = *local_memcpy;
        published_ns_ = hooks_.now();
        published_.store(true, std::memory_order_release);
    }

    void EmitPublished() noexcept {
        if (!published_.load(std::memory_order_acquire) || emitted_.load())
            return;
        try {
            if (deferred_emission) {
                deferred_emission->Add(shared_from_this());
                return;
            }
            if (emitted_.exchange(true)) return;
            Record record = record_;
            record.event_ns = published_ns_;
            record.clock_valid = record.submit_ns && record.event_ns &&
                                 record.event_ns >= record.submit_ns;
            record.local_memcpy = local_memcpy_;
            if (record.local_memcpy)
                record.clock_valid = record.clock_valid &&
                                     record.local_memcpy->ClockValid(
                                         record.submit_ns, record.event_ns);
            record.result_published_ns = published_ns_;
            record.error_code = error_;
            if (terminal_ >= 0) record.backend_terminal = terminal_ == 1;
            record.timed_out = timed_out_;
            record.relay_fallback = fallback_.load();
            EmitIfSlow(record);
        } catch (...) {
            // Diagnostics must not change the transfer result.
        }
    }

    void SubmissionFailed() noexcept {
        if (bound_ || emitted_.exchange(true)) return;
        try {
            Record record = record_;
            record.event = "submission_failed";
            record.event_ns = hooks_.now();
            record.clock_valid = record.submit_ns && record.event_ns &&
                                 record.event_ns >= record.submit_ns;
            record.relay_fallback = fallback_.load();
            hooks_.emit(record);
        } catch (...) {
        }
    }

   private:
    void EmitIfSlow(const Record& record) {
        if (record.timed_out || record.error_code.value_or(0) != 0 ||
            !record.clock_valid ||
            record.event_ns - record.submit_ns >= config_.slow_ns)
            hooks_.emit(record);
    }

    Record record_;
    Config config_;
    Hooks hooks_;
    bool bound_ = false;
    std::atomic<bool> fallback_{false};
    std::atomic<bool> publishing_{false};
    std::atomic<bool> published_{false};
    std::atomic<bool> emitted_{false};
    // These scalars have one publisher. The release/acquire on published_
    // makes them visible to the emitting thread.
    int error_ = 0;
    int terminal_ = -1;
    bool timed_out_ = false;
    uint64_t published_ns_ = 0;
    std::optional<MemcpyPhases> local_memcpy_;
};

inline EmissionScope::EmissionScope() noexcept : previous_(deferred_emission) {
    deferred_emission = this;
}

inline EmissionScope::~EmissionScope() noexcept {
    deferred_emission = previous_;
    for (const auto& state : pending_) state->EmitPublished();
}

inline thread_local std::shared_ptr<State> current;

class Scope {
   public:
    Scope(bool memory, bool read, int intent,
          const Config& config = GetConfig(), Hooks hooks = {}) noexcept
        : previous_(current) {
        current.reset();
        if (!memory || !config.enabled) return;
        try {
            Record record;
            if (previous_) {
                record = previous_->submission();
                record.parent_task_id = record.task_id;
                record.transfers.clear();
                record.bytes = record.slice_count = 0;
                record.path = "UNKNOWN";
                record.te_batch_id.reset();
            } else {
                record.pid = getpid();
                record.submit_tid = syscall(SYS_gettid);
                if (batch_get_call_id) {
                    record.api = "BatchGet";
                    record.api_call_id = batch_get_call_id;
                }
                // Capture this submitting thread's batch-put scope once.
                if (const auto* batch = batch_put_trace::current) {
                    record.api = batch->record.api ==
                                         batch_put_trace::Api::kRealBatchPutFrom
                                     ? "batch_put_from"
                                     : "BatchPut";
                    record.batch_put_id = batch->record.batch_id;
                    record.parent_batch_put_id = batch->record.parent_batch_id;
                    record.api_call_id = record.batch_put_id;
                }
            }
            record.task_id = next_id.fetch_add(1, std::memory_order_relaxed);
            record.context_tid = syscall(SYS_gettid);
            record.submit_ns = hooks.now();
            record.op = read ? "READ" : "WRITE";
            record.intent = intent;
            own_ = std::make_shared<State>(std::move(record), config, hooks);
            current = own_;
        } catch (...) {
        }
    }

    // A relay worker receives an owned copy of the submission context. It does
    // not inspect batch-put TLS or retain a pointer to the submitting scope.
    explicit Scope(const std::shared_ptr<State>& parent,
                   const Config& config = GetConfig(),
                   Hooks hooks = {}) noexcept
        : previous_(current) {
        current.reset();
        if (!parent) return;
        try {
            Record record = parent->submission();
            record.parent_task_id = record.task_id;
            record.task_id = next_id.fetch_add(1, std::memory_order_relaxed);
            record.context_tid = syscall(SYS_gettid);
            record.submit_ns = hooks.now();
            record.path = "TRANSFER_ENGINE";
            record.te_batch_id.reset();
            own_ = std::make_shared<State>(std::move(record), config, hooks);
            current = own_;
        } catch (...) {
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
        current = previous_;
        if (own_) own_->SubmissionFailed();
    }

    void AddTransfer(const std::string& local, const std::string& remote,
                     uint64_t bytes, uint64_t slices) noexcept {
        if (!own_) return;
        try {
            auto& record = own_->submission();
            const bool read = std::string_view(record.op) == "READ";
            const auto& source = read ? remote : local;
            const auto& destination = read ? local : remote;
            if (bytes > UINT64_MAX - record.bytes ||
                slices > UINT64_MAX - record.slice_count) {
                record.metadata_valid = false;
                return;
            }
            record.bytes += bytes;
            record.slice_count += slices;
            for (auto& transfer : record.transfers) {
                if (transfer.source_endpoint == source &&
                    transfer.destination_endpoint == destination) {
                    transfer.bytes += bytes;
                    transfer.slice_count += slices;
                    return;
                }
            }
            record.transfers.push_back({source, destination, bytes, slices});
        } catch (...) {
            own_->submission().metadata_valid = false;
        }
    }

   private:
    std::shared_ptr<State> previous_;
    std::shared_ptr<State> own_;
};

inline void SetPath(const char* path) noexcept {
    if (current) current->submission().path = path;
}
inline void SetBatch(uint64_t batch) noexcept {
    if (current) current->submission().te_batch_id = batch;
}

}  // namespace mooncake::transfer_trace
