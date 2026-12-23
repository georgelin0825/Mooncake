// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

// MC_HIP_MAPPING_TRACE=N: HipTransport logs at most N events about its
// remote mappings: a mapping opened (or failing to open), a device granted
// access to one (or failing), and a mapping replaced because its peer
// published a new handle. Cache hits log nothing. These lines are written
// after the remap lock is released (existing error and global trace logs
// of the open and grant paths are not moved). Unset, empty, 0 or not a
// whole number turns it off. What is logged is what this process asked HIP
// for: the device current at import and the devices granted access say
// nothing about the physical route the copies take.
namespace mooncake::hip_mapping_trace {

inline uint64_t ParseLimit(const char* value) {
    if (value == nullptr || value[0] == '\0') return 0;
    uint64_t limit = 0;
    const char* end = value + std::strlen(value);
    const auto [ptr, ec] = std::from_chars(value, end, limit);
    if (ec != std::errc() || ptr != end) return 0;
    return limit;
}

// FNV-1a 64 of the published handle string: a short local digest that
// changes whenever the peer re-registers. Two handles can share a digest; it
// is not an identity.
inline uint64_t Digest(const std::string& text) {
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : text) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    return hash;
}

enum class Event { kOpen, kGrant, kReplace };

inline const char* EventName(Event event) {
    switch (event) {
        case Event::kOpen:
            return "open";
        case Event::kGrant:
            return "grant";
        case Event::kReplace:
            return "replace";
    }
    return "?";
}

struct Record {
    Event event = Event::kOpen;
    int rc = 0;  // 0 on success
    uint64_t target_id = 0;
    uint64_t remote_addr = 0;
    uint64_t length = 0;
    const char* kind = "-";
    uint32_t chunks = 0;
    uint64_t generation = 0;      // Digest of the handle now in use
    uint64_t old_generation = 0;  // kReplace: the handle replaced
    int local_device = -1;        // device the caller asked for
    int current_device = -1;      // hipGetDevice() then; -1 unknown
    const void* mapped_base = nullptr;
    uint64_t mask_before = 0;
    uint64_t mask_after = 0;
    bool all_before = false;
    bool all_after = false;
    double open_ms = 0;  // kOpen only
    // kOpen success only, queried after the remap lock is released: what HIP
    // reports for the mapped base. *_rc is the hipError_t (0 success); -1
    // means not queried.
    int query_prior_error = -1;  // Nonzero HIP last-error skips all queries.
    int attr_rc = -1;
    int attr_type = -1;    // hipPointerAttribute_t::type
    int attr_device = -1;  // hipPointerAttribute_t::device
};

inline std::string Format(const Record& r) {
    char line[1024];
    std::snprintf(
        line, sizeof(line),
        "HipTransport mapping trace: event=%s rc=%d target=%llu "
        "remote=0x%llx+%llu kind=%s chunks=%u gen=%016llx old_gen=%016llx "
        "local_device=%d current_device=%d device_match=%s base=%p "
        "mask=0x%llx->0x%llx all=%d->%d open_ms=%.3f query_prior_error=%d "
        "attr_rc=%d attr_type=%d attr_device=%d",
        EventName(r.event), r.rc, (unsigned long long)r.target_id,
        (unsigned long long)r.remote_addr, (unsigned long long)r.length,
        r.kind ? r.kind : "-", r.chunks, (unsigned long long)r.generation,
        (unsigned long long)r.old_generation, r.local_device,
        r.current_device,
        r.current_device < 0                   ? "unknown"
        : r.current_device == r.local_device ? "yes"
                                               : "no",
        r.mapped_base, (unsigned long long)r.mask_before,
        (unsigned long long)r.mask_after, r.all_before ? 1 : 0,
        r.all_after ? 1 : 0, r.open_ms, r.query_prior_error, r.attr_rc,
        r.attr_type, r.attr_device);
    return line;
}

// The records one cache miss can produce (replace, open, grant), held
// without allocating so that recording never throws under the remap lock.
class Records {
   public:
    void push(const Record& record) noexcept {
        if (size_ < records_.size()) records_[size_++] = record;
    }
    size_t size() const noexcept { return size_; }
    const Record* begin() const noexcept { return records_.data(); }
    Record* begin() noexcept { return records_.data(); }
    Record* end() noexcept { return records_.data() + size_; }
    const Record* end() const noexcept { return records_.data() + size_; }

   private:
    std::array<Record, 3> records_{};
    size_t size_ = 0;
};

// Admits at most `limit` events; counts the rest. Once the budget is spent,
// HasBudget() turns false and callers stop building records: a miss then
// costs one atomic increment (CountUntraced), not the record.
class Limiter {
   public:
    enum class Verdict { kEmit, kFirstDrop, kDrop };

    explicit Limiter(uint64_t limit) : limit_(limit) {}
    bool enabled() const { return limit_ > 0; }
    uint64_t limit() const { return limit_; }
    // Racy by design: a few misses that start together may still build
    // records after the last line; Admit() keeps the line count exact.
    bool HasBudget() const {
        return seen_.load(std::memory_order_relaxed) < limit_;
    }
    void CountUntraced() {
        untraced_.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t untraced() const {
        return untraced_.load(std::memory_order_relaxed);
    }

    Verdict Admit() {
        const uint64_t seen = seen_.fetch_add(1, std::memory_order_relaxed);
        if (seen < limit_) return Verdict::kEmit;
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return seen == limit_ ? Verdict::kFirstDrop : Verdict::kDrop;
    }
    uint64_t dropped() const {
        return dropped_.load(std::memory_order_relaxed);
    }

   private:
    const uint64_t limit_;
    std::atomic<uint64_t> seen_{0};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<uint64_t> untraced_{0};
};

}  // namespace mooncake::hip_mapping_trace
