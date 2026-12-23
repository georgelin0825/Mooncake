#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace mooncake::store::device_relay_detail {

// Strict unsigned decimal period. Unset, empty, zero or invalid is off.
inline uint64_t RelayTraceSamplePeriod(const char* value) {
    if (value == nullptr || value[0] == '\0') return 0;
    const char* end = value + std::strlen(value);
    uint64_t period = 0;
    const auto result = std::from_chars(value, end, period);
    return result.ec == std::errc{} && result.ptr == end ? period : 0;
}

// Shared by owner request and owner copy tracing. Read once and keep the
// period stable for the process lifetime.
inline uint64_t RelayTraceSamplePeriodFromEnvironment() {
    static const uint64_t period =
        RelayTraceSamplePeriod(std::getenv("MC_RELAY_TRACE_SAMPLE"));
    return period;
}

// FNV-1a over requester and eight little-endian sequence bytes, followed
// by the splitmix64 finalizer. A digest is not a unique request identity.
inline uint64_t RelayTraceSampleKey(const std::string& requester,
                                    uint64_t sequence) {
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : requester) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    for (int i = 0; i < 8; ++i) {
        hash ^= (sequence >> (8 * i)) & 0xff;
        hash *= 1099511628211ull;
    }
    hash ^= hash >> 30;
    hash *= 0xbf58476d1ce4e5b9ull;
    hash ^= hash >> 27;
    hash *= 0x94d049bb133111ebull;
    hash ^= hash >> 31;
    return hash;
}

inline bool RelayTraceSampled(uint64_t key, uint64_t period) {
    return period != 0 && key % period == 0;
}

inline bool RelayTraceOwnerPath(const char* path) {
    return path != nullptr && (std::strcmp(path, "onehop") == 0 ||
                               std::strcmp(path, "owner-slot") == 0);
}

}  // namespace mooncake::store::device_relay_detail
