#include "registered_pinned_memory_config.h"

#include <glog/logging.h>

#include <cstdlib>
#include <limits>
#include <optional>

#include "ascii_string.h"
#include "environ.h"
#include "environment_variables.h"
#include "integer_parser.h"

namespace mooncake {

RegisteredPinnedMemoryConfig RegisteredPinnedMemoryConfig::FromEnvironment() {
    RegisteredPinnedMemoryConfig config;
    using Variables = RegisteredPinnedMemoryEnvironmentVariables;

    const auto raw_value =
        Environ::Read(Variables::MC_STORE_PIN_MEMORY_MAX_BYTES);
    if (!raw_value.has_value() || raw_value->empty()) {
#if defined(USE_HIP) && !defined(USE_CUDA)
        // A Store owner serving the device relay copies every relayed byte
        // between a staging slot and its DRAM segment; from pageable memory
        // those copies stay at a few GB/s in total. With the relay on and no
        // explicit limit, HIP builds pin Store segments without a limit;
        // MC_STORE_PIN_MEMORY_MAX_BYTES (0 to disable) still decides when set.
        const char* relay_mb = std::getenv("MC_STORE_DEVICE_RELAY_SIZE_MB");
        const auto relay = relay_mb ? TryParseInteger<uint64_t>(
                                          TrimAsciiWhitespace(relay_mb))
                                    : std::nullopt;
        if (relay.has_value() && *relay > 0) {
            config.max_bytes = std::numeric_limits<uint64_t>::max();
            LOG(INFO) << "MC_STORE_PIN_MEMORY_MAX_BYTES unset with the device "
                         "relay on: pinning Store segments without a limit";
        }
#endif
        return config;
    }

    const auto limit =
        TryParseInteger<uint64_t>(TrimAsciiWhitespace(*raw_value));
    if (!limit.has_value()) {
        LOG(WARNING) << "Invalid MC_STORE_PIN_MEMORY_MAX_BYTES='" << *raw_value
                     << "', disabling Store segment pinning";
        return config;
    }

    config.max_bytes = *limit;
    return config;
}

}  // namespace mooncake
