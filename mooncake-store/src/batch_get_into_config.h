#pragma once

#include <glog/logging.h>

#include <cstdlib>

#include "bool_parser.h"

namespace mooncake {

struct BatchGetIntoConfig {
    bool group_by_target = false;

    static BatchGetIntoConfig FromEnvironment() {
        BatchGetIntoConfig config;
        const char* value =
            std::getenv("MC_STORE_BATCH_GET_INTO_GROUP_BY_TARGET");
        if (value == nullptr) return config;
        const auto parsed = TryParseBool(value);
        if (!parsed.has_value()) {
            LOG(WARNING)
                << "Invalid MC_STORE_BATCH_GET_INTO_GROUP_BY_TARGET value, "
                   "using false";
            return config;
        }
        config.group_by_target = *parsed;
        return config;
    }
};

inline const BatchGetIntoConfig& GetBatchGetIntoConfig() {
    // Process-wide startup option. Applications must set it before the first
    // batch_get_into call.
    static const BatchGetIntoConfig config =
        BatchGetIntoConfig::FromEnvironment();
    return config;
}

}  // namespace mooncake
