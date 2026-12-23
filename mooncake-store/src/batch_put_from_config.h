#pragma once

#include <glog/logging.h>

#include <cstdlib>

#include "bool_parser.h"

namespace mooncake {

struct BatchPutFromConfig {
    bool group_by_target = false;

    static BatchPutFromConfig FromEnvironment() {
        BatchPutFromConfig config;
        const char* value =
            std::getenv("MC_STORE_BATCH_PUT_FROM_GROUP_BY_TARGET");
        if (value == nullptr) return config;
        const auto parsed = TryParseBool(value);
        if (!parsed.has_value()) {
            LOG(WARNING)
                << "Invalid MC_STORE_BATCH_PUT_FROM_GROUP_BY_TARGET value, "
                   "using false";
            return config;
        }
        config.group_by_target = *parsed;
        return config;
    }
};

inline const BatchPutFromConfig& GetBatchPutFromConfig() {
    // Process-wide startup option. Applications must set it before the first
    // batch_put_from call.
    static const BatchPutFromConfig config =
        BatchPutFromConfig::FromEnvironment();
    return config;
}

}  // namespace mooncake
