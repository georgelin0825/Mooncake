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

#include "device_segment.h"

#include <cstdlib>
#include <optional>

#include <gtest/gtest.h>

namespace mooncake {
namespace {

TEST(DeviceSegmentConfigTest, ReadsTheEnvironment) {
    unsetenv("MC_STORE_SEGMENT_DEVICE");
    auto config = DeviceSegmentConfig::FromEnvironment();
    EXPECT_FALSE(config.device);
    EXPECT_FALSE(config.invalid);

    setenv("MC_STORE_SEGMENT_DEVICE", " 3 ", 1);
    config = DeviceSegmentConfig::FromEnvironment();
    EXPECT_EQ(config.device, std::optional<int32_t>(3));
    EXPECT_FALSE(config.invalid);

    setenv("MC_STORE_SEGMENT_DEVICE", "", 1);
    EXPECT_FALSE(DeviceSegmentConfig::FromEnvironment().device);

    for (const char* value : {"-1", "gpu3", "1,2", "0x"}) {
        setenv("MC_STORE_SEGMENT_DEVICE", value, 1);
        config = DeviceSegmentConfig::FromEnvironment();
        EXPECT_TRUE(config.invalid) << value;
        EXPECT_FALSE(config.device) << value;
    }
    unsetenv("MC_STORE_SEGMENT_DEVICE");
}

TEST(DeviceSegmentTest, NeedsADeviceThatExists) {
    // Either no accelerator at all, or none with this ordinal.
    EXPECT_EQ(AllocateStoreDeviceSegment(1 << 20, 1 << 20), nullptr);
    EXPECT_EQ(AllocateStoreDeviceSegment(1 << 20, -1), nullptr);
    FreeStoreDeviceSegment(nullptr);
}

}  // namespace
}  // namespace mooncake
