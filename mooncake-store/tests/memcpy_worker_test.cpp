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

// The local copy path: how many threads copy, and (with an accelerator)
// when a task's copies count as done.

#include <cstdlib>

#include <gtest/gtest.h>

#include "transfer_task.h"

namespace mooncake {
namespace {

TEST(MemcpyWorkerCountTest, ReadsTheEnvironment) {
    unsetenv("MC_STORE_MEMCPY_WORKERS");
    EXPECT_EQ(MemcpyWorkerCount(1), 1);
    EXPECT_EQ(MemcpyWorkerCount(2), 2);
    setenv("MC_STORE_MEMCPY_WORKERS", " 4 ", 1);
    EXPECT_EQ(MemcpyWorkerCount(1), 4);
    setenv("MC_STORE_MEMCPY_WORKERS", "16", 1);
    EXPECT_EQ(MemcpyWorkerCount(1), 16);
    // Anything else keeps the default.
    for (const char* bad : {"0", "17", "-1", "two", "2x", " "}) {
        setenv("MC_STORE_MEMCPY_WORKERS", bad, 1);
        EXPECT_EQ(MemcpyWorkerCount(3), 3) << bad;
    }
    unsetenv("MC_STORE_MEMCPY_WORKERS");
}

}  // namespace
}  // namespace mooncake
