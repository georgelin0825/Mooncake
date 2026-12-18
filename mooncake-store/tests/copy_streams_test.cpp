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

// The per-thread copy streams of a device runtime, driven by a runtime that
// only records what it is asked to do.

#include "device/copy_streams.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace mooncake::device {
namespace {

class FakeRuntime final : public CopyStreamRuntime {
   public:
    void* CreateStream(int32_t device) override {
        std::lock_guard<std::mutex> lock(mutex_);
        log.push_back("stream " + std::to_string(device));
        if (fail_streams) return nullptr;
        return reinterpret_cast<void*>(++next_);
    }
    void* CreateEvent(int32_t device) override {
        std::lock_guard<std::mutex> lock(mutex_);
        log.push_back("event " + std::to_string(device));
        return reinterpret_cast<void*>(++next_);
    }
    bool WaitForNullStream(void* stream, void* event) override {
        std::lock_guard<std::mutex> lock(mutex_);
        log.push_back("wait " + name(stream) + " " + name(event));
        return !fail_waits;
    }
    bool Synchronize(void* stream) override {
        std::lock_guard<std::mutex> lock(mutex_);
        log.push_back("sync " + name(stream));
        return true;
    }
    void DestroyStream(void* stream) override {
        std::lock_guard<std::mutex> lock(mutex_);
        log.push_back("destroy " + name(stream));
    }
    void DestroyEvent(void* event) override {
        std::lock_guard<std::mutex> lock(mutex_);
        log.push_back("destroy event " + name(event));
    }
    bool Alive() const override { return alive; }

    static std::string name(void* handle) {
        return std::to_string(reinterpret_cast<uintptr_t>(handle));
    }
    std::vector<std::string> take() {
        std::lock_guard<std::mutex> lock(mutex_);
        return std::exchange(log, {});
    }

    std::vector<std::string> log;
    std::atomic<bool> alive{true};
    bool fail_streams = false;
    bool fail_waits = false;

   private:
    std::mutex mutex_;
    uintptr_t next_ = 0;
};

using Log = std::vector<std::string>;

TEST(ThreadCopyStreamsTest, OneStreamPerDeviceMadeOnFirstUse) {
    FakeRuntime runtime;
    ThreadCopyStreams streams(runtime);
    void* first = streams.Stream(0);
    EXPECT_EQ(streams.Stream(0), first);
    EXPECT_NE(streams.Stream(1), first);
    EXPECT_EQ(runtime.take(), (Log{"stream 0", "stream 1"}));
}

TEST(ThreadCopyStreamsTest, StreamsGoWithTheirThread) {
    FakeRuntime runtime;
    std::thread worker([&runtime] {
        thread_local ThreadCopyStreams streams(runtime);
        streams.Stream(0);
        streams.Stream(3);
    });
    worker.join();
    Log log = runtime.take();
    std::sort(log.begin(), log.end());
    EXPECT_EQ(log, (Log{"destroy 1", "destroy 2", "stream 0", "stream 3"}));
}

TEST(ThreadCopyStreamsTest, NothingIsDestroyedOnceTheRuntimeIsGone) {
    FakeRuntime runtime;
    {
        ThreadCopyStreams streams(runtime);
        streams.Stream(0);
        runtime.alive = false;
    }
    EXPECT_EQ(runtime.take(), (Log{"stream 0"}));
}

TEST(ThreadCopyStreamsTest, PendingStreamsAreWaitedForOnceEach) {
    FakeRuntime runtime;
    ThreadCopyStreams streams(runtime);
    void* zero = streams.PendingStream(0);
    EXPECT_EQ(streams.PendingStream(0), zero);
    void* one = streams.PendingStream(1);
    runtime.take();
    EXPECT_TRUE(streams.SynchronizePending());
    EXPECT_EQ(runtime.take(), (Log{"sync " + FakeRuntime::name(zero),
                                   "sync " + FakeRuntime::name(one)}));
    // Nothing pending any more.
    EXPECT_TRUE(streams.SynchronizePending());
    EXPECT_TRUE(runtime.take().empty());
}

// A buffer filled by a kernel on the null stream is copied only after it:
// every copy waited for at once first waits for the null stream's work.
TEST(ThreadCopyStreamsTest, EveryCopyWaitsForTheNullStreamFirst) {
    FakeRuntime runtime;
    ThreadCopyStreams streams(runtime);
    void* stream = streams.OrderedStream(0);
    EXPECT_EQ(streams.OrderedStream(0), stream);
    EXPECT_EQ(runtime.take(),
              (Log{"stream 0", "event 0", "wait 1 2", "wait 1 2"}));
}

// The copies of one task are ordered once, by its first copy of a device.
TEST(ThreadCopyStreamsTest, QueuedCopiesOfATaskWaitOnce) {
    FakeRuntime runtime;
    ThreadCopyStreams streams(runtime);
    void* stream = streams.PendingStream(0);
    EXPECT_EQ(streams.PendingStream(0), stream);
    EXPECT_EQ(streams.PendingStream(0), stream);
    void* other = streams.PendingStream(1);
    EXPECT_EQ(runtime.take(), (Log{"stream 0", "event 0", "wait 1 2",
                                   "stream 1", "event 1", "wait 3 4"}));
    EXPECT_TRUE(streams.SynchronizePending());
    EXPECT_EQ(runtime.take(), (Log{"sync 1", "sync 3"}));
    // The next task orders it again.
    EXPECT_EQ(streams.PendingStream(0), stream);
    EXPECT_EQ(runtime.take(), (Log{"wait 1 2"}));
    (void)other;
}

// A stream that cannot be ordered is not used: the caller copies on the null
// stream instead.
TEST(ThreadCopyStreamsTest, AStreamThatCannotWaitIsNotUsed) {
    FakeRuntime runtime;
    runtime.fail_waits = true;
    ThreadCopyStreams streams(runtime);
    EXPECT_EQ(streams.OrderedStream(0), nullptr);
    EXPECT_EQ(streams.PendingStream(0), nullptr);
    runtime.take();
    EXPECT_TRUE(streams.SynchronizePending());
    EXPECT_TRUE(runtime.take().empty());
}

TEST(ThreadCopyStreamsTest, EventsGoWithTheirThread) {
    FakeRuntime runtime;
    std::thread worker([&runtime] {
        thread_local ThreadCopyStreams streams(runtime);
        streams.OrderedStream(2);
    });
    worker.join();
    Log log = runtime.take();
    std::sort(log.begin(), log.end());
    EXPECT_EQ(log, (Log{"destroy 1", "destroy event 2", "event 2", "stream 2",
                        "wait 1 2"}));
}

TEST(ThreadCopyStreamsTest, AStreamThatCannotBeMadeIsNotTriedAgain) {
    FakeRuntime runtime;
    runtime.fail_streams = true;
    {
        ThreadCopyStreams streams(runtime);
        EXPECT_EQ(streams.Stream(0), nullptr);
        EXPECT_EQ(streams.PendingStream(0), nullptr);
        EXPECT_TRUE(streams.SynchronizePending());
    }
    EXPECT_EQ(runtime.take(), (Log{"stream 0"}));
}

}  // namespace
}  // namespace mooncake::device
