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

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mooncake {
namespace device {

// The calls a thread's copy streams need from a device runtime. Handles are
// the runtime's own (hipStream_t, ...), passed around as void*.
class CopyStreamRuntime {
   public:
    virtual ~CopyStreamRuntime() = default;
    // A stream on the current device (`device`) that does not synchronize
    // with the null stream; nullptr when none can be made.
    virtual void* CreateStream(int32_t device) = 0;
    // An event on the current device (`device`), without timing; nullptr
    // when none can be made.
    virtual void* CreateEvent(int32_t device) = 0;
    // Makes `stream` wait for what is queued on the null stream of the
    // current device so far, through `event` recorded there. Work queued on
    // the null stream later does not hold up `stream`.
    virtual bool WaitForNullStream(void* stream, void* event) = 0;
    // Waits for everything queued on `stream`.
    virtual bool Synchronize(void* stream) = 0;
    virtual void DestroyStream(void* stream) = 0;
    virtual void DestroyEvent(void* event) = 0;
    // False once the process has begun to exit, when the runtime may already
    // be torn down: what is left is then not destroyed.
    virtual bool Alive() const = 0;
};

// The copy streams of one thread, one per device, made on first use and
// destroyed with their owner: a thread_local owner destroys them when its
// thread exits, so threads that come and go (the copy workers of every
// client) do not leave streams behind.
//
// A copy stream does not synchronize with the null stream, yet a buffer the
// caller filled with a kernel on the null stream must not be copied before
// that kernel is done, as a copy on the null stream (hipMemcpy) would not
// be. So before a copy, the stream waits for what the null stream of the
// device has queued so far, through an event kept with the stream; the
// stream keeps not waiting for later work on the null stream.
class ThreadCopyStreams {
   public:
    explicit ThreadCopyStreams(CopyStreamRuntime& runtime)
        : runtime_(runtime) {}
    ~ThreadCopyStreams() {
        if (!runtime_.Alive()) return;
        for (auto& [device, entry] : entries_) {
            if (entry.stream) runtime_.DestroyStream(entry.stream);
            if (entry.event) runtime_.DestroyEvent(entry.event);
        }
    }
    ThreadCopyStreams(const ThreadCopyStreams&) = delete;
    ThreadCopyStreams& operator=(const ThreadCopyStreams&) = delete;

    // The stream of `device`; nullptr when it cannot be made, which is not
    // tried again.
    void* Stream(int32_t device) { return entry(device).stream; }

    // For a copy that is waited for right away: the stream of `device`,
    // made to wait for the null stream's work so far. Nullptr when either
    // fails: the caller then copies on the null stream itself.
    void* OrderedStream(int32_t device) {
        Entry& e = entry(device);
        if (!e.stream) return nullptr;
        if (!e.event) e.event = runtime_.CreateEvent(device);
        if (!e.event || !runtime_.WaitForNullStream(e.stream, e.event))
            return nullptr;
        return e.stream;
    }

    // For a copy queued without waiting for it: the stream of `device`,
    // pending from now on, before the copy is queued, so that
    // SynchronizePending() waits for whatever of a failed one started. The
    // first copy of a device since SynchronizePending() orders the stream
    // after the null stream, as OrderedStream() does; the copies of one
    // task then need it no more.
    void* PendingStream(int32_t device) {
        if (std::find(pending_.begin(), pending_.end(), device) !=
            pending_.end())
            return entry(device).stream;
        void* stream = OrderedStream(device);
        if (stream) pending_.push_back(device);
        return stream;
    }

    // Waits for every pending stream, once each, and forgets them.
    bool SynchronizePending() {
        bool ok = true;
        for (const int32_t device : pending_) {
            if (!runtime_.Synchronize(entries_[device].stream)) ok = false;
        }
        pending_.clear();
        return ok;
    }

   private:
    struct Entry {
        void* stream = nullptr;
        // Recorded on the null stream for the stream to wait on.
        void* event = nullptr;
    };

    Entry& entry(int32_t device) {
        auto [it, inserted] = entries_.try_emplace(device);
        if (inserted) it->second.stream = runtime_.CreateStream(device);
        return it->second;
    }

    CopyStreamRuntime& runtime_;
    std::unordered_map<int32_t, Entry> entries_;
    // Devices whose stream has copies queued since SynchronizePending().
    std::vector<int32_t> pending_;
};

}  // namespace device
}  // namespace mooncake
