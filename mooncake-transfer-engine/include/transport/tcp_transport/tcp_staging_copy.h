// Copyright 2026 KVCache.AI
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace mooncake::tcp_detail {

// The runtime is separate so lifetime and error paths can be tested on a CPU.
// Streams and events belong to the device selected when they are created.
class StagingCopyRuntime {
   public:
    virtual ~StagingCopyRuntime() = default;
    virtual bool SelectDevice(int device) = 0;
    virtual void* AllocatePinned(size_t bytes) = 0;
    virtual void FreePinned(void* buffer) = 0;
    virtual void* CreateNonBlockingStream() = 0;
    virtual void* CreateUntimedEvent() = 0;
    virtual bool RecordNullStreamEvent(void* event) = 0;
    virtual bool WaitEvent(void* stream, void* event) = 0;
    virtual bool CopyAsync(void* dst, const void* src, size_t bytes,
                           void* stream) = 0;
    virtual bool Synchronize(void* stream) = 0;
    virtual void DestroyEvent(void* event) = 0;
    virtual void DestroyStream(void* stream) = 0;
    virtual bool Alive() const = 0;
};

enum class StagingCopyResult {
    Completed,
    SafeFailure,
    // A copy may still reference both buffers. Do not publish terminal status,
    // reuse either buffer, or destroy the resources before it has been drained.
    Unsettled,
};

// One owner per TCP session. The session serializes its body callbacks and
// calls Copy to completion before reusing the pinned buffer for socket I/O.
// A persistent server session may encounter more than one GPU over its life.
class StagingCopy {
   public:
    explicit StagingCopy(StagingCopyRuntime& runtime) : runtime_(runtime) {}
    StagingCopy(const StagingCopy&) = delete;
    StagingCopy& operator=(const StagingCopy&) = delete;
    ~StagingCopy() {
        if (!runtime_.Alive() || unsettled_) return;
        for (auto& [device, entry] : entries_) {
            // If context selection fails, retaining those handles is safer than
            // trying to destroy resources in a different device context.
            if (!runtime_.SelectDevice(device)) continue;
            if (entry.stream) runtime_.DestroyStream(entry.stream);
            if (entry.event) runtime_.DestroyEvent(entry.event);
        }
        if (buffer_) runtime_.FreePinned(buffer_);
    }

    char* Ensure(size_t bytes, int device) {
        if (unsettled_ || !runtime_.SelectDevice(device)) return nullptr;
        if (bytes <= capacity_) return static_cast<char*>(buffer_);
        void* next = runtime_.AllocatePinned(bytes);
        if (!next) return nullptr;
        if (buffer_) runtime_.FreePinned(buffer_);
        buffer_ = next;
        capacity_ = bytes;
        return static_cast<char*>(buffer_);
    }

    StagingCopyResult Copy(void* dst, const void* src, size_t bytes,
                           int device) {
        if (unsettled_) return StagingCopyResult::Unsettled;
        if (bytes == 0) return StagingCopyResult::Completed;
        if (!runtime_.SelectDevice(device))
            return StagingCopyResult::SafeFailure;
        auto& entry = entries_[device];
        if (!entry.stream) entry.stream = runtime_.CreateNonBlockingStream();
        if (!entry.stream) return StagingCopyResult::SafeFailure;
        if (!entry.event) entry.event = runtime_.CreateUntimedEvent();
        if (!entry.event) return StagingCopyResult::SafeFailure;
        // Preserve the existing copy's dependence on work already queued on the
        // null stream, without coupling this stream to later null-stream work.
        if (!runtime_.RecordNullStreamEvent(entry.event) ||
            !runtime_.WaitEvent(entry.stream, entry.event))
            return StagingCopyResult::SafeFailure;
        const bool copied = runtime_.CopyAsync(dst, src, bytes, entry.stream);
        // Even a failed enqueue may have posted work. Always attempt to drain.
        const bool drained = runtime_.Synchronize(entry.stream);
        if (!drained) {
            unsettled_ = true;
            return StagingCopyResult::Unsettled;
        }
        return copied ? StagingCopyResult::Completed
                      : StagingCopyResult::SafeFailure;
    }

    bool unsettled() const { return unsettled_; }
    size_t capacity() const { return capacity_; }

   private:
    struct Entry {
        void* stream = nullptr;
        void* event = nullptr;
    };
    StagingCopyRuntime& runtime_;
    std::unordered_map<int, Entry> entries_;
    void* buffer_ = nullptr;
    size_t capacity_ = 0;
    bool unsettled_ = false;
};

}  // namespace mooncake::tcp_detail
