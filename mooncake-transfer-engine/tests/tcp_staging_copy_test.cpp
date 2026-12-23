// Copyright 2026 KVCache.AI
// SPDX-License-Identifier: Apache-2.0
#undef NDEBUG
#include "transport/tcp_transport/tcp_staging_copy.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
using namespace mooncake::tcp_detail;

struct FakeRuntime final : StagingCopyRuntime {
    std::vector<std::string> calls;
    std::string fail;
    std::string second_fail;
    bool alive = true;
    int device = -1;
    uintptr_t next = 1;
    std::unordered_map<void*, int> owners;
    std::vector<void*> allocations;
    ~FakeRuntime() {
        for (void* ptr : allocations) std::free(ptr);
    }
    bool call(const std::string& name) {
        calls.push_back(name);
        return name != fail && name != second_fail;
    }
    bool SelectDevice(int value) override {
        if (!call("select" + std::to_string(value))) return false;
        device = value;
        return true;
    }
    void* AllocatePinned(size_t bytes) override {
        if (!call("allocate")) return nullptr;
        void* p = std::malloc(bytes);
        allocations.push_back(p);
        return p;
    }
    void FreePinned(void* p) override {
        call("free");
        auto it = std::find(allocations.begin(), allocations.end(), p);
        assert(it != allocations.end());
        allocations.erase(it);
        std::free(p);
    }
    void* make(const char* name) {
        if (!call(name)) return nullptr;
        void* p = reinterpret_cast<void*>(next++);
        owners[p] = device;
        return p;
    }
    void* CreateNonBlockingStream() override {
        return make("stream_nonblocking");
    }
    void* CreateUntimedEvent() override { return make("event_untimed"); }
    bool RecordNullStreamEvent(void* event) override {
        assert(owners.at(event) == device);
        return call("record_null");
    }
    bool WaitEvent(void* stream, void* event) override {
        assert(owners.at(stream) == device && owners.at(event) == device);
        return call("wait_event");
    }
    bool CopyAsync(void*, const void*, size_t, void* stream) override {
        assert(owners.at(stream) == device);
        return call("copy_async");
    }
    bool Synchronize(void* stream) override {
        assert(owners.at(stream) == device);
        return call("synchronize");
    }
    void DestroyEvent(void* p) override {
        assert(owners.at(p) == device);
        call("destroy_event");
        owners.erase(p);
    }
    void DestroyStream(void* p) override {
        assert(owners.at(p) == device);
        call("destroy_stream");
        owners.erase(p);
    }
    bool Alive() const override { return alive; }
    size_t count(const std::string& c) const {
        return std::count(calls.begin(), calls.end(), c);
    }
};
int main() {
    size_t checks = 0;
    {
        FakeRuntime r;
        {
            StagingCopy copy(r);
        }
        assert(r.calls.empty());
        ++checks;
    }
    {
        FakeRuntime r;
        {
            StagingCopy copy(r);
            auto* first = copy.Ensure(65536, 0);
            assert(first && copy.capacity() == 65536);
            assert(copy.Ensure(65536, 0) == first);
            assert(copy.Ensure(32768, 1) == first);
            assert(r.count("allocate") == 1);
            assert(copy.Copy(first, first, 65536, 0) ==
                   StagingCopyResult::Completed);
            const std::vector<std::string> tail(r.calls.end() - 6,
                                                r.calls.end());
            assert((tail == std::vector<std::string>{
                                "stream_nonblocking", "event_untimed",
                                "record_null", "wait_event", "copy_async",
                                "synchronize"}));
            assert(copy.Copy(first, first, 1, 0) ==
                   StagingCopyResult::Completed);
            assert(r.count("stream_nonblocking") == 1);
            assert(r.count("record_null") == 2);
            assert(copy.Copy(first, first, 1, 1) ==
                   StagingCopyResult::Completed);
            assert(r.count("stream_nonblocking") == 2);
            assert(copy.Ensure(131072, 1));
            assert(r.count("allocate") == 2 && r.count("free") == 1);
            checks += 10;
        }
        assert(r.owners.empty() && r.allocations.empty());
        ++checks;
    }
    for (const std::string failure :
         {"select0", "stream_nonblocking", "event_untimed", "record_null",
          "wait_event"}) {
        FakeRuntime r;
        r.fail = failure;
        {
            StagingCopy copy(r);
            assert(copy.Copy(nullptr, nullptr, 1, 0) ==
                   StagingCopyResult::SafeFailure);
            assert(r.count("copy_async") == 0);
            assert(!copy.unsettled());
        }
        assert(r.owners.empty());
        checks += 4;
    }
    {
        FakeRuntime r;
        r.fail = "allocate";
        StagingCopy copy(r);
        assert(!copy.Ensure(65536, 0));
        assert(copy.capacity() == 0);
        checks += 2;
    }
    {
        FakeRuntime r;
        StagingCopy copy(r);
        auto* first = copy.Ensure(65536, 0);
        r.fail = "allocate";
        assert(!copy.Ensure(131072, 0));
        assert(copy.Ensure(65536, 0) == first && r.count("free") == 0);
        checks += 2;
    }
    {
        FakeRuntime r;
        r.fail = "copy_async";
        {
            StagingCopy copy(r);
            auto* p = copy.Ensure(65536, 0);
            assert(copy.Copy(p, p, 1, 0) == StagingCopyResult::SafeFailure);
            assert(r.calls.back() == "synchronize");
            assert(!copy.unsettled());
        }
        assert(r.owners.empty() && r.allocations.empty());
        checks += 4;
    }
    {
        FakeRuntime r;
        r.fail = "synchronize";
        {
            StagingCopy copy(r);
            auto* p = copy.Ensure(65536, 0);
            assert(copy.Copy(p, p, 1, 0) == StagingCopyResult::Unsettled);
            assert(copy.unsettled());
            auto count = r.calls.size();
            assert(!copy.Ensure(131072, 1));
            assert(copy.Copy(p, p, 1, 1) == StagingCopyResult::Unsettled);
            assert(r.calls.size() == count);
        }
        assert(r.count("free") == 0 && r.count("destroy_stream") == 0 &&
               r.count("destroy_event") == 0);
        checks += 6;
    }
    {
        FakeRuntime r;
        r.fail = "copy_async";
        r.second_fail = "synchronize";
        {
            StagingCopy copy(r);
            auto* p = copy.Ensure(65536, 0);
            assert(copy.Copy(p, p, 1, 0) == StagingCopyResult::Unsettled);
            assert(r.calls.back() == "synchronize");
        }
        assert(r.count("free") == 0 && r.count("destroy_stream") == 0);
        checks += 3;
    }
    {
        FakeRuntime r;
        {
            StagingCopy copy(r);
            auto* p = copy.Ensure(65536, 0);
            assert(copy.Copy(p, p, 0, 0) == StagingCopyResult::Completed);
            assert(r.count("stream_nonblocking") == 0);
            assert(copy.Copy(p, p, 1, 0) == StagingCopyResult::Completed);
            r.alive = false;
        }
        assert(r.count("free") == 0 && r.count("destroy_stream") == 0);
        checks += 4;
    }
    std::cout << "PASS " << checks << " CPU staging assertions\n";
}
