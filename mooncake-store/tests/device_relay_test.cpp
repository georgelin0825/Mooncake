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

#include "device_relay.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <tuple>

#include <gtest/gtest.h>
#include <json/json.h>

#include "../src/transfer_trace.h"

#include "config/device_relay_config.h"
#include "replica.h"
#include "storage_backend.h"

namespace mooncake::store {
namespace {

constexpr size_t kSlot = 64 << 10;
constexpr size_t kStaging = 4 * kSlot;
constexpr size_t kRegion = 1 << 20;

// Host memory as staging, with gates a copy out of a slot (the owner's copy
// to host memory, a requester's read) and a copy into a slot can be held at:
// a held copy is one still running.
class GatedStaging final : public DeviceRelayStaging {
   public:
    explicit GatedStaging(int32_t device_id = 0)
        : memory_(MakeHostRelayStaging(kStaging, device_id)) {}
    int32_t deviceId() const override { return memory_->deviceId(); }
    void* base() const override { return memory_->base(); }
    size_t size() const override { return memory_->size(); }
    bool copyIn(void* staging, const void* local, size_t length) override {
        if (isDeviceMemory(local)) ++device_copies;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ++arrived_in_;
            cv_.notify_all();
            cv_.wait(lock, [this] { return !closed_in_; });
        }
        return !fail_copies && memory_->copyIn(staging, local, length);
    }
    bool copyOut(void* local, const void* staging, size_t length) override {
        if (isDeviceMemory(local)) ++device_copies;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ++arrived_;
            cv_.notify_all();
            cv_.wait(lock, [this, local] {
                return !closed_ || (held_copy_out && local != held_copy_out);
            });
        }
        return !fail_copies && local != failed_copy_out &&
               memory_->copyOut(local, staging, length);
    }
    bool copyInBatchFromReadySource(
        const std::vector<CopyPiece>& pieces) override {
        ++ready_copy_in_batches;
        // Preserve gated per-piece copies, while observing the explicit
        // source-ready method chosen by an asynchronous requester round.
        return DeviceRelayStaging::copyInBatchFromReadySource(pieces);
    }
    std::atomic<size_t> ready_copy_in_batches{0};
    bool copyOutBatchToReadyDestination(
        const std::vector<CopyPiece>& pieces) override {
        ++ready_copy_out_batches;
        return DeviceRelayStaging::copyOutBatchToReadyDestination(pieces);
    }
    std::atomic<size_t> ready_copy_out_batches{0};

    bool isHostMemory(const void* address) const override {
        if (on_host_check) on_host_check();
        const char* begin = static_cast<const char*>(device_address);
        const char* at = static_cast<const char*>(address);
        return !begin || at < begin || at >= begin + device_length;
    }
    bool isDeviceMemory(const void* address) const override {
        return !isHostMemory(address);
    }
    int32_t deviceOf(const void* address) const override {
        return isHostMemory(address) ? -1 : device_of_buffer;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    void open() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = false;
            closed_in_ = false;
        }
        cv_.notify_all();
    }
    void waitForCopy() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return arrived_ > 0; });
    }
    // Whether `count` copies out of a slot have arrived within `timeout`.
    bool waitForCopies(size_t count, std::chrono::milliseconds timeout =
                                         std::chrono::seconds(10)) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, timeout, [&] { return arrived_ >= count; });
    }
    void closeIn() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_in_ = true;
    }
    void waitForCopyIn() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return arrived_in_ > 0; });
    }

    std::atomic<bool> fail_copies{false};
    // Selected addresses are configured before submitting any work.
    const void* held_copy_out = nullptr;
    const void* failed_copy_out = nullptr;
    // [device_address, device_address + device_length) is device memory of
    // device `device_of_buffer`.
    const void* device_address = nullptr;
    size_t device_length = 1;
    int32_t device_of_buffer = 0;
    std::atomic<int> device_copies{0};
    std::function<void()> on_host_check;

   private:
    std::unique_ptr<DeviceRelayStaging> memory_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool closed_ = false;
    bool closed_in_ = false;
    size_t arrived_ = 0;
    size_t arrived_in_ = 0;
};

struct Node {
    std::shared_ptr<TransferEngine> engine;
    std::string name;
    // The staging of the first device.
    GatedStaging* staging = nullptr;
    std::shared_ptr<DeviceRelay> relay;
    // What a mounted host segment would be.
    char* region = nullptr;

    void start(DeviceRelayOptions options, int devices = 1) {
        engine = std::make_shared<TransferEngine>(false);
        ASSERT_EQ(engine->init(P2PHANDSHAKE, "127.0.0.1:0"), 0);
        ASSERT_NE(engine->installTransport("tcp", nullptr), nullptr);
        name = engine->getLocalIpAndPort();
        void* memory = nullptr;
        ASSERT_EQ(posix_memalign(&memory, 4096, kRegion), 0);
        region = static_cast<char*>(memory);
        std::memset(region, 0, kRegion);
        ASSERT_EQ(engine->registerLocalMemory(region, kRegion), 0);

        std::vector<std::unique_ptr<DeviceRelayStaging>> stagings;
        for (int device = 0; device < devices; ++device) {
            auto gated = std::make_unique<GatedStaging>(device);
            if (device == 0) staging = gated.get();
            stagings.push_back(std::move(gated));
        }
        relay = std::make_shared<DeviceRelay>(engine, std::move(stagings),
                                              options, name);
        ASSERT_TRUE(relay->start("127.0.0.1", "127.0.0.1"));
        relay->addRegion(region, kRegion);
    }

    void stop() {
        if (relay) relay->stop();
        relay.reset();
        if (engine && region) engine->unregisterLocalMemory(region);
        std::free(region);
        region = nullptr;
        engine.reset();
    }
};

class DeviceRelayTest : public ::testing::Test {
   protected:
    Node requester, owner;
    std::atomic<int> fallbacks{0};

    void start(DeviceRelayOptions options = {}, int devices = 1,
               size_t slot_bytes = kSlot) {
        options.slot_bytes = slot_bytes;
        options.same_host = true;
        requester.start(options, devices);
        owner.start(options, devices);
        if (HasFatalFailure()) return;
        // TCP buffer descriptors carry no relay address, so say who is who.
        connect(requester, owner);
        connect(owner, requester);
    }

    static void connect(Node& from, Node& to) {
        from.relay->setPeerResolver(
            [name = to.name, endpoint = to.relay->endpoint()](
                const std::string& peer) -> std::optional<DeviceRelay::Peer> {
                if (peer != name) return std::nullopt;
                return DeviceRelay::Peer{endpoint, {}};
            });
    }

    void TearDown() override {
        if (requester.staging) requester.staging->open();
        if (owner.staging) owner.staging->open();
        requester.stop();
        owner.stop();
    }

    static std::vector<char> pattern(size_t size, unsigned seed) {
        std::vector<char> data(size);
        for (size_t i = 0; i < size; ++i)
            data[i] = static_cast<char>((i * 31 + i / 253 + seed) % 251);
        return data;
    }

    uint64_t remote(size_t offset) const {
        return reinterpret_cast<uint64_t>(owner.region) + offset;
    }

    DeviceRelay::Fallback countingFallback(ErrorCode result = ErrorCode::OK) {
        return [this, result] {
            ++fallbacks;
            return result;
        };
    }

    ErrorCode run(std::vector<DeviceRelayTransfer> transfers,
                  TransferRequest::OpCode opcode,
                  ErrorCode fallback_result = ErrorCode::OK) {
        auto state = requester.relay->submit(std::move(transfers), opcode,
                                             countingFallback(fallback_result));
        if (!state) return ErrorCode::INTERNAL_ERROR;
        TransferFuture future(state);
        EXPECT_EQ(future.strategy(), TransferStrategy::DEVICE_RELAY);
        return future.get();
    }
};

TEST_F(DeviceRelayTest, SourceReadyBelongsToOneWriteOperationAndExcludesReads) {
    start();
    auto data = pattern(2 * kSlot + 97, 81);
    auto ready = requester.relay->submit(
        {{owner.name, data.data(), remote(0), data.size()}},
        TransferRequest::WRITE, countingFallback(), true);
    ASSERT_TRUE(ready);
    ASSERT_EQ(TransferFuture(ready).get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 3u);
    EXPECT_EQ(owner.staging->ready_copy_in_batches, 0u);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);

    auto ordinary = requester.relay->submit(
        {{owner.name, data.data(), remote(0), data.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(ordinary);
    ASSERT_EQ(TransferFuture(ordinary).get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 3u);

    std::vector<char> out(data.size());
    auto read = requester.relay->submit(
        {{owner.name, out.data(), remote(0), out.size()}},
        TransferRequest::READ, countingFallback(), true);
    ASSERT_TRUE(read);
    ASSERT_EQ(TransferFuture(read).get(), ErrorCode::OK);
    EXPECT_EQ(out, data);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 3u);
    EXPECT_EQ(owner.staging->ready_copy_in_batches, 0u);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, DestinationReadyOnlyBelongsToStagedRead) {
    start();
    auto data = pattern(2 * kSlot + 97, 101);
    auto put = requester.relay->submit(
        {{owner.name, data.data(), remote(0), data.size()}},
        TransferRequest::WRITE, countingFallback(), false, true);
    ASSERT_TRUE(put);
    ASSERT_EQ(TransferFuture(put).get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 0u);
    EXPECT_EQ(requester.staging->ready_copy_out_batches, 0u);
    std::vector<char> out(data.size());
    for (bool ready : {false, true, false}) {
        auto get = requester.relay->submit(
            {{owner.name, out.data(), remote(0), out.size()}},
            TransferRequest::READ, countingFallback(), false, ready);
        ASSERT_TRUE(get);
        ASSERT_EQ(TransferFuture(get).get(), ErrorCode::OK);
        EXPECT_EQ(out, data);
    }
    EXPECT_EQ(requester.staging->ready_copy_out_batches, 3u);
    EXPECT_EQ(owner.staging->ready_copy_out_batches, 0u);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 0u);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, RefusedOwnerDoesNotCopyIntoReadyDestination) {
    start();
    std::vector<char> out(kSlot, 'x');
    auto get = requester.relay->submit(
        {{owner.name, out.data(), remote(kRegion), out.size()}},
        TransferRequest::READ, countingFallback(), false, true);
    ASSERT_TRUE(get);
    ASSERT_EQ(TransferFuture(get).get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_out_batches, 0u);
    EXPECT_EQ(out, std::vector<char>(kSlot, 'x'));
    EXPECT_EQ(fallbacks, 1);
}

TEST_F(DeviceRelayTest, ReadyWriteDoesNotMarkAnotherOperationWhilePending) {
    start();
    auto ready_data = pattern(kSlot + 17, 82);
    auto ordinary_data = pattern(4096, 83);
    owner.staging->held_copy_out = owner.region;
    owner.staging->close();
    auto ready = requester.relay->submit(
        {{owner.name, ready_data.data(), remote(0), ready_data.size()}},
        TransferRequest::WRITE, countingFallback(), true);
    ASSERT_TRUE(ready);
    ASSERT_TRUE(owner.staging->waitForCopies(1));
    EXPECT_FALSE(TransferFuture(ready).isReady());
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 1u);

    auto ordinary =
        requester.relay->submit({{owner.name, ordinary_data.data(),
                                  remote(4 * kSlot), ordinary_data.size()}},
                                TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(ordinary);
    ASSERT_EQ(TransferFuture(ordinary).get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 1u);
    EXPECT_EQ(std::memcmp(owner.region + 4 * kSlot, ordinary_data.data(),
                          ordinary_data.size()),
              0);

    owner.staging->open();
    ASSERT_EQ(TransferFuture(ready).get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 2u);
    EXPECT_EQ(owner.staging->ready_copy_in_batches, 0u);
    EXPECT_EQ(std::memcmp(owner.region, ready_data.data(), ready_data.size()),
              0);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, FailedReadyWriteDoesNotMarkNextOperation) {
    start();
    auto data = pattern(4096, 84);
    requester.staging->fail_copies = true;
    auto failed = requester.relay->submit(
        {{owner.name, data.data(), remote(0), data.size()}},
        TransferRequest::WRITE, countingFallback(ErrorCode::TRANSFER_FAIL),
        true);
    ASSERT_TRUE(failed);
    EXPECT_EQ(TransferFuture(failed).get(), ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 1u);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(owner.relay->stats().served_requests, 0u);

    requester.staging->fail_copies = false;
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 1u);
    EXPECT_EQ(owner.staging->ready_copy_in_batches, 0u);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
}

TEST_F(DeviceRelayTest, WritesAndReadsThroughSeveralRounds) {
    start();
    // Five slots' worth, off the slot grid at both ends.
    const size_t size = 5 * kSlot - 1234;
    auto data = pattern(size, 7);
    ASSERT_EQ(run({{owner.name, data.data(), remote(4097), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 4097, data.data(), size), 0);
    EXPECT_EQ(owner.region[4096], 0);
    EXPECT_EQ(owner.region[4097 + size], 0);

    std::vector<char> back(size + 2, 0x5a);
    ASSERT_EQ(run({{owner.name, back.data() + 1, remote(4097), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back.data() + 1, data.data(), size), 0);
    EXPECT_EQ(back.front(), 0x5a);
    EXPECT_EQ(back.back(), 0x5a);

    EXPECT_EQ(fallbacks, 0);
    const auto sent = requester.relay->stats();
    EXPECT_EQ(sent.relayed_ops, 2u);
    EXPECT_EQ(sent.relayed_bytes, 2 * size);
    EXPECT_EQ(sent.retired_slots, 0u);
    const auto served = owner.relay->stats();
    EXPECT_EQ(served.served_requests, 10u);
    EXPECT_EQ(served.served_bytes, 2 * size);
    EXPECT_EQ(served.rejected_requests, 0u);
}

TEST_F(DeviceRelayTest, PacksScatteredPiecesIntoOneRound) {
    start();
    auto a = pattern(1000, 1), b = pattern(3, 2), c = pattern(kSlot, 3);
    ASSERT_EQ(run({{owner.name, a.data(), remote(0), a.size()},
                   {owner.name, b.data(), remote(70000), b.size()},
                   {owner.name, c.data(), remote(200000), c.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, a.data(), a.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 70000, b.data(), b.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 200000, c.data(), c.size()), 0);
    // 1000 + 3 + most of c in the first round, the rest of c in a second.
    EXPECT_EQ(owner.relay->stats().served_requests, 2u);

    std::vector<char> a2(a.size()), b2(b.size()), c2(c.size());
    ASSERT_EQ(run({{owner.name, a2.data(), remote(0), a2.size()},
                   {owner.name, b2.data(), remote(70000), b2.size()},
                   {owner.name, c2.data(), remote(200000), c2.size()}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(a2, a);
    EXPECT_EQ(b2, b);
    EXPECT_EQ(c2, c);
}

TEST_F(DeviceRelayTest, RunsBothDirectionsAtOnce) {
    start();
    constexpr int kThreads = 6;
    constexpr size_t kSize = 3 * kSlot + 17;
    std::vector<std::thread> threads;
    std::atomic<int> failures{0};
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            // Even threads go requester -> owner, odd ones the other way.
            Node& from = t % 2 ? owner : requester;
            Node& to = t % 2 ? requester : owner;
            const size_t offset = (t / 2) * (kRegion / 4);
            const uint64_t address =
                reinterpret_cast<uint64_t>(to.region) + offset;
            for (int round = 0; round < 8; ++round) {
                auto data = pattern(kSize, t * 100 + round);
                std::vector<char> back(kSize);
                auto write =
                    from.relay->submit({{to.name, data.data(), address, kSize}},
                                       TransferRequest::WRITE, nullptr);
                if (!write || TransferFuture(write).get() != ErrorCode::OK) {
                    ++failures;
                    continue;
                }
                auto read =
                    from.relay->submit({{to.name, back.data(), address, kSize}},
                                       TransferRequest::READ, nullptr);
                if (!read || TransferFuture(read).get() != ErrorCode::OK ||
                    back != data)
                    ++failures;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(failures, 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 48u);
    EXPECT_EQ(owner.relay->stats().relayed_ops, 48u);
}

TEST_F(DeviceRelayTest, OwnerOnlyServesItsRegions) {
    start();
    auto data = pattern(4096, 9);
    // One byte past the region.
    EXPECT_EQ(run({{owner.name, data.data(), remote(kRegion - 4095), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(owner.relay->stats().rejected_requests, 1u);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 1u);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
    // The peer is left alone for a while after that.
    EXPECT_FALSE(requester.relay->eligible(owner.name, remote(0), 4096,
                                           {{data.data(), 4096}}));
}

TEST_F(DeviceRelayTest, RemovedRegionIsNoLongerServed) {
    start();
    auto data = pattern(4096, 4);
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 0);
    owner.relay->removeRegion(owner.region);
    std::vector<char> back(4096, 1);
    // What the fallback returns is what the caller gets.
    EXPECT_EQ(run({{owner.name, back.data(), remote(0), 4096}},
                  TransferRequest::READ, ErrorCode::TRANSFER_FAIL),
              ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(back, std::vector<char>(4096, 1));
}

// Removing a region waits for the requests that use it and for no others:
// a second region under traffic that never lets up does not hold it up, and
// goes on being served.
TEST_F(DeviceRelayTest, RemovingARegionIgnoresTrafficOnOthers) {
    start();
    auto extra = std::make_unique<char[]>(kSlot);
    owner.relay->addRegion(extra.get(), kSlot);

    // Hold a request on the first region for as long as the test likes.
    auto data = pattern(4096, 90);
    owner.staging->held_copy_out = owner.region;
    owner.staging->close();
    auto held = requester.relay->submit(
        {{owner.name, data.data(), remote(0), data.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(held);
    ASSERT_TRUE(owner.staging->waitForCopies(1));

    auto removed = std::async(std::launch::async,
                              [&] { owner.relay->removeRegion(extra.get()); });
    EXPECT_EQ(removed.wait_for(std::chrono::seconds(10)),
              std::future_status::ready);
    // The first region is served while and after the other goes.
    EXPECT_EQ(run({{owner.name, data.data(), remote(8192), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 0);
    owner.staging->open();
    removed.wait();
    EXPECT_EQ(TransferFuture(held).get(), ErrorCode::OK);
}

TEST_F(DeviceRelayTest, RemovingARegionWaitsForItsRequestAndTakesNoMore) {
    start();
    auto data = pattern(4096, 91);
    owner.staging->held_copy_out = owner.region;
    owner.staging->close();
    // Two ranges of one region: counted once, given back once.
    auto held = requester.relay->submit(
        {{owner.name, data.data(), remote(0), 2048},
         {owner.name, data.data() + 2048, remote(2048), 2048}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(held);
    ASSERT_TRUE(owner.staging->waitForCopies(1));

    auto removed = std::async(std::launch::async,
                              [&] { owner.relay->removeRegion(owner.region); });
    EXPECT_EQ(removed.wait_for(std::chrono::milliseconds(300)),
              std::future_status::timeout);
    // Turned away while the removal waits.
    EXPECT_EQ(run({{owner.name, data.data(), remote(8192), data.size()}},
                  TransferRequest::WRITE, ErrorCode::TRANSFER_FAIL),
              ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(removed.wait_for(std::chrono::seconds(0)),
              std::future_status::timeout);

    owner.staging->open();
    EXPECT_EQ(removed.wait_for(std::chrono::seconds(10)),
              std::future_status::ready);
    EXPECT_EQ(TransferFuture(held).get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
}

// A request that names a good range and a bad one leaves no count behind.
TEST_F(DeviceRelayTest, RejectedRequestDoesNotHoldARegion) {
    start();
    auto data = pattern(4096, 92);
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 2048},
                   {owner.name, data.data() + 2048, remote(kRegion), 2048}},
                  TransferRequest::WRITE, ErrorCode::TRANSFER_FAIL),
              ErrorCode::TRANSFER_FAIL);
    auto removed = std::async(std::launch::async,
                              [&] { owner.relay->removeRegion(owner.region); });
    ASSERT_EQ(removed.wait_for(std::chrono::seconds(10)),
              std::future_status::ready);
    // And a region can come back at the same address.
    owner.relay->addRegion(owner.region, kRegion);
    connect(requester, owner);
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
}

TEST_F(DeviceRelayTest, FailedStagingCopyFallsBack) {
    start();
    auto data = pattern(4096, 5);
    requester.staging->fail_copies = true;
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(owner.relay->stats().served_requests, 0u);
    EXPECT_EQ(requester.relay->stats().retired_slots, 0u);
}

TEST_F(DeviceRelayTest, Eligibility) {
    DeviceRelayOptions options;
    options.min_bytes = 1024;
    // Device memory is carried by default; here it is not.
    options.device_source = false;
    start(options);
    std::vector<char> data(4096);
    const std::vector<Slice> slices{{data.data(), data.size()}};
    EXPECT_TRUE(requester.relay->eligible(owner.name, remote(0), 4096, slices));
    // Below the threshold, to this process, to a peer without a relay.
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(0), 1023, slices));
    EXPECT_FALSE(
        requester.relay->eligible(requester.name, remote(0), 4096, slices));
    EXPECT_FALSE(
        requester.relay->eligible("127.0.0.1:1", remote(0), 4096, slices));
    EXPECT_FALSE(requester.relay->eligible("", remote(0), 4096, slices));
    // A local buffer that is device memory already.
    requester.staging->device_address = data.data();
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(0), 4096, slices));
    requester.staging->device_address = nullptr;

    // A target inside a device buffer of the peer goes there directly.
    requester.relay->setPeerResolver(
        [this](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{owner.relay->endpoint(),
                                     {{remote(8192), 4096}}};
        });
    EXPECT_TRUE(requester.relay->eligible(owner.name, remote(0), 8192, slices));
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(0), 8193, slices));
    EXPECT_FALSE(
        requester.relay->eligible(owner.name, remote(12287), 2048, slices));
    EXPECT_TRUE(
        requester.relay->eligible(owner.name, remote(12288), 2048, slices));
}

// Outside strict mode, what needs no peer is decided without looking the
// peer up, which can open its segment over the network.
TEST_F(DeviceRelayTest, CheapDeclinesComeBeforeThePeerLookup) {
    DeviceRelayOptions options;
    options.min_bytes = 4096;
    start(options);
    std::atomic<int> lookups{0};
    auto counting =
        [&](const std::string&) -> std::optional<DeviceRelay::Peer> {
        ++lookups;
        return DeviceRelay::Peer{owner.relay->endpoint(), {}, {}};
    };
    requester.relay->setPeerResolver(counting);
    std::vector<char> data(4096);
    const std::vector<Slice> slices{{data.data(), data.size()}};
    // Below min_bytes: the engine, without a lookup.
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 100, slices),
              DeviceRelay::Route::kEngine);
    EXPECT_EQ(lookups, 0);
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              DeviceRelay::Route::kRelay);
    EXPECT_EQ(lookups, 1);
    // A stopped relay: the engine, without a lookup either.
    requester.relay->setPeerResolver(counting);  // forgets the peer
    requester.relay->stop();
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              DeviceRelay::Route::kEngine);
    EXPECT_EQ(lookups, 1);
}

TEST_F(DeviceRelayTest, SameHostPeersNeedTheOption) {
    DeviceRelayOptions options;
    options.slot_bytes = kSlot;
    requester.start(options);
    owner.start(options);
    ASSERT_FALSE(HasFatalFailure());
    connect(requester, owner);
    std::vector<char> data(4096);
    EXPECT_FALSE(requester.relay->eligible(owner.name, remote(0), 4096,
                                           {{data.data(), data.size()}}));
}

TEST_F(DeviceRelayTest, LostReplyIsFencedBeforeFallingBack) {
    DeviceRelayOptions options;
    options.rpc_timeout = std::chrono::milliseconds(200);
    start(options);
    auto data = pattern(4096, 6);
    owner.staging->close();
    auto state =
        requester.relay->submit({{owner.name, data.data(), remote(0), 4096}},
                                TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(state);
    TransferFuture future(state);
    owner.staging->waitForCopy();
    // The reply times out while the owner still holds the request; the fence
    // waits for it.
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    EXPECT_FALSE(future.isReady());
    EXPECT_EQ(fallbacks, 0);
    owner.staging->open();
    EXPECT_EQ(future.get(), ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.fallback_ops, 1u);
    EXPECT_EQ(stats.retired_slots, 0u);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), 4096), 0);
}

TEST_F(DeviceRelayTest, UnfencedRequestRetiresItsSlot) {
    DeviceRelayOptions options;
    options.rpc_timeout = std::chrono::milliseconds(100);
    start(options);
    auto data = pattern(4096, 8);
    owner.staging->close();
    // The owner never lets go, so neither the request nor its fence returns.
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(fallbacks, 0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.failed_ops, 1u);
    EXPECT_EQ(stats.retired_slots, 1u);
    owner.staging->open();
}

TEST_F(DeviceRelayTest, UnknownOwnerReadRetiresWithoutReadyCopyOut) {
    DeviceRelayOptions options;
    options.rpc_timeout = std::chrono::milliseconds(100);
    start(options);
    std::vector<char> out(4096, 'x');
    owner.staging->closeIn();
    auto get = requester.relay->submit(
        {{owner.name, out.data(), remote(0), out.size()}},
        TransferRequest::READ, countingFallback(), false, true);
    ASSERT_TRUE(get);
    EXPECT_EQ(TransferFuture(get).get(), ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(requester.staging->ready_copy_out_batches, 0u);
    EXPECT_EQ(out, std::vector<char>(4096, 'x'));
    EXPECT_EQ(requester.relay->stats().retired_slots, 1u);
    EXPECT_EQ(fallbacks, 0);
    owner.staging->open();
}

TEST_F(DeviceRelayTest, StoppedRelayTakesNothing) {
    start();
    std::vector<char> data(4096);
    requester.relay->stop();
    EXPECT_FALSE(requester.relay->eligible(owner.name, remote(0), 4096,
                                           {{data.data(), data.size()}}));
    EXPECT_EQ(
        requester.relay->submit({{owner.name, data.data(), remote(0), 4096}},
                                TransferRequest::WRITE, nullptr),
        nullptr);
}

TEST_F(DeviceRelayTest, NeedsTwoSlots) {
    auto engine = std::make_shared<TransferEngine>(false);
    ASSERT_EQ(engine->init(P2PHANDSHAKE, "127.0.0.1:0"), 0);
    ASSERT_NE(engine->installTransport("tcp", nullptr), nullptr);
    DeviceRelayOptions options;
    options.slot_bytes = kSlot;
    // The second device holds one slot, which cannot serve both roles.
    std::vector<std::unique_ptr<DeviceRelayStaging>> stagings;
    stagings.push_back(MakeHostRelayStaging(kStaging, 0));
    stagings.push_back(MakeHostRelayStaging(kSlot, 1));
    DeviceRelay relay(engine, std::move(stagings), options,
                      engine->getLocalIpAndPort());
    EXPECT_FALSE(relay.start("127.0.0.1", "127.0.0.1"));

    DeviceRelay none(engine, {}, options, engine->getLocalIpAndPort());
    EXPECT_FALSE(none.start("127.0.0.1", "127.0.0.1"));
}

// Bytes staged on each device, in device order.
std::vector<uint64_t> deviceBytes(const DeviceRelay& relay) {
    std::vector<uint64_t> bytes;
    const auto stats = relay.stats();
    for (size_t i = 0; i < stats.devices.size(); ++i) {
        EXPECT_EQ(stats.devices[i].device_id, static_cast<int32_t>(i));
        bytes.push_back(stats.devices[i].bytes);
    }
    return bytes;
}

TEST_F(DeviceRelayTest, RoundsTakeTheDevicesInTurn) {
    start({}, 3);
    // One transfer of six rounds: two on each device, at both ends.
    auto data = pattern(6 * kSlot, 12);
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    const std::vector<uint64_t> even(3, 2 * kSlot);
    EXPECT_EQ(deviceBytes(*requester.relay), even);
    EXPECT_EQ(deviceBytes(*owner.relay), even);

    // Separate transfers go on from where the last one stopped.
    std::vector<char> back(3 * 100);
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(
            run({{owner.name, back.data() + i * 100, remote(i * 100), 100}},
                TransferRequest::READ),
            ErrorCode::OK);
    }
    EXPECT_EQ(std::memcmp(back.data(), data.data(), back.size()), 0);
    const std::vector<uint64_t> after(3, 2 * kSlot + 100);
    EXPECT_EQ(deviceBytes(*requester.relay), after);
    EXPECT_EQ(deviceBytes(*owner.relay), after);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, BusyDeviceIsPassedOver) {
    // One slot for each role on each of two devices.
    constexpr size_t kBig = kStaging / 2;
    start({}, 2, kBig);
    // A write the owner does not finish keeps the slots of device 0 at both
    // ends.
    auto data = pattern(4096, 13);
    owner.staging->close();
    auto held =
        requester.relay->submit({{owner.name, data.data(), remote(0), 4096}},
                                TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(held);
    owner.staging->waitForCopy();

    // Meanwhile every round goes over device 1 instead of waiting.
    std::vector<char> back(4 * kBig);
    ASSERT_EQ(run({{owner.name, back.data(), remote(4096), back.size()}},
                  TransferRequest::READ),
              ErrorCode::OK);
    const std::vector<uint64_t> busy{0, 4 * kBig};
    EXPECT_EQ(deviceBytes(*requester.relay), busy);
    EXPECT_EQ(deviceBytes(*owner.relay), busy);

    owner.staging->open();
    EXPECT_EQ(TransferFuture(held).get(), ErrorCode::OK);
    const std::vector<uint64_t> freed{4096, 4 * kBig};
    EXPECT_EQ(deviceBytes(*requester.relay), freed);
    EXPECT_EQ(deviceBytes(*owner.relay), freed);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), 4096), 0);
    EXPECT_EQ(fallbacks, 0);
}

// device_source is on by default.
TEST_F(DeviceRelayTest, DeviceMemoryIsRelayed) {
    start();
    const size_t size = 3 * kSlot + 99;
    auto data = pattern(size, 41);
    requester.staging->device_address = data.data();
    requester.staging->device_length = size;
    EXPECT_TRUE(requester.relay->eligible(owner.name, remote(0), size,
                                          {{data.data(), size}}));
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), size), 0);

    std::vector<char> back(size + 2, 0x5a);
    requester.staging->device_address = back.data() + 1;
    requester.staging->device_length = size;
    ASSERT_EQ(run({{owner.name, back.data() + 1, remote(0), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back.data() + 1, data.data(), size), 0);
    EXPECT_EQ(back.front(), 0x5a);
    EXPECT_EQ(back.back(), 0x5a);
    // Four rounds each way, each copied on the device at this end; the owner
    // copies to and from host memory as ever.
    EXPECT_EQ(requester.staging->device_copies, 8);
    EXPECT_EQ(owner.staging->device_copies, 0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.relayed_ops, 2u);
    EXPECT_EQ(stats.relayed_bytes, 2 * size);
    EXPECT_EQ(stats.device_source_ops, 2u);
    EXPECT_EQ(owner.relay->stats().served_requests, 8u);
    EXPECT_EQ(fallbacks, 0);

    // Host and device buffers in one operation: each piece is copied its way.
    requester.staging->device_copies = 0;
    auto host = pattern(1000, 42);
    requester.staging->device_address = data.data();
    requester.staging->device_length = size;
    ASSERT_EQ(run({{owner.name, host.data(), remote(0), host.size()},
                   {owner.name, data.data(), remote(8192), 2000}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, host.data(), host.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 8192, data.data(), 2000), 0);
    EXPECT_EQ(requester.staging->device_copies, 1);
    EXPECT_EQ(requester.relay->stats().device_source_ops, 3u);
}

TEST_F(DeviceRelayTest, DeviceBufferTakesASlotOnItsDevice) {
    // As many rounds at once as a device has slots for this client, so that
    // every round finds one free on the buffer's device.
    DeviceRelayOptions options;
    options.max_rounds_in_flight = 2;
    start(options, 3);
    // A buffer on device 2: every round stages there at this end.
    auto data = pattern(6 * kSlot, 43);
    requester.staging->device_address = data.data();
    requester.staging->device_length = data.size();
    requester.staging->device_of_buffer = 2;
    ASSERT_EQ(run({{owner.name, data.data(), remote(0), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{0, 0, 6 * kSlot}));
    // The owner's side takes its devices in turn as ever.
    EXPECT_EQ(deviceBytes(*owner.relay), std::vector<uint64_t>(3, 2 * kSlot));

    // A host buffer goes on with the turn where it was.
    auto host = pattern(kSlot, 44);
    ASSERT_EQ(run({{owner.name, host.data(), remote(6 * kSlot), host.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{kSlot, 0, 6 * kSlot}));
    EXPECT_EQ(requester.relay->stats().device_source_ops, 1u);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, BusyBufferDeviceFallsBackToTheTurn) {
    // One slot for each role on each of two devices.
    constexpr size_t kBig = kStaging / 2;
    start({}, 2, kBig);
    // Device memory of device 1: a buffer to write from, one to read into.
    std::vector<char> device_memory(4096 + 2 * kBig);
    auto data = pattern(4096, 45);
    std::memcpy(device_memory.data(), data.data(), data.size());
    requester.staging->device_address = device_memory.data();
    requester.staging->device_length = device_memory.size();
    requester.staging->device_of_buffer = 1;
    auto stored = pattern(2 * kBig, 46);
    std::memcpy(owner.region + 4096, stored.data(), stored.size());

    // A write the owner does not finish holds the slot of device 1 here and
    // that of device 0 at the owner.
    owner.staging->close();
    auto held = requester.relay->submit(
        {{owner.name, device_memory.data(), remote(0), 4096}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(held);
    owner.staging->waitForCopy();

    // The next buffer on device 1 stages on device 0 rather than waiting.
    char* back = device_memory.data() + 4096;
    ASSERT_EQ(run({{owner.name, back, remote(4096), 2 * kBig}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back, stored.data(), stored.size()), 0);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{2 * kBig, 0}));
    EXPECT_EQ(deviceBytes(*owner.relay), (std::vector<uint64_t>{0, 2 * kBig}));

    owner.staging->open();
    EXPECT_EQ(TransferFuture(held).get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    EXPECT_EQ(deviceBytes(*requester.relay),
              (std::vector<uint64_t>{2 * kBig, 4096}));
    EXPECT_EQ(requester.relay->stats().device_source_ops, 2u);
    EXPECT_EQ(fallbacks, 0);
}

// A slot goes to the peer, or to the next transfer, only once the copy into
// or out of it has finished: a copy still running when the slot moved on is
// how a relayed put sends old bytes, or a relayed get has its slot
// overwritten under it. The gates hold a copy as if it were still running.
TEST_F(DeviceRelayTest, SlotMovesOnOnlyAfterItsCopy) {
    // One slot for each role, on one device.
    constexpr size_t kBig = kStaging / 2;
    start({}, 1, kBig);
    auto first = pattern(4096, 71), second = pattern(4096, 72);

    // A put whose copy into the slot is still running: the owner has not
    // been asked, and a second put waits for the slot.
    requester.staging->closeIn();
    auto put = requester.relay->submit(
        {{owner.name, first.data(), remote(0), first.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(put);
    requester.staging->waitForCopyIn();
    auto next = requester.relay->submit(
        {{owner.name, second.data(), remote(8192), second.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(next);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(owner.relay->stats().served_requests, 0u);
    EXPECT_FALSE(TransferFuture(put).isReady());
    EXPECT_FALSE(TransferFuture(next).isReady());
    requester.staging->open();
    ASSERT_EQ(TransferFuture(put).get(), ErrorCode::OK);
    ASSERT_EQ(TransferFuture(next).get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, first.data(), first.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 8192, second.data(), second.size()),
              0);

    // A get whose copy out of the slot is still running: a put waiting for
    // the slot does not overwrite it, so the get reads what it asked for.
    std::vector<char> back(first.size());
    auto third = pattern(4096, 73);
    requester.staging->close();
    auto get = requester.relay->submit(
        {{owner.name, back.data(), remote(0), back.size()}},
        TransferRequest::READ, countingFallback());
    ASSERT_TRUE(get);
    requester.staging->waitForCopy();
    auto overwrite = requester.relay->submit(
        {{owner.name, third.data(), remote(16384), third.size()}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(overwrite);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(owner.relay->stats().served_requests, 3u);
    EXPECT_FALSE(TransferFuture(get).isReady());
    requester.staging->open();
    ASSERT_EQ(TransferFuture(get).get(), ErrorCode::OK);
    ASSERT_EQ(TransferFuture(overwrite).get(), ErrorCode::OK);
    EXPECT_EQ(back, first);
    EXPECT_EQ(std::memcmp(owner.region + 16384, third.data(), third.size()), 0);
    EXPECT_EQ(fallbacks, 0);
}

// The rounds of one large operation run at once, each in a slot of its own,
// and every byte still lands where it belongs.
TEST_F(DeviceRelayTest, RoundsOfOneOperationOverlap) {
    // One device: two slots for each role at both ends. Up to four rounds at
    // once (the default is one).
    DeviceRelayOptions options;
    options.max_rounds_in_flight = 4;
    start(options);
    const size_t size = 8 * kSlot - 77;
    auto data = pattern(size, 81);
    // The owner holds its copies to host memory: rounds running at once
    // meet there.
    owner.staging->close();
    auto put =
        requester.relay->submit({{owner.name, data.data(), remote(33), size}},
                                TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(put);
    EXPECT_TRUE(owner.staging->waitForCopies(2));
    owner.staging->open();
    ASSERT_EQ(TransferFuture(put).get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 33, data.data(), size), 0);
    EXPECT_EQ(owner.region[32], 0);
    EXPECT_EQ(owner.region[33 + size], 0);

    std::vector<char> back(size + 2, 0x5a);
    ASSERT_EQ(run({{owner.name, back.data() + 1, remote(33), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back.data() + 1, data.data(), size), 0);
    EXPECT_EQ(back.front(), 0x5a);
    EXPECT_EQ(back.back(), 0x5a);

    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.rounds, 16u);
    // As many as this client's two slots allow, below the limit of four.
    EXPECT_EQ(stats.peak_rounds_in_flight, 2u);
    EXPECT_EQ(stats.relayed_ops, 2u);
    EXPECT_EQ(stats.relayed_bytes, 2 * size);
    EXPECT_EQ(owner.relay->stats().served_requests, 16u);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayTest, OneRoundInFlightRunsTheRoundsInTurn) {
    DeviceRelayOptions options;
    options.max_rounds_in_flight = 1;
    start(options);
    const size_t size = 4 * kSlot;
    auto data = pattern(size, 82);
    owner.staging->close();
    auto put =
        requester.relay->submit({{owner.name, data.data(), remote(0), size}},
                                TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(put);
    // A free slot is not enough: the next round waits for this one.
    EXPECT_TRUE(owner.staging->waitForCopies(1));
    EXPECT_FALSE(
        owner.staging->waitForCopies(2, std::chrono::milliseconds(300)));
    owner.staging->open();
    ASSERT_EQ(TransferFuture(put).get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), size), 0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.rounds, 4u);
    EXPECT_EQ(stats.peak_rounds_in_flight, 1u);
}

// Two transfers of one operation that write the same bytes keep their
// order, as they would on the transfer engine: the last one wins.
TEST_F(DeviceRelayTest, TransfersWritingTheSameBytesRunInOrder) {
    // Even where rounds may run at once.
    DeviceRelayOptions options;
    options.max_rounds_in_flight = 4;
    start(options);
    auto first = pattern(kSlot, 83), second = pattern(kSlot, 84);
    ASSERT_EQ(run({{owner.name, first.data(), remote(0), kSlot},
                   {owner.name, second.data(), remote(0), kSlot}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, second.data(), kSlot), 0);
    std::vector<char> back(kSlot);
    ASSERT_EQ(run({{owner.name, back.data(), remote(0), kSlot},
                   {owner.name, back.data(), remote(kSlot), kSlot}},
                  TransferRequest::READ),
              ErrorCode::OK);
    // The second read wins too: the bytes after the first slot are zero.
    EXPECT_EQ(back, std::vector<char>(kSlot, 0));
    EXPECT_EQ(requester.relay->stats().peak_rounds_in_flight, 1u);
    EXPECT_EQ(fallbacks, 0);
}

// A device buffer registered with the transfer engine, which the owner can
// open, skips the requester's slot (when direct rounds are on): the owner
// moves its slot straight from and into it. The requester runs in host
// staging (tests only), where any registered buffer counts as one a peer
// may open; the owner does not, so it checks the buffer against the
// requester's device ranges it knows.
class DeviceRelayDirectTest : public DeviceRelayTest {
   protected:
    std::vector<char> buffer;

    // Direct rounds on (they are off by default), one round at a time.
    static DeviceRelayOptions directOptions() {
        DeviceRelayOptions options;
        options.direct = true;
        options.max_rounds_in_flight = 1;
        return options;
    }

    void startDirect(size_t size, bool reachable,
                     DeviceRelayOptions options = directOptions()) {
        options.slot_bytes = kSlot;
        options.same_host = true;
        DeviceRelayOptions requester_options = options;
        requester_options.host_staging = true;
        requester_options.owner_name = "requester-segment";
        options.owner_name = "owner-segment";
        requester.start(requester_options);
        owner.start(options);
        ASSERT_FALSE(HasFatalFailure());
        buffer.assign(size, 0);
        ASSERT_EQ(requester.engine->registerLocalMemory(buffer.data(), size),
                  0);
        requester.staging->device_address = buffer.data();
        requester.staging->device_length = size;
        connect(requester, owner);
        owner.relay->setPeerResolver(
            [this, size, reachable](
                const std::string& peer) -> std::optional<DeviceRelay::Peer> {
                if (peer != requester.name) return std::nullopt;
                DeviceRelay::Peer found{requester.relay->endpoint(), {}, {}};
                if (reachable)
                    found.direct_ranges.emplace_back(
                        reinterpret_cast<uint64_t>(buffer.data()), size);
                return found;
            });
    }

    void TearDown() override {
        if (requester.engine && !buffer.empty())
            requester.engine->unregisterLocalMemory(buffer.data());
        DeviceRelayTest::TearDown();
    }
};

TEST_F(DeviceRelayDirectTest, RegisteredDeviceBufferSkipsTheSlot) {
    const size_t size = 3 * kSlot + 5;
    startDirect(size, /*reachable=*/true);
    ASSERT_FALSE(HasFatalFailure());
    auto data = pattern(size, 91);
    std::memcpy(buffer.data(), data.data(), size);
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(64), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 64, data.data(), size), 0);
    EXPECT_EQ(owner.region[63], 0);
    EXPECT_EQ(owner.region[64 + size], 0);
    std::fill(buffer.begin(), buffer.end(), 0);
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(64), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(buffer.data(), data.data(), size), 0);

    // Four rounds each way. The first goes through a slot of the requester:
    // a direct request needs the owner's name, which its replies carry.
    // Every other round skips the slot.
    EXPECT_EQ(requester.staging->device_copies, 1);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.direct_rounds, 7u);
    EXPECT_EQ(stats.slot_rounds, 1u);
    EXPECT_EQ(stats.relayed_ops, 2u);
    EXPECT_EQ(stats.relayed_bytes, 2 * size);
    EXPECT_EQ(stats.device_source_ops, 2u);
    EXPECT_EQ(deviceBytes(*requester.relay), std::vector<uint64_t>{kSlot});
    // The owner stages on its side as ever.
    const auto served = owner.relay->stats();
    EXPECT_EQ(served.served_requests, 8u);
    EXPECT_EQ(served.served_direct_requests, 7u);
    EXPECT_EQ(served.served_bytes, 2 * size);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayDirectTest, DestinationReadyDoesNotChangeDirectCopies) {
    const size_t size = 2 * kSlot + 5;
    startDirect(size, /*reachable=*/true);
    auto data = pattern(size, 107);
    std::memcpy(buffer.data(), data.data(), size);
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(64), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    std::fill(buffer.begin(), buffer.end(), 0);
    auto get = requester.relay->submit(
        {{owner.name, buffer.data(), remote(64), size}}, TransferRequest::READ,
        countingFallback(), false, true);
    ASSERT_TRUE(get);
    ASSERT_EQ(TransferFuture(get).get(), ErrorCode::OK);
    EXPECT_EQ(buffer, data);
    EXPECT_EQ(requester.staging->ready_copy_out_batches, 0u);
    EXPECT_EQ(owner.staging->ready_copy_out_batches, 0u);
    EXPECT_EQ(requester.relay->stats().direct_rounds, 5u);
    EXPECT_EQ(requester.relay->stats().slot_rounds, 1u);
}

TEST(DeviceRelayOptionsTest, DirectRoundsAreOptIn) {
    EXPECT_FALSE(DeviceRelayOptions{}.direct);
    EXPECT_EQ(DeviceRelayOptions{}.max_rounds_in_flight, 1u);
}

// A direct request whose reply is lost, and that the owner cannot be made
// to fence (it is still at work on it), keeps its operation waiting: the
// owner may still write or read the caller's buffers. Fenced later, the
// operation goes on as after any refusal.
TEST_F(DeviceRelayDirectTest, LostDirectReplyWaitsUntilTheOwnerIsFenced) {
    DeviceRelayOptions options = directOptions();
    options.rpc_timeout = std::chrono::milliseconds(200);
    startDirect(2 * kSlot, /*reachable=*/true, options);
    ASSERT_FALSE(HasFatalFailure());
    std::atomic<int> asked{0};
    std::string asked_about;
    requester.relay->setOwnerLiveness([&](const std::string& owner_name) {
        asked_about = owner_name;
        ++asked;
        return true;
    });
    auto data = pattern(2 * kSlot, 95);
    std::memcpy(buffer.data(), data.data(), data.size());
    // The owner's name comes with its first reply, to a round in a slot.
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(0), kSlot}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    ASSERT_EQ(requester.relay->stats().slot_rounds, 1u);

    // The owner holds its copy to host memory: the reply times out, and the
    // fence waits for the request.
    owner.staging->close();
    auto put = requester.relay->submit(
        {{owner.name, buffer.data() + kSlot, remote(kSlot), kSlot}},
        TransferRequest::WRITE, countingFallback());
    ASSERT_TRUE(put);
    TransferFuture future(put);
    // Past the reply, a first round of fence attempts and a question to the
    // master: still waiting.
    std::this_thread::sleep_for(std::chrono::milliseconds(4500));
    EXPECT_FALSE(future.isReady());
    EXPECT_GE(asked.load(), 1);
    owner.staging->open();
    // Fenced once the owner is done: redone by the fallback.
    EXPECT_EQ(future.get(), ErrorCode::OK);
    EXPECT_EQ(fallbacks, 1);
    EXPECT_EQ(asked_about, "owner-segment");
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.failed_ops, 0u);
    EXPECT_EQ(stats.retired_slots, 0u);
    EXPECT_EQ(std::memcmp(owner.region + kSlot, data.data() + kSlot, kSlot), 0);
}

// Once the master no longer counts the owner (its segments unmounted, as
// after its client's TTL expired), the operation fails.
TEST_F(DeviceRelayDirectTest, LostDirectReplyFailsOnceTheOwnerIsGone) {
    DeviceRelayOptions options = directOptions();
    options.rpc_timeout = std::chrono::milliseconds(200);
    startDirect(kSlot, /*reachable=*/true, options);
    ASSERT_FALSE(HasFatalFailure());
    std::atomic<int> asked{0};
    requester.relay->setOwnerLiveness([&](const std::string&) {
        ++asked;
        return false;
    });
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(0), kSlot}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    owner.staging->close();
    EXPECT_EQ(run({{owner.name, buffer.data(), remote(0), kSlot}},
                  TransferRequest::WRITE),
              ErrorCode::TRANSFER_FAIL);
    EXPECT_EQ(fallbacks, 0);
    EXPECT_EQ(asked.load(), 1);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.failed_ops, 1u);
    // No slot of the requester was involved.
    EXPECT_EQ(stats.retired_slots, 0u);
    owner.staging->open();
}

TEST_F(DeviceRelayDirectTest, BufferTheOwnerCannotOpenGoesThroughASlot) {
    const size_t size = 2 * kSlot;
    startDirect(size, /*reachable=*/false);
    ASSERT_FALSE(HasFatalFailure());
    auto data = pattern(size, 92);
    std::memcpy(buffer.data(), data.data(), size);
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(0), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), size), 0);
    auto stats = requester.relay->stats();
    EXPECT_EQ(stats.direct_rounds, 0u);
    EXPECT_EQ(stats.slot_rounds, 2u);
    EXPECT_EQ(requester.staging->device_copies, 2);
    // Not a rejection: nothing moved, the round came again through a slot.
    EXPECT_EQ(owner.relay->stats().rejected_requests, 0u);
    EXPECT_EQ(owner.relay->stats().served_direct_requests, 0u);

    // The owner is not asked again for a while.
    std::fill(buffer.begin(), buffer.end(), 0);
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(0), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(buffer.data(), data.data(), size), 0);
    stats = requester.relay->stats();
    EXPECT_EQ(stats.direct_rounds, 0u);
    EXPECT_EQ(stats.slot_rounds, 4u);
    EXPECT_EQ(owner.relay->stats().served_requests, 4u);
    EXPECT_EQ(fallbacks, 0);
}

TEST_F(DeviceRelayDirectTest, UnregisteredBufferGoesThroughASlot) {
    startDirect(kSlot, /*reachable=*/true);
    ASSERT_FALSE(HasFatalFailure());
    auto other = pattern(kSlot, 93);
    requester.staging->device_address = other.data();
    requester.staging->device_length = other.size();
    ASSERT_EQ(run({{owner.name, other.data(), remote(0), other.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, other.data(), other.size()), 0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.direct_rounds, 0u);
    EXPECT_EQ(stats.slot_rounds, 1u);
    EXPECT_EQ(requester.staging->device_copies, 1);
}

TEST_F(DeviceRelayDirectTest, DirectOffGoesThroughASlot) {
    // The default.
    DeviceRelayOptions options;
    ASSERT_FALSE(options.direct);
    startDirect(kSlot, /*reachable=*/true, options);
    ASSERT_FALSE(HasFatalFailure());
    auto data = pattern(kSlot, 94);
    std::memcpy(buffer.data(), data.data(), data.size());
    ASSERT_EQ(run({{owner.name, buffer.data(), remote(0), data.size()}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.direct_rounds, 0u);
    EXPECT_EQ(stats.slot_rounds, 1u);
}

TEST_F(DeviceRelayTest, StrictRelayFailsInsteadOfFallingBack) {
    DeviceRelayOptions options;
    options.strict = true;
    start(options);
    auto data = pattern(4096, 61);
    // The owner refuses: there is no fallback to run.
    owner.relay->removeRegion(owner.region);
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(fallbacks, 0);
    EXPECT_EQ(std::vector<char>(owner.region, owner.region + 4096),
              std::vector<char>(4096, 0));
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.fallback_ops, 0u);
    EXPECT_EQ(stats.failed_ops, 1u);
    EXPECT_EQ(stats.refused.relay_failed, 1u);
    EXPECT_EQ(stats.refused.total(), 1u);
}

TEST_F(DeviceRelayTest, StrictRelayRoutes) {
    using Route = DeviceRelay::Route;
    using Refusal = DeviceRelay::Refusal;
    DeviceRelayOptions options;
    options.strict = true;
    // Does not apply in strict mode.
    options.min_bytes = 1 << 20;
    // Device memory is not carried here.
    options.device_source = false;
    start(options);
    std::vector<char> data(4096);
    const std::vector<Slice> slices{{data.data(), data.size()}};
    Refusal why{};
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              Route::kRelay);
    // This process's own segment.
    EXPECT_EQ(requester.relay->route(requester.name, remote(0), 4096, slices),
              Route::kEngine);
    // A peer that cannot be reached.
    EXPECT_EQ(
        requester.relay->route("127.0.0.1:1", remote(0), 4096, slices, &why),
        Route::kRefuse);
    EXPECT_EQ(why, Refusal::kNoPeerRelay);
    EXPECT_EQ(requester.relay->route("", remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kOther);
    // A device buffer, with device_source off.
    requester.staging->device_address = data.data();
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kDeviceSource);
    requester.staging->device_address = nullptr;

    // A peer without a relay: its device memory is reachable, its host
    // memory is not.
    requester.relay->setPeerResolver(
        [this](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{"", {{remote(8192), 4096}}};
        });
    EXPECT_EQ(requester.relay->route(owner.name, remote(8192), 4096, slices),
              Route::kEngine);
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kNoPeerRelay);

    // A peer that failed is left alone for a while.
    connect(requester, owner);
    owner.relay->removeRegion(owner.region);
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), 4096}},
                  TransferRequest::WRITE),
              ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kPeerSuspended);

    // A stopped relay takes nothing, and device memory stays reachable.
    requester.relay->setPeerResolver(
        [this](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{owner.relay->endpoint(),
                                     {{remote(8192), 4096}}};
        });
    requester.relay->stop();
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices, &why),
              Route::kRefuse);
    EXPECT_EQ(why, Refusal::kRelayStopped);
    EXPECT_EQ(requester.relay->route(owner.name, remote(8192), 4096, slices),
              Route::kEngine);
    // Nothing is counted until a transfer is failed for it.
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 0u);
    requester.relay->refuse(Refusal::kNoPeerRelay, owner.name);
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 1u);
}

TEST_F(DeviceRelayTest, WithoutStrictTheEngineTakesWhatTheRelayDoesNot) {
    using Route = DeviceRelay::Route;
    start();
    std::vector<char> data(4096);
    const std::vector<Slice> slices{{data.data(), data.size()}};
    requester.relay->setPeerResolver(
        [](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return DeviceRelay::Peer{"", {}};
        });
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              Route::kEngine);
    EXPECT_EQ(requester.relay->route("", remote(0), 4096, slices),
              Route::kEngine);
    requester.relay->stop();
    EXPECT_EQ(requester.relay->route(owner.name, remote(0), 4096, slices),
              Route::kEngine);
}

// Host staging (tests only) finds a peer's relay in the options: a host
// buffer names none in the segment descriptors.
TEST_F(DeviceRelayTest, HostStagingFindsPeersInTheOptions) {
    DeviceRelayOptions options;
    options.slot_bytes = kSlot;
    options.same_host = true;
    options.host_staging = true;
    owner.start(options);
    ASSERT_FALSE(HasFatalFailure());
    // Without an entry the peer is not relayed to.
    {
        Node stranger;
        stranger.start(options);
        ASSERT_FALSE(HasFatalFailure());
        std::vector<char> probe(4096);
        EXPECT_FALSE(stranger.relay->eligible(owner.name, remote(0), 4096,
                                              {{probe.data(), probe.size()}}));
        stranger.stop();
    }
    options.peers = {{owner.name, owner.relay->endpoint()}};
    requester.start(options);
    ASSERT_FALSE(HasFatalFailure());

    const size_t size = 2 * kSlot + 5;
    auto data = pattern(size, 47);
    ASSERT_EQ(run({{owner.name, data.data(), remote(100), size}},
                  TransferRequest::WRITE),
              ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 100, data.data(), size), 0);
    std::vector<char> back(size);
    ASSERT_EQ(run({{owner.name, back.data(), remote(100), size}},
                  TransferRequest::READ),
              ErrorCode::OK);
    EXPECT_EQ(back, data);
    EXPECT_EQ(fallbacks, 0);
    EXPECT_EQ(owner.relay->stats().served_requests, 6u);
}

TEST(DeviceRelayStagingTest, HostStagingCanSimulateADevice) {
    char buffer[64];
    std::memset(buffer, 7, sizeof(buffer));
    auto plain = MakeHostRelayStaging(kSlot, 3);
    ASSERT_TRUE(plain);
    EXPECT_TRUE(plain->isHostMemory(buffer));
    EXPECT_FALSE(plain->isDeviceMemory(buffer));
    EXPECT_EQ(plain->deviceOf(buffer), -1);

    auto simulated = MakeHostRelayStaging(kSlot, 3, 5);
    ASSERT_TRUE(simulated);
    EXPECT_EQ(simulated->deviceId(), 3);
    EXPECT_FALSE(simulated->isHostMemory(buffer));
    EXPECT_TRUE(simulated->isDeviceMemory(buffer));
    EXPECT_EQ(simulated->deviceOf(buffer), 5);
    // The copies stay plain memory copies.
    ASSERT_TRUE(simulated->copyIn(simulated->base(), buffer, sizeof(buffer)));
    char out[64] = {};
    ASSERT_TRUE(simulated->copyOut(out, simulated->base(), sizeof(out)));
    EXPECT_EQ(std::memcmp(out, buffer, sizeof(out)), 0);
}

// The submitter sends eligible transfers through the relay and the rest, or
// what the relay gives up on, through the transfer engine.
class DeviceRelaySubmitterTest : public DeviceRelayTest {
   protected:
    std::shared_ptr<StorageBackend> backend;
    std::unique_ptr<TransferSubmitter> submitter;

    void startSubmitter(DeviceRelayOptions options = {},
                        size_t slot_bytes = kSlot) {
        start(options, 1, slot_bytes);
        submitter = std::make_unique<TransferSubmitter>(
            *requester.engine, backend, requester.name);
        submitter->setDeviceRelay(requester.relay);
    }

    void TearDown() override {
        if (requester.relay) requester.relay->stop();
        submitter.reset();
        DeviceRelayTest::TearDown();
    }

    Replica::Descriptor replica(size_t offset, size_t size) const {
        return replicaAt(owner.name, remote(offset), size);
    }

    // A replica in this client's own segment, which the submitter copies by
    // itself.
    Replica::Descriptor ownReplica(size_t offset, size_t size) const {
        return replicaAt(requester.name,
                         reinterpret_cast<uint64_t>(requester.region) + offset,
                         size);
    }

    static Replica::Descriptor replicaAt(const std::string& endpoint,
                                         uint64_t address, size_t size) {
        MemoryDescriptor memory;
        memory.buffer_descriptor.size_ = size;
        memory.buffer_descriptor.buffer_address_ = address;
        memory.buffer_descriptor.protocol_ = "tcp";
        memory.buffer_descriptor.transport_endpoint_ = endpoint;
        Replica::Descriptor descriptor;
        descriptor.descriptor_variant = memory;
        descriptor.status = ReplicaStatus::COMPLETE;
        return descriptor;
    }
};

TEST_F(DeviceRelaySubmitterTest, SourceReadyPropagatesThroughSingleWriteOnly) {
    startSubmitter();
    auto data = pattern(kSlot + 19, 89);
    std::vector<Slice> slices{{data.data(), data.size()}};
    auto put = submitter->submit(replica(0, data.size()), slices,
                                 TransferRequest::WRITE,
                                 TransferIntent::kUnspecified, true);
    ASSERT_TRUE(put);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 2u);
    std::vector<char> out(data.size());
    std::vector<Slice> back{{out.data(), out.size()}};
    auto get =
        submitter->submit(replica(0, out.size()), back, TransferRequest::READ,
                          TransferIntent::kUnspecified, true);
    ASSERT_TRUE(get);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(out, data);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 2u);
    EXPECT_EQ(owner.staging->ready_copy_in_batches, 0u);
}

TEST_F(DeviceRelaySubmitterTest, SourceReadySurvivesMixedPathBatchSplitting) {
    startSubmitter();
    auto local = pattern(4096, 92), remote_data = pattern(kSlot + 13, 93);
    std::vector<Replica::Descriptor> replicas{ownReplica(0, local.size()),
                                              replica(0, remote_data.size())};
    std::vector<std::vector<Slice>> slices{
        {{local.data(), local.size()}},
        {{remote_data.data(), remote_data.size()}}};
    auto put = submitter->submit_batch(replicas, slices, TransferRequest::WRITE,
                                       TransferIntent::kUnspecified, true);
    ASSERT_TRUE(put);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(requester.region, local.data(), local.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region, remote_data.data(), remote_data.size()),
              0);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 2u);
    EXPECT_EQ(owner.staging->ready_copy_in_batches, 0u);

    // READ must not treat its arbitrary caller destination as ready.
    std::vector<char> local_out(local.size()), remote_out(remote_data.size());
    std::vector<std::vector<Slice>> back{
        {{local_out.data(), local_out.size()}},
        {{remote_out.data(), remote_out.size()}}};
    auto get = submitter->submit_batch(replicas, back, TransferRequest::READ,
                                       TransferIntent::kUnspecified, true);
    ASSERT_TRUE(get);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(local_out, local);
    EXPECT_EQ(remote_out, remote_data);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 2u);
    EXPECT_EQ(owner.staging->ready_copy_in_batches, 0u);

    // A later ordinary batch must reestablish its usual dependencies.
    auto ordinary =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(ordinary);
    ASSERT_EQ(ordinary->get(), ErrorCode::OK);
    EXPECT_EQ(requester.staging->ready_copy_in_batches, 2u);
}

TEST_F(DeviceRelaySubmitterTest, DestinationReadyPropagatesThroughSingleRead) {
    startSubmitter();
    auto data = pattern(kSlot + 19, 103);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> out(data.size());
    std::vector<Slice> back{{out.data(), out.size()}};
    for (bool ready : {false, true, false}) {
        auto get = submitter->submit(
            replica(0, out.size()), back, TransferRequest::READ,
            TransferIntent::kForegroundGet, false, ready);
        ASSERT_TRUE(get);
        ASSERT_EQ(get->get(), ErrorCode::OK);
        EXPECT_EQ(out, data);
    }
    EXPECT_EQ(requester.staging->ready_copy_out_batches, 2u);
    EXPECT_EQ(owner.staging->ready_copy_out_batches, 0u);
}

TEST_F(DeviceRelaySubmitterTest, DestinationReadySurvivesMixedReadSplitting) {
    startSubmitter();
    auto local = pattern(4096, 105), remote_data = pattern(kSlot + 13, 106);
    std::memcpy(requester.region, local.data(), local.size());
    std::memcpy(owner.region, remote_data.data(), remote_data.size());
    std::vector<Replica::Descriptor> replicas{ownReplica(0, local.size()),
                                              replica(0, remote_data.size())};
    std::vector<char> local_out(local.size()), remote_out(remote_data.size());
    std::vector<std::vector<Slice>> back{
        {{local_out.data(), local_out.size()}},
        {{remote_out.data(), remote_out.size()}}};
    for (bool ready : {false, true, false}) {
        auto get = submitter->submit_batch(
            replicas, back, TransferRequest::READ,
            TransferIntent::kForegroundGet, false, ready);
        ASSERT_TRUE(get);
        ASSERT_EQ(get->get(), ErrorCode::OK);
        EXPECT_EQ(local_out, local);
        EXPECT_EQ(remote_out, remote_data);
    }
    EXPECT_EQ(requester.staging->ready_copy_out_batches, 2u);
    EXPECT_EQ(owner.staging->ready_copy_out_batches, 0u);
}

TEST_F(DeviceRelaySubmitterTest, PutAndGetAreRelayed) {
    startSubmitter();
    const size_t size = 2 * kSlot + 100;
    auto data = pattern(size, 11);
    std::vector<Slice> slices{{data.data(), 1000},
                              {data.data() + 1000, size - 1000}};
    auto put =
        submitter->submit(replica(8192, size), slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::DEVICE_RELAY);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 8192, data.data(), size), 0);

    std::vector<char> back(size);
    std::vector<Slice> out{{back.data(), size}};
    auto get =
        submitter->submit(replica(8192, size), out, TransferRequest::READ);
    ASSERT_TRUE(get);
    EXPECT_EQ(get->strategy(), TransferStrategy::DEVICE_RELAY);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);

    // A range inside the object.
    std::vector<char> part(5000);
    std::vector<Slice> range{{part.data(), part.size()}};
    auto read = submitter->submitRangeRead(replica(8192, size), range, 70000);
    ASSERT_TRUE(read);
    ASSERT_EQ(read->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(part.data(), data.data() + 70000, part.size()), 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 3u);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, BatchIsRelayedAsOneOperation) {
    startSubmitter();
    auto a = pattern(3000, 21), b = pattern(kSlot, 22);
    std::vector<Replica::Descriptor> replicas{replica(0, a.size()),
                                              replica(100000, b.size())};
    std::vector<std::vector<Slice>> slices{{{a.data(), a.size()}},
                                           {{b.data(), b.size()}}};
    auto put =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::DEVICE_RELAY);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, a.data(), a.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + 100000, b.data(), b.size()), 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
}

struct OpenCopyGateOnExit {
    GatedStaging* staging;
    ~OpenCopyGateOnExit() { staging->open(); }
};

// Hold completed network reads at their final requester copies. Two copies
// must arrive before either is released, using independent per-key budgets.
TEST_F(DeviceRelaySubmitterTest, GroupedReadUsesIndependentRoundBudgets) {
    DeviceRelayOptions options;
    options.max_rounds_in_flight = 1;
    options.direct = false;
    options.strict = true;
    startSubmitter(options);
    ASSERT_FALSE(HasFatalFailure());
    TransferMetric metrics;
    submitter = std::make_unique<TransferSubmitter>(*requester.engine, backend,
                                                    requester.name, &metrics);
    submitter->setDeviceRelay(requester.relay);
    const size_t count = 4;
    auto data = pattern(count * kSlot, 101);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(data.size());
    std::vector<Replica::Descriptor> replicas;
    std::vector<std::vector<Slice>> slices;
    for (size_t i = 0; i < count; ++i) {
        replicas.push_back(replica(i * kSlot, kSlot));
        // Adjacent nonempty ranges and zero-length pieces remain disjoint.
        slices.push_back({{back.data(), 0}, {back.data() + i * kSlot, kSlot}});
    }
    requester.staging->close();
    OpenCopyGateOnExit release{requester.staging};
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    auto shared = grouped->share();
    EXPECT_EQ(grouped->strategy(), TransferStrategy::DEVICE_RELAY);
    EXPECT_TRUE(requester.staging->waitForCopies(2));
    EXPECT_FALSE(grouped->isReady());
    EXPECT_FALSE(shared.isReady());
    requester.staging->open();
    EXPECT_EQ(grouped->get(), ErrorCode::OK);
    EXPECT_EQ(shared.get(), ErrorCode::OK);
    EXPECT_EQ(back, data);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.relayed_ops, count);
    EXPECT_EQ(stats.rounds, count);
    EXPECT_EQ(stats.peak_rounds_in_flight, 1u);
    EXPECT_EQ(stats.relayed_bytes, data.size());
    EXPECT_EQ(stats.fallback_ops, 0u);
    EXPECT_EQ(metrics.total_read_bytes.value(), data.size());
    EXPECT_EQ(metrics.total_write_bytes.value(), 0u);
    submitter.reset();
}

TEST_F(DeviceRelaySubmitterTest, ReadGroupsFitConfiguredSlots) {
    DeviceRelayOptions options;
    options.strict = true;
    options.max_rounds_in_flight = 1;
    options.direct = false;
    const size_t slot = kSlot / 2;
    startSubmitter(options, slot);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(requester.relay->slotBytes(), slot);
    const size_t chunk = slot / 3, count = 12;
    auto data = pattern(chunk * count, 111);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(data.size());
    std::vector<Replica::Descriptor> replicas{replica(0, 0)};
    std::vector<std::vector<Slice>> slices{{{back.data(), 0}}};
    for (size_t i = 0; i < count; ++i) {
        replicas.push_back(replica(i * chunk, chunk));
        slices.push_back({{back.data(), 0}, {back.data() + i * chunk, chunk}});
    }
    requester.staging->close();
    OpenCopyGateOnExit release{requester.staging};
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    // Four outbound slots are available at the configured half-sized slot.
    EXPECT_TRUE(requester.staging->waitForCopies(4));
    EXPECT_FALSE(grouped->isReady());
    requester.staging->open();
    ASSERT_EQ(grouped->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.relayed_ops, 4u);
    EXPECT_EQ(stats.rounds, 4u);
    EXPECT_EQ(stats.relayed_bytes, data.size());
    EXPECT_EQ(stats.peak_rounds_in_flight, 1u);
    EXPECT_EQ(stats.fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, OversizedReadReplicaRetainsItsOwnOperation) {
    const size_t slot = kSlot / 2;
    startSubmitter({}, slot);
    ASSERT_FALSE(HasFatalFailure());
    const std::vector<size_t> lengths{slot / 3, slot + 7, slot / 3};
    const size_t bytes = lengths[0] + lengths[1] + lengths[2];
    auto data = pattern(bytes, 112);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(bytes);
    std::vector<Replica::Descriptor> replicas;
    std::vector<std::vector<Slice>> slices;
    size_t offset = 0;
    for (const size_t length : lengths) {
        replicas.push_back(replica(offset, length));
        slices.push_back({{back.data() + offset, length}});
        offset += length;
    }
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    ASSERT_EQ(grouped->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 3u);
    EXPECT_EQ(requester.relay->stats().rounds, 4u);
}

TEST_F(DeviceRelaySubmitterTest, ReadGroupsRespectEndpointBoundaries) {
    DeviceRelayOptions options;
    options.slot_bytes = kSlot;
    options.same_host = true;
    options.strict = true;
    startSubmitter(options);
    ASSERT_FALSE(HasFatalFailure());
    Node extra;
    extra.start(options);
    connect(extra, requester);
    struct StopNodeOnExit {
        Node* node;
        ~StopNodeOnExit() { node->stop(); }
    } stop_extra{&extra};
    ASSERT_FALSE(HasFatalFailure());
    requester.relay->setPeerResolver(
        [&](const std::string& peer) -> std::optional<DeviceRelay::Peer> {
            if (peer == owner.name)
                return DeviceRelay::Peer{owner.relay->endpoint(), {}};
            if (peer == extra.name)
                return DeviceRelay::Peer{extra.relay->endpoint(), {}};
            return std::nullopt;
        });
    auto data = pattern(kSlot, 113);
    std::memcpy(owner.region, data.data(), data.size());
    std::memcpy(extra.region, data.data(), data.size());
    std::vector<char> back(data.size());
    const size_t chunk = kSlot / 4;
    std::vector<Replica::Descriptor> replicas;
    std::vector<std::vector<Slice>> slices;
    for (size_t i = 0; i < 4; ++i) {
        const Node& source = (i == 1 || i == 2) ? extra : owner;
        replicas.push_back(replicaAt(
            source.name, reinterpret_cast<uint64_t>(source.region) + i * chunk,
            chunk));
        slices.push_back({{back.data() + i * chunk, chunk}});
    }
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    ASSERT_EQ(grouped->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 3u);
    EXPECT_EQ(requester.relay->stats().rounds, 3u);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, SplitReadGroupFailureWaitsForOtherGroups) {
    DeviceRelayOptions options;
    options.strict = true;
    startSubmitter(options);
    ASSERT_FALSE(HasFatalFailure());
    const size_t chunk = kSlot / 2;
    auto data = pattern(4 * chunk, 114);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(data.size());
    std::vector<Replica::Descriptor> replicas;
    std::vector<std::vector<Slice>> slices;
    for (size_t i = 0; i < 4; ++i) {
        replicas.push_back(replica(i * chunk, chunk));
        slices.push_back({{back.data() + i * chunk, chunk}});
    }
    requester.staging->failed_copy_out = back.data();
    requester.staging->held_copy_out = back.data() + 2 * chunk;
    requester.staging->close();
    OpenCopyGateOnExit release{requester.staging};
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    auto shared = grouped->share();
    EXPECT_TRUE(requester.staging->waitForCopies(2));
    EXPECT_FALSE(grouped->isReady());
    auto waiter = std::async(std::launch::async, [&] { return shared.get(); });
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout);
    requester.staging->open();
    const auto result = waiter.get();
    EXPECT_NE(result, ErrorCode::OK);
    EXPECT_EQ(grouped->get(), result);
    EXPECT_EQ(std::memcmp(back.data() + 2 * chunk, data.data() + 2 * chunk,
                          2 * chunk),
              0);
    EXPECT_EQ(requester.relay->stats().failed_ops, 1u);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, EmptyReadBatchKeepsEngineBehavior) {
    startSubmitter();
    ASSERT_FALSE(HasFatalFailure());
    std::vector<Replica::Descriptor> replicas;
    std::vector<std::vector<Slice>> slices;
    auto empty =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(empty);
    EXPECT_EQ(empty->strategy(), TransferStrategy::TRANSFER_ENGINE);
    EXPECT_EQ(empty->get(), ErrorCode::OK);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, SplitReadFailureWaitsForOtherChildren) {
    DeviceRelayOptions options;
    options.strict = true;
    options.max_rounds_in_flight = 1;
    options.direct = false;
    startSubmitter(options);
    ASSERT_FALSE(HasFatalFailure());
    auto data = pattern(2 * kSlot, 102);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(data.size());
    std::vector<Replica::Descriptor> replicas{replica(0, kSlot),
                                              replica(kSlot, kSlot)};
    std::vector<std::vector<Slice>> slices{{{back.data(), kSlot}},
                                           {{back.data() + kSlot, kSlot}}};
    requester.staging->failed_copy_out = back.data();
    requester.staging->held_copy_out = back.data() + kSlot;
    requester.staging->close();
    OpenCopyGateOnExit release{requester.staging};
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    auto shared = grouped->share();
    EXPECT_TRUE(requester.staging->waitForCopies(2));
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (requester.relay->stats().failed_ops == 0 &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_EQ(requester.relay->stats().failed_ops, 1u);
    EXPECT_FALSE(grouped->isReady());
    EXPECT_FALSE(shared.isReady());
    auto waiter = std::async(std::launch::async, [&] { return shared.get(); });
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout);
    requester.staging->open();
    const auto result = waiter.get();
    EXPECT_NE(result, ErrorCode::OK);
    EXPECT_EQ(grouped->get(), result);
    EXPECT_EQ(shared.get(), result);
    EXPECT_EQ(std::memcmp(back.data() + kSlot, data.data() + kSlot, kSlot), 0);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, SplitReadSubmissionFailureDrainsChildren) {
    startSubmitter();
    ASSERT_FALSE(HasFatalFailure());
    auto data = pattern(2 * kSlot, 103);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(data.size()), lost(100);
    std::vector<Replica::Descriptor> replicas{
        replica(0, kSlot), replica(kSlot, kSlot),
        replicaAt("127.0.0.1:1", 4096, lost.size())};
    std::vector<std::vector<Slice>> slices{{{back.data(), kSlot}},
                                           {{back.data() + kSlot, kSlot}},
                                           {{lost.data(), lost.size()}}};
    requester.staging->close();
    OpenCopyGateOnExit release{requester.staging};
    auto waiter = std::async(std::launch::async, [&] {
        return submitter->submit_batch(replicas, slices, TransferRequest::READ);
    });
    EXPECT_TRUE(requester.staging->waitForCopies(2));
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout);
    requester.staging->open();
    EXPECT_FALSE(waiter.get());
    EXPECT_EQ(back, data);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 2u);
}

TEST_F(DeviceRelaySubmitterTest, SplitReadRoutesEachReplicaOnce) {
    DeviceRelayOptions options;
    options.peer_retry = std::chrono::milliseconds(0);
    startSubmitter(options);
    ASSERT_FALSE(HasFatalFailure());
    std::atomic<int> lookups{0};
    requester.relay->setPeerResolver(
        [&](const std::string& peer) -> std::optional<DeviceRelay::Peer> {
            if (peer != owner.name) return std::nullopt;
            ++lookups;
            return DeviceRelay::Peer{owner.relay->endpoint(), {}};
        });
    auto data = pattern(2 * kSlot, 104);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(data.size());
    std::vector<Replica::Descriptor> replicas{replica(0, kSlot),
                                              replica(kSlot, kSlot)};
    std::vector<std::vector<Slice>> slices{{{back.data(), kSlot}},
                                           {{back.data() + kSlot, kSlot}}};
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    ASSERT_EQ(grouped->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);
    // One lookup per replica during routing, plus one per relay round.
    EXPECT_EQ(lookups, 4);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 2u);
}

TEST_F(DeviceRelaySubmitterTest, OverlappingReadDestinationsStayGrouped) {
    DeviceRelayOptions options;
    options.max_rounds_in_flight = 1;
    startSubmitter(options);
    ASSERT_FALSE(HasFatalFailure());
    auto data = pattern(2 * kSlot, 105);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(kSlot);
    std::vector<Replica::Descriptor> replicas{replica(0, kSlot),
                                              replica(kSlot, kSlot)};
    std::vector<std::vector<Slice>> slices{{{back.data(), kSlot}},
                                           {{back.data(), kSlot}}};
    requester.staging->close();
    OpenCopyGateOnExit release{requester.staging};
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    EXPECT_TRUE(requester.staging->waitForCopies(1));
    EXPECT_FALSE(
        requester.staging->waitForCopies(2, std::chrono::milliseconds(100)));
    requester.staging->open();
    ASSERT_EQ(grouped->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(back.data(), data.data() + kSlot, kSlot), 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
}

class TransferTraceSink final : public google::LogSink {
   public:
    TransferTraceSink() { google::AddLogSink(this); }
    ~TransferTraceSink() override { google::RemoveLogSink(this); }
    void send(google::LogSeverity, const char*, const char*, int,
              const std::tm*, const char* message, size_t length) override {
        const std::string text(message, length);
        const auto at = text.find("[STORE-TRANSFER-TRACE] ");
        if (at == std::string::npos) return;
        const auto json = text.substr(at + 23);
        Json::Value record;
        Json::CharReaderBuilder builder;
        std::string errors;
        const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
        if (!reader->parse(json.data(), json.data() + json.size(), &record,
                           &errors))
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        records_.push_back(std::move(record));
        cv_.notify_all();
    }
    bool waitForRecords(size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(10),
                            [&] { return records_.size() >= count; });
    }
    std::vector<Json::Value> records() {
        std::lock_guard<std::mutex> lock(mutex_);
        return records_;
    }

   private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Json::Value> records_;
};

TEST_F(DeviceRelaySubmitterTest, SplitReadTracesParentAndChildrenOnce) {
    if (!transfer_trace::GetConfig().enabled ||
        transfer_trace::GetConfig().slow_ns != 0)
        GTEST_SKIP() << "Requires MC_STORE_TRANSFER_TRACE=1 and "
                        "MC_STORE_TRANSFER_TRACE_SLOW_US=0";
    startSubmitter();
    ASSERT_FALSE(HasFatalFailure());
    TransferTraceSink sink;
    auto data = pattern(2 * kSlot, 106);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> back(data.size());
    std::vector<Replica::Descriptor> replicas{replica(0, kSlot),
                                              replica(kSlot, kSlot)};
    std::vector<std::vector<Slice>> slices{{{back.data(), kSlot}},
                                           {{back.data() + kSlot, kSlot}}};
    auto grouped =
        submitter->submit_batch(replicas, slices, TransferRequest::READ);
    ASSERT_TRUE(grouped);
    auto shared = grouped->share();
    ASSERT_EQ(grouped->get(), ErrorCode::OK);
    ASSERT_EQ(shared.get(), ErrorCode::OK);
    EXPECT_TRUE(shared.isReady());
    // Publication wakes consumers before the worker emits its diagnostic.
    ASSERT_TRUE(sink.waitForRecords(3));
    EXPECT_EQ(shared.get(), ErrorCode::OK);
    const auto records = sink.records();
    ASSERT_EQ(records.size(), 3u);
    uint64_t parent = 0, child_bytes = 0;
    for (const auto& record : records) {
        EXPECT_EQ(record["op"].asString(), "READ");
        EXPECT_EQ(record["event"].asString(), "result_published");
        EXPECT_EQ(record["error_code"].asInt(), 0);
        if (record["path"].asString() == "SPLIT") {
            EXPECT_EQ(record["bytes"].asUInt64(), data.size());
            EXPECT_EQ(record["parent_task_id"].asUInt64(), 0u);
            parent = record["task_id"].asUInt64();
        }
    }
    ASSERT_NE(parent, 0u);
    for (const auto& record : records) {
        if (record["task_id"].asUInt64() == parent) continue;
        EXPECT_EQ(record["path"].asString(), "DEVICE_RELAY");
        EXPECT_EQ(record["parent_task_id"].asUInt64(), parent);
        child_bytes += record["bytes"].asUInt64();
    }
    EXPECT_EQ(child_bytes, data.size());
}

TEST_F(DeviceRelaySubmitterTest, ReadBatchesOnLocalAndEnginePathsStayGrouped) {
    if (!transfer_trace::GetConfig().enabled ||
        transfer_trace::GetConfig().slow_ns != 0)
        GTEST_SKIP() << "Requires MC_STORE_TRANSFER_TRACE=1 and "
                        "MC_STORE_TRANSFER_TRACE_SLOW_US=0";
    startSubmitter();
    ASSERT_FALSE(HasFatalFailure());
    auto data = pattern(2 * kSlot, 107);
    std::memcpy(owner.region, data.data(), data.size());
    std::memcpy(requester.region, data.data(), data.size());
    std::vector<char> back(data.size());
    std::vector<std::vector<Slice>> slices{{{back.data(), kSlot}},
                                           {{back.data() + kSlot, kSlot}}};
    requester.relay->setPeerResolver(
        [](const std::string&) -> std::optional<DeviceRelay::Peer> {
            return std::nullopt;
        });
    TransferTraceSink sink;
    for (const bool local : {true, false}) {
        std::fill(back.begin(), back.end(), 0);
        std::vector<Replica::Descriptor> replicas;
        for (size_t i = 0; i < 2; ++i)
            replicas.push_back(local ? ownReplica(i * kSlot, kSlot)
                                     : replica(i * kSlot, kSlot));
        auto grouped =
            submitter->submit_batch(replicas, slices, TransferRequest::READ);
        ASSERT_TRUE(grouped);
        EXPECT_EQ(grouped->strategy(), local
                                           ? TransferStrategy::LOCAL_MEMCPY
                                           : TransferStrategy::TRANSFER_ENGINE);
        ASSERT_EQ(grouped->get(), ErrorCode::OK);
        EXPECT_EQ(back, data);
    }
    ASSERT_TRUE(sink.waitForRecords(2));
    const auto records = sink.records();
    ASSERT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0]["path"].asString(), "LOCAL_MEMCPY");
    EXPECT_EQ(records[1]["path"].asString(), "TRANSFER_ENGINE");
    for (const auto& record : records)
        EXPECT_EQ(record["parent_task_id"].asUInt64(), 0u);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, RejectedTransferFinishesOnTheEngine) {
    startSubmitter();
    // Registered with the engine, yet not a region the relay serves.
    owner.relay->removeRegion(owner.region);
    auto data = pattern(kSlot + 5, 31);
    std::vector<Slice> slices{{data.data(), data.size()}};
    auto put = submitter->submit(replica(4096, data.size()), slices,
                                 TransferRequest::WRITE);
    ASSERT_TRUE(put);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + 4096, data.data(), data.size()), 0);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 1u);
    // Both rounds may have been on their way before the first was refused.
    const uint64_t rejected = owner.relay->stats().rejected_requests;
    EXPECT_GE(rejected, 1u);
    EXPECT_LE(rejected, 2u);

    // With the peer set aside, the next transfer goes straight to the engine.
    std::vector<char> back(data.size());
    std::vector<Slice> out{{back.data(), back.size()}};
    auto get = submitter->submit(replica(4096, data.size()), out,
                                 TransferRequest::READ);
    ASSERT_TRUE(get);
    EXPECT_EQ(get->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(back, data);
    EXPECT_EQ(owner.relay->stats().rejected_requests, rejected);
}

class DeviceRelayStoppedSubmitterTest
    : public DeviceRelaySubmitterTest,
      public ::testing::WithParamInterface<
          std::tuple<bool, bool, TransferRequest::OpCode>> {};

TEST_P(DeviceRelayStoppedSubmitterTest, StopAfterRoutingRespectsStrictMode) {
    const auto [strict, batch, opcode] = GetParam();
    DeviceRelayOptions options;
    options.strict = strict;
    startSubmitter(options);
    ASSERT_FALSE(HasFatalFailure());

    auto data = pattern(4096, 71);
    const auto expected = data;
    if (opcode == TransferRequest::READ) {
        std::memcpy(owner.region, data.data(), data.size());
        std::fill(data.begin(), data.end(), 0);
    }
    // The last eligibility check runs after the route has checked whether
    // the relay is stopped. Stop here to reject submission deterministically.
    int host_checks = 0;
    requester.staging->on_host_check = [&] {
        if (++host_checks == (batch ? 2 : 1)) requester.relay->stop();
    };

    std::optional<TransferFuture> future;
    if (batch) {
        std::vector<Replica::Descriptor> replicas{
            replica(0, data.size() / 2),
            replica(data.size() / 2, data.size() / 2)};
        std::vector<std::vector<Slice>> slices{
            {{data.data(), data.size() / 2}},
            {{data.data() + data.size() / 2, data.size() / 2}}};
        future = submitter->submit_batch(replicas, slices, opcode);
    } else {
        std::vector<Slice> slices{{data.data(), data.size()}};
        future = submitter->submit(replica(0, data.size()), slices, opcode);
    }
    requester.staging->on_host_check = {};
    EXPECT_EQ(host_checks, batch ? 2 : 1);
    ASSERT_TRUE(future);
    EXPECT_EQ(future->strategy(), strict ? TransferStrategy::DEVICE_RELAY
                                         : TransferStrategy::TRANSFER_ENGINE);
    EXPECT_EQ(future->get(),
              strict ? ErrorCode::UNAVAILABLE_IN_CURRENT_MODE : ErrorCode::OK);
    const auto* destination =
        opcode == TransferRequest::READ ? data.data() : owner.region;
    if (strict) {
        EXPECT_TRUE(std::all_of(destination, destination + data.size(),
                                [](char byte) { return byte == 0; }));
        EXPECT_EQ(requester.relay->stats().refused.relay_stopped, 1u);
    } else {
        EXPECT_EQ(std::memcmp(destination, expected.data(), data.size()), 0);
    }
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
    EXPECT_EQ(owner.relay->stats().served_requests, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    ReadWriteSingleAndBatch, DeviceRelayStoppedSubmitterTest,
    ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                       ::testing::Values(TransferRequest::READ,
                                         TransferRequest::WRITE)));

// Tiered placement spreads the replicas of one batch: this client's own
// segment, a host segment of the peer, device memory of the peer. Each part
// takes its own path and the batch completes as one.
TEST_F(DeviceRelaySubmitterTest, MixedBatchTakesEachReplicaItsOwnWay) {
    startSubmitter();
    // The upper half of the peer's region stands for its device memory,
    // which the device transport reaches in one hop.
    requester.relay->setPeerResolver(
        [this](const std::string& peer) -> std::optional<DeviceRelay::Peer> {
            if (peer != owner.name) return std::nullopt;
            return DeviceRelay::Peer{owner.relay->endpoint(),
                                     {{remote(kRegion / 2), kRegion / 2}}};
        });
    auto own = pattern(5000, 51), dram = pattern(kSlot + 7, 52),
         hbm = pattern(3000, 53);
    std::vector<Replica::Descriptor> replicas{ownReplica(100, own.size()),
                                              replica(0, dram.size()),
                                              replica(kRegion / 2, hbm.size())};
    std::vector<std::vector<Slice>> slices{{{own.data(), own.size()}},
                                           {{dram.data(), dram.size()}},
                                           {{hbm.data(), hbm.size()}}};
    auto put =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    // Parts of three strategies: reported as the transfer engine's.
    EXPECT_EQ(put->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(requester.region + 100, own.data(), own.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region, dram.data(), dram.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + kRegion / 2, hbm.data(), hbm.size()),
              0);
    // Only the peer's host memory went through the relay.
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
    EXPECT_EQ(requester.relay->stats().relayed_bytes, dram.size());

    std::vector<char> own2(own.size()), dram2(dram.size()), hbm2(hbm.size());
    std::vector<std::vector<Slice>> out{{{own2.data(), own2.size()}},
                                        {{dram2.data(), dram2.size()}},
                                        {{hbm2.data(), hbm2.size()}}};
    auto get = submitter->submit_batch(replicas, out, TransferRequest::READ);
    ASSERT_TRUE(get);
    ASSERT_EQ(get->get(), ErrorCode::OK);
    EXPECT_EQ(own2, own);
    EXPECT_EQ(dram2, dram);
    EXPECT_EQ(hbm2, hbm);
    auto stats = requester.relay->stats();
    EXPECT_EQ(stats.relayed_ops, 2u);
    EXPECT_EQ(stats.relayed_bytes, 2 * dram.size());
    EXPECT_EQ(stats.fallback_ops, 0u);

    // Alone, a replica in the peer's device memory goes to the engine.
    std::vector<char> hbm3(hbm.size());
    std::vector<Slice> single{{hbm3.data(), hbm3.size()}};
    auto direct = submitter->submit(replica(kRegion / 2, hbm.size()), single,
                                    TransferRequest::READ);
    ASSERT_TRUE(direct);
    EXPECT_EQ(direct->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(direct->get(), ErrorCode::OK);
    EXPECT_EQ(hbm3, hbm);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 2u);
}

// A cut batch is not atomic. When a later part cannot be submitted, the
// parts submitted before are waited for before the batch fails: none of
// them still uses the caller's memory, and what they moved stays moved.
TEST_F(DeviceRelaySubmitterTest,
       CutBatchThatCannotBeSubmittedWaitsForItsParts) {
    startSubmitter();
    auto own = pattern(5000, 64), dram = pattern(kSlot + 9, 65),
         lost = pattern(100, 66);
    // The last replica names a segment that cannot be opened: its part, the
    // transfer engine's, comes last and fails to submit.
    std::vector<Replica::Descriptor> replicas{
        ownReplica(0, own.size()), replica(0, dram.size()),
        replicaAt("127.0.0.1:1", 4096, lost.size())};
    std::vector<std::vector<Slice>> slices{{{own.data(), own.size()}},
                                           {{dram.data(), dram.size()}},
                                           {{lost.data(), lost.size()}}};
    EXPECT_FALSE(
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE));
    // Done by the time the batch failed.
    EXPECT_EQ(std::memcmp(requester.region, own.data(), own.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region, dram.data(), dram.size()), 0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
}

// A cut batch routes each replica once: its parts are not routed again.
TEST_F(DeviceRelaySubmitterTest, CutBatchRoutesEachReplicaOnce) {
    DeviceRelayOptions options;
    // Every route, and every round, looks the peer up.
    options.peer_retry = std::chrono::milliseconds(0);
    startSubmitter(options);
    std::atomic<int> lookups{0};
    requester.relay->setPeerResolver(
        [&](const std::string& peer) -> std::optional<DeviceRelay::Peer> {
            if (peer != owner.name) return std::nullopt;
            ++lookups;
            return DeviceRelay::Peer{owner.relay->endpoint(),
                                     {{remote(kRegion / 2), kRegion / 2}},
                                     {}};
        });
    auto own = pattern(5000, 56), dram = pattern(3000, 57),
         hbm = pattern(2000, 58);
    std::vector<Replica::Descriptor> replicas{ownReplica(100, own.size()),
                                              replica(0, dram.size()),
                                              replica(kRegion / 2, hbm.size())};
    std::vector<std::vector<Slice>> slices{{{own.data(), own.size()}},
                                           {{dram.data(), dram.size()}},
                                           {{hbm.data(), hbm.size()}}};
    auto put =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, dram.data(), dram.size()), 0);
    EXPECT_EQ(std::memcmp(owner.region + kRegion / 2, hbm.data(), hbm.size()),
              0);
    // Routing the host replica and the device one, and the relay's round.
    EXPECT_EQ(lookups, 3);
}

// A batch whose replicas all take one path stays one batch.
TEST_F(DeviceRelaySubmitterTest, BatchOnOnePathIsNotCut) {
    startSubmitter();
    auto own = pattern(4000, 54), more = pattern(5000, 55);
    std::vector<Replica::Descriptor> replicas{ownReplica(0, own.size()),
                                              ownReplica(8192, more.size())};
    std::vector<std::vector<Slice>> slices{{{own.data(), own.size()}},
                                           {{more.data(), more.size()}}};
    auto put =
        submitter->submit_batch(replicas, slices, TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::LOCAL_MEMCPY);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(requester.region, own.data(), own.size()), 0);
    EXPECT_EQ(std::memcmp(requester.region + 8192, more.data(), more.size()),
              0);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
}

// The peer runs no relay: its host memory is only reachable through the
// engine, and its device memory directly.
DeviceRelay::PeerResolver NoRelayAt(const std::string& name,
                                    uint64_t device_base,
                                    uint64_t device_size) {
    return [=](const std::string& peer) -> std::optional<DeviceRelay::Peer> {
        if (peer != name) return std::nullopt;
        return DeviceRelay::Peer{"", {{device_base, device_size}}};
    };
}

TEST_F(DeviceRelaySubmitterTest, StrictRelayKeepsHostMemoryOffTheEngine) {
    DeviceRelayOptions options;
    options.strict = true;
    startSubmitter(options);
    requester.relay->setPeerResolver(
        NoRelayAt(owner.name, remote(kRegion / 2), kRegion / 2));
    auto data = pattern(5000, 62);
    const std::vector<char> untouched(data.size(), 0);
    std::vector<Slice> slices{{data.data(), data.size()}};

    // Host memory of the peer: refused, nothing written.
    auto put = submitter->submit(replica(0, data.size()), slices,
                                 TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(std::vector<char>(owner.region, owner.region + data.size()),
              untouched);
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 1u);

    // Device memory of the peer goes straight to the engine as ever.
    auto direct = submitter->submit(replica(kRegion / 2, data.size()), slices,
                                    TransferRequest::WRITE);
    ASSERT_TRUE(direct);
    EXPECT_EQ(direct->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(direct->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region + kRegion / 2, data.data(), data.size()),
              0);

    // A batch with one part out of reach fails as a whole, before any of
    // it moves: the client's own segment is not written either.
    std::vector<Replica::Descriptor> replicas{ownReplica(0, data.size()),
                                              replica(8192, data.size())};
    std::vector<std::vector<Slice>> batch{{{data.data(), data.size()}},
                                          {{data.data(), data.size()}}};
    auto both =
        submitter->submit_batch(replicas, batch, TransferRequest::WRITE);
    ASSERT_TRUE(both);
    EXPECT_EQ(both->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(
        std::vector<char>(requester.region, requester.region + data.size()),
        untouched);
    EXPECT_EQ(requester.relay->stats().refused.no_peer_relay, 2u);

    // A relay that gives up does not fall back either.
    connect(requester, owner);
    owner.relay->removeRegion(owner.region);
    auto refused = submitter->submit(replica(4096, data.size()), slices,
                                     TransferRequest::WRITE);
    ASSERT_TRUE(refused);
    EXPECT_EQ(refused->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(std::vector<char>(owner.region + 4096,
                                owner.region + 4096 + data.size()),
              untouched);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.refused.relay_failed, 1u);
    EXPECT_EQ(stats.fallback_ops, 0u);
}

TEST_F(DeviceRelaySubmitterTest, WithoutStrictTheEngineTakesHostMemory) {
    startSubmitter();
    requester.relay->setPeerResolver(
        NoRelayAt(owner.name, remote(kRegion / 2), kRegion / 2));
    auto data = pattern(5000, 63);
    std::vector<Slice> slices{{data.data(), data.size()}};
    auto put = submitter->submit(replica(0, data.size()), slices,
                                 TransferRequest::WRITE);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->strategy(), TransferStrategy::TRANSFER_ENGINE);
    ASSERT_EQ(put->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    EXPECT_EQ(requester.relay->stats().refused.total(), 0u);
}

// Reads of SSD objects from the staging buffer of the client that loaded
// them. The owner's region stands for that buffer.
class OffloadRelayTest : public DeviceRelaySubmitterTest {
   protected:
    static constexpr auto kAccess = OffloadBufferAccess::kTransferEngine;

    std::optional<TransferFuture> read(
        const std::vector<uint64_t>& pointers,
        const std::vector<std::vector<Slice>>& slices, bool relayable) {
        std::vector<std::string> keys;
        std::unordered_map<std::string, std::vector<Slice>> objects;
        for (size_t i = 0; i < slices.size(); ++i) {
            keys.push_back("key" + std::to_string(i));
            objects[keys.back()] = slices[i];
        }
        return submitter->submit_batch_get_offload_object(
            owner.name, keys, pointers, objects, kAccess,
            TransferIntent::kForegroundGet, relayable);
    }

    static DeviceRelayOptions strict(bool on = true) {
        DeviceRelayOptions options;
        options.strict = on;
        return options;
    }
};

TEST_F(OffloadRelayTest, ReadsStagedObjectsAsOneOperation) {
    startSubmitter(strict());
    const auto data = pattern(3 * kSlot, 120);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> out(data.size(), 0);
    // Several slots, an empty slice without memory, and an empty object.
    auto future =
        read({remote(0), remote(2 * kSlot + 5), remote(0)},
             {{{out.data(), 100}, {nullptr, 0}, {out.data() + 100, 2 * kSlot}},
              {{out.data() + 2 * kSlot + 105, 3000}},
              {}},
             true);
    ASSERT_TRUE(future);
    EXPECT_EQ(future->strategy(), TransferStrategy::DEVICE_RELAY);
    ASSERT_EQ(future->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(out.data(), data.data(), 2 * kSlot + 100), 0);
    EXPECT_EQ(std::memcmp(out.data() + 2 * kSlot + 105,
                          data.data() + 2 * kSlot + 5, 3000),
              0);
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.relayed_ops, 1u);
    EXPECT_EQ(stats.relayed_bytes, 2 * kSlot + 3100);
    EXPECT_EQ(stats.refused.total(), 0u);
}

// An owner that does not relay its staging is not asked to: a refusal would
// set its relay aside, and with it the way to its DRAM.
TEST_F(OffloadRelayTest, OwnerThatDoesNotRelayKeepsItsDramReachable) {
    startSubmitter(strict());
    const auto data = pattern(4096, 121);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> out(data.size(), 0);
    auto refused = read({remote(0)}, {{{out.data(), out.size()}}}, false);
    ASSERT_TRUE(refused);
    EXPECT_EQ(refused->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(out, std::vector<char>(out.size(), 0));
    EXPECT_EQ(owner.relay->stats().rejected_requests, 0u);

    std::vector<Slice> slices{{out.data(), out.size()}};
    auto dram = submitter->submit(replica(0, out.size()), slices,
                                  TransferRequest::READ);
    ASSERT_TRUE(dram);
    EXPECT_EQ(dram->get(), ErrorCode::OK);
    EXPECT_EQ(out, data);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
}

TEST_F(OffloadRelayTest, WithoutStrictTheEngineTakesWhatIsNotRelayed) {
    startSubmitter();
    const auto data = pattern(4096, 122);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> out(data.size(), 0);
    auto future = read({remote(0)}, {{{out.data(), out.size()}}}, false);
    ASSERT_TRUE(future);
    EXPECT_EQ(future->strategy(), TransferStrategy::TRANSFER_ENGINE);
    EXPECT_EQ(future->get(), ErrorCode::OK);
    EXPECT_EQ(out, data);

    // The relay gives up: redone on the engine.
    owner.relay->removeRegion(owner.region);
    std::fill(out.begin(), out.end(), 0);
    auto redone = read({remote(0)}, {{{out.data(), out.size()}}}, true);
    ASSERT_TRUE(redone);
    EXPECT_EQ(redone->strategy(), TransferStrategy::DEVICE_RELAY);
    EXPECT_EQ(redone->get(), ErrorCode::OK);
    EXPECT_EQ(out, data);
    EXPECT_EQ(requester.relay->stats().fallback_ops, 1u);
    // The peer is set aside now: straight to the engine.
    auto direct = read({remote(0)}, {{{out.data(), out.size()}}}, true);
    ASSERT_TRUE(direct);
    EXPECT_EQ(direct->strategy(), TransferStrategy::TRANSFER_ENGINE);
    EXPECT_EQ(direct->get(), ErrorCode::OK);
}

TEST_F(OffloadRelayTest, StrictFailureStaysOffTheEngine) {
    startSubmitter(strict());
    std::memset(owner.region, 1, 4096);
    owner.relay->removeRegion(owner.region);
    std::vector<char> out(4096, 0);
    for (int i = 0; i < 2; ++i) {  // failed by the owner, then set aside
        auto future = read({remote(0)}, {{{out.data(), out.size()}}}, true);
        ASSERT_TRUE(future);
        EXPECT_EQ(future->get(), ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    }
    EXPECT_EQ(out, std::vector<char>(4096, 0));
    const auto stats = requester.relay->stats();
    EXPECT_EQ(stats.refused.relay_failed, 1u);
    EXPECT_EQ(stats.refused.peer_suspended, 1u);
    EXPECT_EQ(stats.fallback_ops, 0u);
}

TEST_F(OffloadRelayTest, BadRangesFailBeforeAnythingMoves) {
    startSubmitter(strict());
    std::memset(owner.region, 1, 4096);
    std::vector<char> out(4096, 0);
    EXPECT_FALSE(read({remote(0), UINT64_MAX - 7},
                      {{{out.data(), 64}}, {{out.data() + 64, 64}}}, true));
    EXPECT_FALSE(read({remote(0), remote(0)},
                      {{{out.data(), 64}}, {{nullptr, 64}}}, true));
    EXPECT_EQ(out, std::vector<char>(4096, 0));
    EXPECT_EQ(requester.relay->stats().relayed_ops, 0u);
}

TEST_F(OffloadRelayTest, ReadsScatteredRanges) {
    startSubmitter(strict());
    const auto data = pattern(kSlot, 123);
    std::memcpy(owner.region, data.data(), data.size());
    std::vector<char> out(1000, 0);
    const std::vector<size_t> local{0, 500}, from{4000, 7}, lengths{300, 200};
    TransferEngine::ScatterTransferRange range{
        .opcode = TransferRequest::READ,
        .remote_segment = owner.name,
        .remote_base_offset = remote(100),
        .remote_size = 5000,
        .local_buffer = out.data(),
        .local_capacity = out.size(),
        .local_offsets = local,
        .remote_offsets = from,
        .lengths = lengths,
        .on_fragment_complete = {},
    };
    auto future = submitter->submitOffloadRanges(owner.name, {range});
    ASSERT_TRUE(future);
    ASSERT_EQ(future->get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(out.data(), data.data() + 4100, 300), 0);
    EXPECT_EQ(std::memcmp(out.data() + 500, data.data() + 107, 200), 0);
    EXPECT_EQ(std::vector<char>(out.begin() + 300, out.begin() + 500),
              std::vector<char>(200, 0));

    // Past the object, although inside the region.
    range.remote_size = 4299;
    EXPECT_FALSE(submitter->submitOffloadRanges(owner.name, {range}));
    range.remote_size = 5000;
    range.local_capacity = 699;
    EXPECT_FALSE(submitter->submitOffloadRanges(owner.name, {range}));
    EXPECT_EQ(requester.relay->stats().relayed_ops, 1u);
}

TEST(DeviceRelayConfigTest, ReadsTheEnvironment) {
    for (const char* name :
         {"MC_STORE_DEVICE_RELAY_SIZE_MB", "MC_STORE_DEVICE_RELAY_SLOT_MB",
          "MC_STORE_DEVICE_RELAY_DEVICES", "MC_STORE_DEVICE_RELAY_SAME_HOST",
          "MC_STORE_DEVICE_RELAY_MIN_BYTES"})
        unsetenv(name);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u);

    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "256", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.staging_bytes, 256ull << 20);
    EXPECT_EQ(config.slot_bytes, 16ull << 20);
    // Every device the process sees.
    EXPECT_TRUE(config.devices.empty());
    EXPECT_FALSE(config.same_host);
    EXPECT_EQ(config.min_bytes, 0u);

    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "64", 1);
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", "3, 0,3", 1);
    setenv("MC_STORE_DEVICE_RELAY_SAME_HOST", "1", 1);
    setenv("MC_STORE_DEVICE_RELAY_MIN_BYTES", "65536", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.slot_bytes, 64ull << 20);
    EXPECT_EQ(config.devices, (std::vector<int32_t>{3, 0}));
    EXPECT_TRUE(config.same_host);
    EXPECT_EQ(config.min_bytes, 65536u);

    // A list that cannot be read turns the relay off rather than on for
    // devices nobody asked for.
    for (const char* devices : {"0,x", "-1", "1,,2", "0;1"}) {
        setenv("MC_STORE_DEVICE_RELAY_DEVICES", devices, 1);
        EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u)
            << devices;
    }
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", " ", 1);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 256ull << 20);

    // One slot cannot serve both roles.
    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "200", 1);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u);
    for (const char* name :
         {"MC_STORE_DEVICE_RELAY_SIZE_MB", "MC_STORE_DEVICE_RELAY_SLOT_MB",
          "MC_STORE_DEVICE_RELAY_DEVICES", "MC_STORE_DEVICE_RELAY_SAME_HOST",
          "MC_STORE_DEVICE_RELAY_MIN_BYTES"})
        unsetenv(name);
}

constexpr const char* kRelayVariables[] = {
    "MC_STORE_DEVICE_RELAY_SIZE_MB",
    "MC_STORE_DEVICE_RELAY_SLOT_MB",
    "MC_STORE_DEVICE_RELAY_DEVICES",
    "MC_STORE_DEVICE_RELAY_SAME_HOST",
    "MC_STORE_DEVICE_RELAY_MIN_BYTES",
    "MC_STORE_DEVICE_RELAY_DEVICE_SOURCE",
    "MC_STORE_DEVICE_RELAY_ONE_HOP",
    "MC_STORE_DEVICE_RELAY_OWNER_ONE_HOP_BUFFERS_READY",
    "MC_STORE_DEVICE_RELAY_ROUNDS_IN_FLIGHT",
    "MC_STORE_DEVICE_RELAY_DIRECT",
    "MC_STORE_DEVICE_RELAY_STRICT",
    "MC_STORE_DEVICE_RELAY_PORT",
    "MC_STORE_DEVICE_RELAY_HOST_STAGING",
    "MC_STORE_DEVICE_RELAY_SIM_DEVICE",
    "MC_STORE_DEVICE_RELAY_PEERS"};

TEST(DeviceRelayConfigTest, StrictOutlivesARelayLeftOff) {
    for (const char* name : kRelayVariables) unsetenv(name);
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().strict);
    setenv("MC_STORE_DEVICE_RELAY_STRICT", "1", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 0u);
    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "64", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    // A setting that turns the relay off leaves it strict.
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", "x", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 0u);
    setenv("MC_STORE_DEVICE_RELAY_DEVICES", "0", 1);
    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "32", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    // Two slots do not fit.
    setenv("MC_STORE_DEVICE_RELAY_SLOT_MB", "33", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.strict);
    EXPECT_EQ(config.staging_bytes, 0u);
    for (const char* name : kRelayVariables) unsetenv(name);
}

TEST(DeviceRelayConfigTest, ReadsDeviceSourcePortAndTheTestMode) {
    for (const char* name : kRelayVariables) unsetenv(name);
    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "64", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    // Device memory is carried unless switched off.
    EXPECT_TRUE(config.device_source);
    EXPECT_EQ(config.port, 0);
    EXPECT_EQ(config.host_staging_devices, 0u);
    EXPECT_FALSE(config.simulated_device);
    EXPECT_TRUE(config.peers.empty());

    setenv("MC_STORE_DEVICE_RELAY_DEVICE_SOURCE", "0", 1);
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().device_source);
    unsetenv("MC_STORE_DEVICE_RELAY_DEVICE_SOURCE");

    setenv("MC_STORE_DEVICE_RELAY_PORT", "17900", 1);
    // Settings of the test mode mean nothing without it.
    setenv("MC_STORE_DEVICE_RELAY_SIM_DEVICE", "1", 1);
    setenv("MC_STORE_DEVICE_RELAY_PEERS", "nonsense", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    EXPECT_TRUE(config.device_source);
    EXPECT_EQ(config.port, 17900);
    EXPECT_FALSE(config.simulated_device);
    EXPECT_TRUE(config.peers.empty());

    setenv("MC_STORE_DEVICE_RELAY_HOST_STAGING", "2", 1);
    setenv("MC_STORE_DEVICE_RELAY_PEERS",
           "10.0.0.2:12345=10.0.0.2:17900, 10.0.0.3 = 10.0.0.3:17901", 1);
    config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.host_staging_devices, 2u);
    EXPECT_EQ(config.simulated_device, std::optional<int32_t>(1));
    EXPECT_EQ(config.peers.size(), 2u);
    EXPECT_EQ(config.peers["10.0.0.2:12345"], "10.0.0.2:17900");
    EXPECT_EQ(config.peers["10.0.0.3"], "10.0.0.3:17901");

    // A value that cannot be read turns the relay off.
    const std::pair<const char*, const char*> bad[] = {
        {"MC_STORE_DEVICE_RELAY_PORT", "70000"},
        {"MC_STORE_DEVICE_RELAY_HOST_STAGING", "65"},
        {"MC_STORE_DEVICE_RELAY_SIM_DEVICE", "x"},
        {"MC_STORE_DEVICE_RELAY_SIM_DEVICE", "-1"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "a=b"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "a=b:1,c"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "=b:1"},
        {"MC_STORE_DEVICE_RELAY_PEERS", "a=b:port"},
    };
    for (const auto& [name, value] : bad) {
        const std::string good = std::getenv(name);
        setenv(name, value, 1);
        EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 0u)
            << name << "=" << value;
        setenv(name, good.c_str(), 1);
    }
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().staging_bytes, 64ull << 20);
    for (const char* name : kRelayVariables) unsetenv(name);
}

TEST(DeviceRelayConfigTest, ReadsRoundsInFlight) {
    for (const char* name : kRelayVariables) unsetenv(name);
    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "64", 1);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().rounds_in_flight, 1u);
    setenv("MC_STORE_DEVICE_RELAY_ROUNDS_IN_FLIGHT", "4", 1);
    EXPECT_EQ(DeviceRelayConfig::FromEnvironment().rounds_in_flight, 4u);
    setenv("MC_STORE_DEVICE_RELAY_ROUNDS_IN_FLIGHT", "64", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_EQ(config.rounds_in_flight, 64u);
    EXPECT_EQ(config.staging_bytes, 64ull << 20);
    // Zero rounds, or more than 64, turn the relay off; strictness stays.
    setenv("MC_STORE_DEVICE_RELAY_STRICT", "1", 1);
    for (const char* bad : {"0", "65"}) {
        setenv("MC_STORE_DEVICE_RELAY_ROUNDS_IN_FLIGHT", bad, 1);
        config = DeviceRelayConfig::FromEnvironment();
        EXPECT_EQ(config.staging_bytes, 0u) << bad;
        EXPECT_TRUE(config.strict) << bad;
    }
    for (const char* name : kRelayVariables) unsetenv(name);
}

TEST(DeviceRelayConfigTest, ReadsDirect) {
    for (const char* name : kRelayVariables) unsetenv(name);
    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "64", 1);
    // Opt-in.
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().direct);
    setenv("MC_STORE_DEVICE_RELAY_DIRECT", "1", 1);
    EXPECT_TRUE(DeviceRelayConfig::FromEnvironment().direct);
    setenv("MC_STORE_DEVICE_RELAY_DIRECT", "0", 1);
    EXPECT_FALSE(DeviceRelayConfig::FromEnvironment().direct);
    for (const char* name : kRelayVariables) unsetenv(name);
}

TEST(DeviceRelayConfigTest, OwnerOneHopBuffersReadyIsOptIn) {
    for (const char* name : kRelayVariables) unsetenv(name);
    EXPECT_FALSE(DeviceRelayConfig{}.owner_one_hop_buffers_ready);
    EXPECT_FALSE(DeviceRelayOptions{}.owner_one_hop_buffers_ready);
    setenv("MC_STORE_DEVICE_RELAY_SIZE_MB", "64", 1);
    EXPECT_FALSE(
        DeviceRelayConfig::FromEnvironment().owner_one_hop_buffers_ready);
    setenv("MC_STORE_DEVICE_RELAY_OWNER_ONE_HOP_BUFFERS_READY", "1", 1);
    auto config = DeviceRelayConfig::FromEnvironment();
    EXPECT_TRUE(config.owner_one_hop_buffers_ready);
    EXPECT_TRUE(config.one_hop);
    EXPECT_FALSE(config.direct);
    setenv("MC_STORE_DEVICE_RELAY_OWNER_ONE_HOP_BUFFERS_READY", "0", 1);
    EXPECT_FALSE(
        DeviceRelayConfig::FromEnvironment().owner_one_hop_buffers_ready);
    for (const char* name : kRelayVariables) unsetenv(name);
}

}  // namespace
}  // namespace mooncake::store
