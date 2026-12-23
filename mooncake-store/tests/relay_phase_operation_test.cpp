#include "device_relay_test.cpp"
#include "../src/transfer_trace.h"

#include <future>

namespace mooncake::store {
namespace {

TEST_F(DeviceRelayTest, TraceRequesterCopyDelayAcrossThreeRounds) {
    start();
    requester.staging->closeIn();
    auto data = pattern(3 * kSlot, 11);
    auto pending = std::async(std::launch::async, [&] {
        transfer_trace::BatchGetScope batch;
        transfer_trace::Scope scope(true, false, 0);
        scope.AddTransfer(requester.name, owner.name, data.size(), 1);
        transfer_trace::SetPath("DEVICE_RELAY");
        return run({{owner.name, data.data(), remote(0), data.size()}},
                   TransferRequest::WRITE);
    });
    requester.staging->waitForCopyIn();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    requester.staging->open();
    EXPECT_EQ(pending.get(), ErrorCode::OK);
    EXPECT_EQ(std::memcmp(owner.region, data.data(), data.size()), 0);
    EXPECT_EQ(requester.relay->stats().rounds, 3);
}

TEST_F(DeviceRelayTest, TraceOwnerCopyDelayHasRpcIdentity) {
    start();
    owner.staging->closeIn();
    std::vector<char> data(3 * kSlot);
    auto pending = std::async(std::launch::async, [&] {
        return run({{owner.name, data.data(), remote(0), data.size()}},
                   TransferRequest::READ);
    });
    owner.staging->waitForCopyIn();
    std::this_thread::sleep_for(std::chrono::milliseconds(130));
    owner.staging->open();
    EXPECT_EQ(pending.get(), ErrorCode::OK);
    EXPECT_EQ(requester.relay->stats().rounds, 3);
}

TEST_F(DeviceRelayTest, TraceConcurrentRoundsMergeWithoutLosingSamples) {
    DeviceRelayOptions options;
    options.max_rounds_in_flight = 2;
    start(options);
    requester.staging->close();
    std::vector<char> data(4 * kSlot);
    auto pending = std::async(std::launch::async, [&] {
        return run({{owner.name, data.data(), remote(0), data.size()}},
                   TransferRequest::READ);
    });
    EXPECT_TRUE(requester.staging->waitForCopies(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    requester.staging->open();
    EXPECT_EQ(pending.get(), ErrorCode::OK);
    EXPECT_EQ(requester.relay->stats().rounds, 4);
    EXPECT_EQ(requester.relay->stats().peak_rounds_in_flight, 2);
}

TEST_F(DeviceRelayTest, TraceConcurrentOperationsDispatchSnapshot) {
    start();
    requester.staging->close();
    std::vector<char> first(kSlot), second(kSlot);
    auto a = std::async(std::launch::async, [&] {
        return run({{owner.name, first.data(), remote(0), first.size()}},
                   TransferRequest::READ);
    });
    auto b = std::async(std::launch::async, [&] {
        return run({{owner.name, second.data(), remote(kSlot), second.size()}},
                   TransferRequest::READ);
    });
    EXPECT_TRUE(requester.staging->waitForCopies(2));
    requester.staging->open();
    EXPECT_EQ(a.get(), ErrorCode::OK);
    EXPECT_EQ(b.get(), ErrorCode::OK);
    EXPECT_EQ(requester.relay->stats().peak_rounds_in_flight, 1);
    EXPECT_EQ(requester.relay->stats().relayed_ops, 2);
}

TEST_F(DeviceRelayTest, TraceFailedOwnerCopyKeepsFailureAndDoesNotRetry) {
    DeviceRelayOptions options;
    options.strict = true;
    start(options);
    owner.staging->fail_copies = true;
    std::vector<char> data(kSlot);
    EXPECT_EQ(run({{owner.name, data.data(), remote(0), data.size()}},
                  TransferRequest::READ),
              ErrorCode::UNAVAILABLE_IN_CURRENT_MODE);
    EXPECT_EQ(fallbacks, 0);
    EXPECT_EQ(requester.relay->stats().rounds, 1);
    EXPECT_EQ(requester.relay->stats().failed_ops, 1);
}

}  // namespace
}  // namespace mooncake::store
