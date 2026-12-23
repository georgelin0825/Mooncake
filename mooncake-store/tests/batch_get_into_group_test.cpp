#include <glog/logging.h>
#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "../src/batch_get_into_config.h"
#include "real_client.h"
#include "test_server_helpers.h"

namespace mooncake {
namespace {

// Capture actual submitted tasks, including completion publication. Waiting
// for the sink avoids racing the worker's emission after its completion wakeup.
class ReadTraceSink : public google::LogSink {
   public:
    ReadTraceSink() { google::AddLogSink(this); }
    ~ReadTraceSink() override { google::RemoveLogSink(this); }

    void send(google::LogSeverity, const char*, const char*, int,
              const struct ::tm*, const char* message,
              size_t message_len) override {
        const std::string_view text(message, message_len);
        if (text.find("[STORE-TRANSFER-TRACE]") == std::string_view::npos ||
            text.find("\"api\":\"BatchGet\"") == std::string_view::npos ||
            text.find("\"op\":\"READ\"") == std::string_view::npos) {
            return;
        }
        {
            std::lock_guard lock(mutex_);
            records_.emplace_back(text);
        }
        cv_.notify_all();
    }

    std::vector<std::string> WaitFor(size_t count) {
        std::unique_lock lock(mutex_);
        cv_.wait_for(lock, std::chrono::seconds(5),
                     [&] { return records_.size() >= count; });
        return records_;
    }

   private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::string> records_;
};

uint64_t TraceInteger(const std::string& record, const char* field) {
    const std::string prefix = std::string("\"") + field + "\":";
    const auto offset = record.find(prefix);
    EXPECT_NE(offset, std::string::npos);
    if (offset == std::string::npos) return 0;
    return std::stoull(record.substr(offset + prefix.size()));
}

class BatchGetIntoGroupTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        google::InitGoogleLogging("BatchGetIntoGroupTest");
        FLAGS_logtostderr = 1;
        // The two CTest invocations use separate processes for the cached flag.
        setenv("MC_STORE_TRANSFER_TRACE", "1", 1);
        setenv("MC_STORE_TRANSFER_TRACE_SLOW_US", "0", 1);
    }

    static void TearDownTestSuite() { google::ShutdownGoogleLogging(); }

    void SetUp() override {
        ASSERT_TRUE(master_.Start(InProcMasterConfigBuilder().build()));
        client_ = CreateClient();
        ASSERT_NE(client_, nullptr);
    }

    void TearDown() override {
        if (remote_) remote_->tearDownAll();
        if (client_) client_->tearDownAll();
        remote_.reset();
        client_.reset();
        master_.Stop();
    }

    std::shared_ptr<RealClient> CreateClient() {
        auto client = RealClient::create();
        const auto hostname = "127.0.0.1:" + std::to_string(getFreeTcpPort());
        const int result = client->setup_real(
            hostname, "P2PHANDSHAKE", 16 * 1024 * 1024, 16 * 1024 * 1024, "tcp",
            "", master_.master_address());
        EXPECT_EQ(result, 0);
        return result == 0 ? client : nullptr;
    }

    void Put(const std::shared_ptr<RealClient>& client, const std::string& key,
             const std::string& value) {
        ReplicateConfig config;
        config.preferred_segment = client->local_hostname;
        ASSERT_EQ(client->put(key, std::span<const char>(value), config), 0);
    }

    bool Grouped() const { return GetBatchGetIntoConfig().group_by_target; }

    testing::InProcMaster master_;
    std::shared_ptr<RealClient> client_;
    std::shared_ptr<RealClient> remote_;
};

TEST_F(BatchGetIntoGroupTest, SameTarget127ReadsUseOneTaskWhenEnabled) {
    constexpr size_t kCount = 127;
    constexpr size_t kBytes = 32;
    std::vector<std::string> keys;
    std::vector<std::string> values;
    std::vector<std::string> outputs(kCount, std::string(kBytes, '\0'));
    std::vector<void*> buffers;
    for (size_t i = 0; i < kCount; ++i) {
        keys.push_back("read_group_" + std::to_string(i));
        values.emplace_back(kBytes, static_cast<char>(1 + i));
        Put(client_, keys.back(), values.back());
        buffers.push_back(outputs[i].data());
    }
    ReadTraceSink sink;
    const auto results = client_->batch_get_into(
        keys, buffers, std::vector<size_t>(kCount, kBytes));
    ASSERT_EQ(results.size(), kCount);
    for (size_t i = 0; i < kCount; ++i) {
        EXPECT_EQ(results[i], kBytes) << i;
        EXPECT_EQ(outputs[i], values[i]) << i;
    }
    const size_t expected_tasks = Grouped() ? 1 : kCount;
    const auto records = sink.WaitFor(expected_tasks);
    ASSERT_EQ(records.size(), expected_tasks);
    std::set<uint64_t> task_ids;
    uint64_t slices = 0;
    uint64_t bytes = 0;
    for (const auto& record : records) {
        EXPECT_NE(record.find("\"path\":\"LOCAL_MEMCPY\""), std::string::npos);
        EXPECT_NE(record.find("\"backend_terminal\":true"), std::string::npos);
        EXPECT_NE(record.find("\"error_code\":0"), std::string::npos);
        task_ids.insert(TraceInteger(record, "task_id"));
        slices += TraceInteger(record, "slice_count");
        bytes += TraceInteger(record, "bytes");
    }
    EXPECT_EQ(task_ids.size(), expected_tasks);
    EXPECT_EQ(slices, kCount);
    EXPECT_EQ(bytes, kCount * kBytes);
}

TEST_F(BatchGetIntoGroupTest, MixedTargetsSubmitIndependentGroups) {
    remote_ = CreateClient();
    ASSERT_NE(remote_, nullptr);
    const std::vector<std::string> keys = {"local_a", "remote_a", "local_b",
                                           "remote_b"};
    constexpr size_t kBytes = 16;
    std::vector<std::string> values;
    for (size_t i = 0; i < keys.size(); ++i) {
        values.emplace_back(kBytes, static_cast<char>('a' + i));
        Put(i % 2 ? remote_ : client_, keys[i], values.back());
    }
    std::string output(keys.size() * kBytes, '\0');
    ASSERT_EQ(client_->register_buffer(output.data(), output.size()), 0);
    std::vector<void*> buffers;
    for (size_t i = 0; i < keys.size(); ++i)
        buffers.push_back(output.data() + i * kBytes);
    ReadTraceSink sink;
    const auto results = client_->batch_get_into(
        keys, buffers, std::vector<size_t>(keys.size(), kBytes));
    ASSERT_EQ(results.size(), keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        EXPECT_EQ(results[i], kBytes);
        EXPECT_EQ(output.substr(i * kBytes, kBytes), values[i]);
    }
    const size_t expected_tasks = Grouped() ? 2 : 4;
    const auto records = sink.WaitFor(expected_tasks);
    ASSERT_EQ(records.size(), expected_tasks);
    size_t local = 0;
    size_t engine = 0;
    for (const auto& record : records) {
        local += record.find("\"path\":\"LOCAL_MEMCPY\"") != std::string::npos;
        engine +=
            record.find("\"path\":\"TRANSFER_ENGINE\"") != std::string::npos;
        EXPECT_EQ(TraceInteger(record, "slice_count"), Grouped() ? 2 : 1);
    }
    EXPECT_EQ(local, Grouped() ? 1 : 2);
    EXPECT_EQ(engine, Grouped() ? 1 : 2);
    EXPECT_EQ(client_->unregister_buffer(output.data()), 0);
}

TEST_F(BatchGetIntoGroupTest, PerKeyErrorsCapacityAndDuplicateFanOutSurvive) {
    const std::string payload(16, 'p');
    const std::vector<std::string> keys = {"valid",    "missing", "small",
                                           "invalid",  "expired", "valid",
                                           "oversized"};
    for (const auto& key : {"valid", "small", "expired", "oversized"})
        Put(client_, key, payload);
    const auto now = std::chrono::steady_clock::now();
    std::vector<tl::expected<QueryResult, ErrorCode>> queries;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i == 1) {
            queries.emplace_back(tl::unexpected(ErrorCode::OBJECT_NOT_FOUND));
        } else {
            auto replicas = i == 3 ? std::vector<Replica::Descriptor>{}
                                   : client_->get_replica_desc(keys[i]);
            queries.emplace_back(QueryResult(
                std::move(replicas), i == 4 ? now - std::chrono::seconds(1)
                                            : now + std::chrono::minutes(1)));
        }
    }
    std::vector<std::string> outputs(keys.size(), std::string(32, '!'));
    std::vector<void*> buffers;
    for (auto& output : outputs) buffers.push_back(output.data());
    std::vector<size_t> sizes(keys.size(), payload.size());
    sizes[2] = payload.size() - 1;
    sizes[6] = 32;
    ReadTraceSink sink;
    const auto results =
        client_->batch_get_into_internal(keys, buffers, sizes, queries, {});
    ASSERT_EQ(results.size(), keys.size());
    for (size_t i : {0u, 5u, 6u}) {
        ASSERT_TRUE(results[i].has_value()) << i;
        EXPECT_EQ(*results[i], payload.size());
        EXPECT_EQ(outputs[i].substr(0, payload.size()), payload);
        EXPECT_EQ(outputs[i].substr(payload.size()), std::string(16, '!'));
    }
    const std::vector<ErrorCode> errors = {
        ErrorCode::OBJECT_NOT_FOUND, ErrorCode::INVALID_PARAMS,
        ErrorCode::INVALID_REPLICA, ErrorCode::LEASE_EXPIRED};
    for (size_t i = 1; i <= 4; ++i) {
        ASSERT_FALSE(results[i].has_value()) << i;
        EXPECT_EQ(results[i].error(), errors[i - 1]);
        EXPECT_EQ(outputs[i], std::string(32, '!'));
    }
    const auto records = sink.WaitFor(Grouped() ? 1 : 2);
    ASSERT_EQ(records.size(), Grouped() ? 1 : 2);
    uint64_t slices = 0;
    for (const auto& record : records)
        slices += TraceInteger(record, "slice_count");
    EXPECT_EQ(slices, 2u);
}

TEST_F(BatchGetIntoGroupTest, FailedTargetDoesNotFailAnotherTarget) {
    const std::string payload(16, 'v');
    Put(client_, "valid", payload);
    auto valid_replicas = client_->get_replica_desc("valid");
    ASSERT_EQ(valid_replicas.size(), 1u);
    auto invalid_replicas = valid_replicas;
    invalid_replicas[0]
        .get_memory_descriptor()
        .buffer_descriptor.transport_endpoint_ = "invalid-endpoint";
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::minutes(1);
    const std::vector<tl::expected<QueryResult, ErrorCode>> queries = {
        QueryResult(std::move(valid_replicas), deadline),
        QueryResult(std::vector<Replica::Descriptor>(invalid_replicas),
                    deadline),
        QueryResult(std::move(invalid_replicas), deadline)};
    std::vector<std::string> outputs(3, std::string(16, '!'));
    std::vector<void*> buffers;
    for (auto& output : outputs) buffers.push_back(output.data());
    const auto results =
        client_->batch_get_into_internal({"valid", "failure_a", "failure_b"},
                                         buffers, {16, 16, 16}, queries, {});
    ASSERT_EQ(results.size(), 3u);
    ASSERT_TRUE(results[0].has_value());
    EXPECT_EQ(outputs[0], payload);
    for (size_t i = 1; i < results.size(); ++i) {
        ASSERT_FALSE(results[i].has_value());
        EXPECT_EQ(results[i].error(), ErrorCode::TRANSFER_FAIL);
        EXPECT_EQ(outputs[i], std::string(16, '!'));
    }
}

TEST_F(BatchGetIntoGroupTest, PartialLengthsFailPerKeyBeforeExpiredLease) {
    auto created = Client::Create(
        "127.0.0.1:" + std::to_string(getFreeTcpPort()), "P2PHANDSHAKE", "tcp",
        std::nullopt, master_.master_address());
    ASSERT_TRUE(created.has_value());
    auto client = *created;
    std::string source(16, 's');
    Replica::Descriptor replica;
    replica.status = ReplicaStatus::COMPLETE;
    MemoryDescriptor memory;
    memory.buffer_descriptor.transport_endpoint_ =
        client->GetTransportEndpoint();
    memory.buffer_descriptor.buffer_address_ =
        reinterpret_cast<uint64_t>(source.data());
    memory.buffer_descriptor.size_ = source.size();
    replica.descriptor_variant = memory;
    const auto now = std::chrono::steady_clock::now();
    const std::vector<QueryResult> queries = {
        QueryResult({replica}, now + std::chrono::minutes(1)),
        QueryResult({replica}, now - std::chrono::seconds(1)),
        QueryResult({replica}, now + std::chrono::minutes(1))};
    const std::vector<std::string> keys = {"valid", "short_expired", "long"};
    std::vector<std::string> outputs(3, std::string(32, '!'));
    std::unordered_map<std::string, std::vector<Slice>> slices = {
        {keys[0], {{outputs[0].data(), 16}}},
        {keys[1], {{outputs[1].data(), 15}}},
        {keys[2], {{outputs[2].data(), 17}}}};
    const auto results = client->BatchGet(keys, queries, slices, Grouped());
    ASSERT_EQ(results.size(), keys.size());
    EXPECT_TRUE(results[0].has_value());
    EXPECT_EQ(outputs[0], source + std::string(16, '!'));
    for (size_t i = 1; i < results.size(); ++i) {
        ASSERT_FALSE(results[i].has_value());
        EXPECT_EQ(results[i].error(), ErrorCode::TRANSFER_FAIL);
        EXPECT_EQ(outputs[i], std::string(32, '!'));
    }
}

TEST_F(BatchGetIntoGroupTest, MismatchedQueryCountFailsWithoutTransfer) {
    std::string output(16, '!');
    const auto results = client_->batch_get_into_internal(
        {"key"}, {output.data()}, {output.size()}, {}, {});
    ASSERT_EQ(results.size(), 1u);
    ASSERT_FALSE(results[0].has_value());
    EXPECT_EQ(results[0].error(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(output, std::string(16, '!'));
}

}  // namespace
}  // namespace mooncake
