// CPU-only fixtures for the extracted HipTransport submission method.
#include <gtest/gtest.h>
#include <strings.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#define LOG(level) std::ostringstream()
#define LOG_FIRST_N(level, count) std::ostringstream()

namespace mooncake {
using hipError_t = int;
using hipStream_t = void*;
using hipEvent_t = void*;
constexpr hipError_t hipSuccess = 0;
enum hipMemcpyKind {
    hipMemcpyDefault = 4,
#ifdef MC_HIP_HAS_MEMCPY_D2D_NOCU
    hipMemcpyDeviceToDeviceNoCU = 1024,
#endif
};
constexpr size_t kMaxCopiesPerBatch = 8192;

struct GlobalConfig {
    // INSERT_CONFIG_MEMBER
};
GlobalConfig config;
GlobalConfig& globalConfig() { return config; }
// INSERT_BOOL_PARSER
void loadGlobalConfig(GlobalConfig& config) {
    // INSERT_CONFIG_LOADER
}

struct Status {
    bool success = true;
    static Status OK() { return {}; }
    static Status Memory(const char*) { return {false}; }
    bool ok() const { return success; }
};
struct Slice {
    enum State { INIT, POSTED, FAILED };
    size_t length = 32;
    State status = INIT;
    struct {
        void* hip_event = nullptr;
    } local;
    void markFailed() { status = FAILED; }
};
struct Observation {
    std::vector<hipMemcpyKind> kinds;
    std::vector<size_t> lengths;
    size_t batch_calls = 0;
    size_t batch_copies = 0;
    size_t fail_copy = 0;
    bool fail_batch = false;
    size_t batch_accepted = 0;
    bool fail_record = false;
    bool no_stream = false;
    bool no_event = false;
    size_t records = 0;
    size_t drains = 0;
    size_t returned_events = 0;
} observed;
hipError_t hipGetLastError() { return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "fake error"; }
bool checkHip(hipError_t error, const char*) { return error == hipSuccess; }
hipError_t hipMemcpyAsync(void*, const void*, size_t length, hipMemcpyKind kind,
                          hipStream_t) {
    observed.kinds.push_back(kind);
    observed.lengths.push_back(length);
    return observed.fail_copy == observed.kinds.size() ? 1 : hipSuccess;
}
#ifdef MC_HIP_HAS_MEMCPY_BATCH
hipError_t hipMemcpyBatchAsync(void**, void**, size_t*, size_t count, void*,
                               void*, size_t, size_t* failed, hipStream_t) {
    ++observed.batch_calls;
    observed.batch_copies += count;
    if (observed.fail_batch) {
        *failed = observed.batch_accepted;
        return 1;
    }
    return hipSuccess;
}
#endif
hipError_t hipEventRecord(hipEvent_t, hipStream_t) {
    ++observed.records;
    return observed.fail_record ? 1 : hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) {
    ++observed.drains;
    return hipSuccess;
}
struct StreamPool {
    hipStream_t getNextStream(int) {
        return observed.no_stream ? nullptr : this;
    }
};
struct EventPool {
    hipEvent_t getEvent(int) { return observed.no_event ? nullptr : this; }
    void putEvent(hipEvent_t, int) { ++observed.returned_events; }
};

class HipTransport {
   public:
    struct Prepared {
        Slice* slice = nullptr;
        bool device_to_device = false;
        void* dst = nullptr;
        const void* src = nullptr;
        std::shared_ptr<void> mapping;
    };
    bool memcpy_batch_ = false;
    bool memcpy_d2d_nocu_ = false;
    StreamPool stream_pool_;
    EventPool event_pool_;
    void configureNoCu() {
        // INSERT_CONSTRUCTOR_CONFIGURATION
    }
    Status submitDeviceCopies(int, const std::vector<Prepared*>&);
};

// INSERT_COMPLETION_STRUCT
// INSERT_SUBMISSION_METHOD

class HipCopyCpu : public ::testing::Test {
   protected:
    HipTransport transport;
    std::vector<Slice> slices;
    std::vector<HipTransport::Prepared> prepared;
    std::vector<HipTransport::Prepared*> items;

    void SetUp() override {
        observed = {};
        config = {};
        unsetenv("MC_HIP_D2D_NOCU");
    }
    void clearCompletions() {
        std::unordered_set<HipCompletionEvent*> completions;
        for (auto& slice : slices) {
            if (slice.local.hip_event) {
                completions.insert(
                    static_cast<HipCompletionEvent*>(slice.local.hip_event));
                slice.local.hip_event = nullptr;
            }
        }
        for (auto* completion : completions) delete completion;
    }
    void TearDown() override {
        clearCompletions();
        unsetenv("MC_HIP_D2D_NOCU");
    }
    void setup(std::initializer_list<bool> device_to_device, bool requested,
               bool batch) {
        config.hip_d2d_nocu = requested;
        transport.configureNoCu();
        transport.memcpy_batch_ = batch;
        slices.resize(device_to_device.size());
        prepared.resize(device_to_device.size());
        size_t index = 0;
        for (bool d2d : device_to_device) {
            prepared[index].slice = &slices[index];
            prepared[index].device_to_device = d2d;
            prepared[index].src = &slices[index];
            prepared[index].dst = &prepared[index];
            slices[index].length += index;
            items.push_back(&prepared[index]);
            ++index;
        }
    }
    int expectedD2DKind() const {
        return transport.memcpy_d2d_nocu_ ? 1024 : 4;
    }
};

TEST_F(HipCopyCpu, DefaultSinglesPreserveAllDirections) {
    setup({true, false, false, true}, false, false);
    ASSERT_TRUE(transport.submitDeviceCopies(0, items).ok());
    EXPECT_EQ(observed.kinds, std::vector<hipMemcpyKind>(4, hipMemcpyDefault));
    EXPECT_EQ(observed.records, 1);
    for (const auto& slice : slices) EXPECT_EQ(slice.status, Slice::POSTED);
}

TEST_F(HipCopyCpu, OptInChangesOnlyDeviceCopies) {
    setup({true, false, false, true}, true, false);
    ASSERT_TRUE(transport.submitDeviceCopies(0, items).ok());
    ASSERT_EQ(observed.kinds.size(), 4);
    EXPECT_EQ(int(observed.kinds[0]), expectedD2DKind());
    EXPECT_EQ(observed.kinds[1], hipMemcpyDefault);
    EXPECT_EQ(observed.kinds[2], hipMemcpyDefault);
    EXPECT_EQ(int(observed.kinds[3]), expectedD2DKind());
    EXPECT_EQ(observed.lengths, (std::vector<size_t>{32, 33, 34, 35}));
}

TEST_F(HipCopyCpu, BatchDefaultRetainsExistingBehavior) {
    setup({true, false, true}, false, true);
    ASSERT_TRUE(transport.submitDeviceCopies(0, items).ok());
#ifdef MC_HIP_HAS_MEMCPY_BATCH
    EXPECT_EQ(observed.batch_calls, 1);
    EXPECT_EQ(observed.batch_copies, 2);
    EXPECT_EQ(observed.kinds.size(), 1);
#else
    EXPECT_EQ(observed.batch_calls, 0);
    EXPECT_EQ(observed.kinds.size(), 3);
#endif
    for (auto kind : observed.kinds) EXPECT_EQ(kind, hipMemcpyDefault);
}

TEST_F(HipCopyCpu, OptInBypassesBatchWhenSupported) {
    setup({true, false, true}, true, true);
    ASSERT_TRUE(transport.submitDeviceCopies(0, items).ok());
#if defined(MC_HIP_HAS_MEMCPY_D2D_NOCU) || !defined(MC_HIP_HAS_MEMCPY_BATCH)
    EXPECT_EQ(observed.batch_calls, 0);
    ASSERT_EQ(observed.kinds.size(), 3);
    EXPECT_EQ(int(observed.kinds[0]), expectedD2DKind());
    EXPECT_EQ(observed.kinds[1], hipMemcpyDefault);
    EXPECT_EQ(int(observed.kinds[2]), expectedD2DKind());
#else
    EXPECT_FALSE(transport.memcpy_d2d_nocu_);
    EXPECT_EQ(observed.batch_calls, 1);
    EXPECT_EQ(observed.kinds, (std::vector<hipMemcpyKind>{hipMemcpyDefault}));
#endif
}

TEST_F(HipCopyCpu, SingleDeviceCopyUsesSelectedKind) {
    setup({true}, true, true);
    ASSERT_TRUE(transport.submitDeviceCopies(0, items).ok());
    EXPECT_EQ(observed.batch_calls, 0);
    ASSERT_EQ(observed.kinds.size(), 1);
    EXPECT_EQ(int(observed.kinds[0]), expectedD2DKind());
}

TEST_F(HipCopyCpu, EnqueueFailureKeepsOtherCopiesTracked) {
    setup({true, false, true}, true, false);
    observed.fail_copy = 2;
    EXPECT_FALSE(transport.submitDeviceCopies(0, items).ok());
    EXPECT_EQ(slices[0].status, Slice::POSTED);
    EXPECT_EQ(slices[1].status, Slice::FAILED);
    EXPECT_EQ(slices[2].status, Slice::POSTED);
    EXPECT_EQ(observed.records, 1);
}

TEST_F(HipCopyCpu, NoAcceptedCopyReturnsEvent) {
    setup({true}, true, false);
    observed.fail_copy = 1;
    EXPECT_FALSE(transport.submitDeviceCopies(0, items).ok());
    EXPECT_EQ(observed.records, 0);
    EXPECT_EQ(observed.returned_events, 1);
    EXPECT_EQ(slices[0].status, Slice::FAILED);
}

TEST_F(HipCopyCpu, EventFailureDrainsAcceptedCopies) {
    setup({true, false}, true, false);
    observed.fail_record = true;
    EXPECT_FALSE(transport.submitDeviceCopies(0, items).ok());
    EXPECT_EQ(observed.drains, 1);
    EXPECT_EQ(observed.returned_events, 1);
    for (const auto& slice : slices) EXPECT_EQ(slice.status, Slice::FAILED);
}

TEST_F(HipCopyCpu, MissingEventFailsWithoutSubmission) {
    setup({true, false}, true, false);
    observed.no_event = true;
    EXPECT_FALSE(transport.submitDeviceCopies(0, items).ok());
    EXPECT_TRUE(observed.kinds.empty());
    for (const auto& slice : slices) EXPECT_EQ(slice.status, Slice::FAILED);
}

TEST_F(HipCopyCpu, CompletionRetainsMappingOwnership) {
    setup({true, true}, true, false);
    auto mapping = std::make_shared<int>(7);
    std::weak_ptr<int> observer = mapping;
    for (auto& p : prepared) p.mapping = mapping;
    ASSERT_TRUE(transport.submitDeviceCopies(0, items).ok());
    mapping.reset();
    for (auto& p : prepared) p.mapping.reset();
    EXPECT_FALSE(observer.expired());
    clearCompletions();
    EXPECT_TRUE(observer.expired());
}

#ifdef MC_HIP_HAS_MEMCPY_BATCH
TEST_F(HipCopyCpu, BatchFailureRetriesWithDefaultKindWhenOptInOff) {
    setup({true, true, true}, false, true);
    observed.fail_batch = true;
    observed.batch_accepted = 1;
    ASSERT_TRUE(transport.submitDeviceCopies(0, items).ok());
    EXPECT_EQ(observed.batch_calls, 1);
    EXPECT_EQ(observed.kinds, std::vector<hipMemcpyKind>(2, hipMemcpyDefault));
    EXPECT_EQ(observed.records, 1);
    for (const auto& slice : slices) EXPECT_EQ(slice.status, Slice::POSTED);
}
#endif

// INSERT_CONFIG_TESTS
}  // namespace mooncake
