#include "transport/hip_transport/hip_mapping_trace.h"

#include <gtest/gtest.h>

#include <climits>
#include <cfloat>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace mooncake::hip_mapping_trace {
namespace {

TEST(HipMappingTraceTest, LimitParsesWholeNumbersOnly) {
    EXPECT_EQ(ParseLimit(nullptr), 0u);
    EXPECT_EQ(ParseLimit(""), 0u);
    EXPECT_EQ(ParseLimit("0"), 0u);
    EXPECT_EQ(ParseLimit("256"), 256u);
    for (const char* bad : {"-1", "+3", "10k", " 5", "5 ", "1e3", "0x10",
                            "99999999999999999999"})
        EXPECT_EQ(ParseLimit(bad), 0u) << bad;
}

TEST(HipMappingTraceTest, DigestTracksTheHandle) {
    EXPECT_EQ(Digest("fabric:abc"), Digest("fabric:abc"));
    EXPECT_NE(Digest("fabric:abc"), Digest("fabric:abd"));
    EXPECT_EQ(Digest(""), 14695981039346656037ull);  // FNV-1a 64 basis
    EXPECT_EQ(Digest("a"), 0xaf63dc4c8601ec8cull);  // published test vector
}

TEST(HipMappingTraceTest, FormatCarriesEveryField) {
    Record r;
    r.event = Event::kGrant;
    r.rc = -7;
    r.target_id = 42;
    r.remote_addr = 0x7f0000000000ull;
    r.length = 1ull << 24;
    r.kind = "fabric";
    r.chunks = 3;
    r.generation = 0x1234;
    r.local_device = 1;
    r.current_device = 0;
    r.mapped_base = reinterpret_cast<void*>(0x5000);
    r.mask_before = 0x1;
    r.mask_after = 0x3;
    const std::string line = Format(r);
    for (const char* part :
         {"event=grant", "rc=-7", "target=42", "remote=0x7f0000000000+16777216",
          "kind=fabric", "chunks=3", "gen=0000000000001234",
          "local_device=1", "current_device=0", "device_match=no",
          "mask=0x1->0x3", "all=0->0"})
        EXPECT_NE(line.find(part), std::string::npos) << part << " in " << line;
}

TEST(HipMappingTraceTest, DeviceMatchSaysUnknownWithoutCurrentDevice) {
    Record r;
    r.local_device = 2;
    r.current_device = -1;
    EXPECT_NE(Format(r).find("device_match=unknown"), std::string::npos);
    r.current_device = 2;
    EXPECT_NE(Format(r).find("device_match=yes"), std::string::npos);
    r.event = Event::kReplace;
    r.old_generation = 0xabc;
    EXPECT_NE(Format(r).find("event=replace"), std::string::npos);
    EXPECT_NE(Format(r).find("old_gen=0000000000000abc"), std::string::npos);
}

TEST(HipMappingTraceTest, ZeroLimitIsOff) {
    Limiter limiter(0);
    EXPECT_FALSE(limiter.enabled());
}

TEST(HipMappingTraceTest, LimiterEmitsThenMarksTheFirstDropOnce) {
    Limiter limiter(2);
    EXPECT_TRUE(limiter.enabled());
    EXPECT_EQ(limiter.Admit(), Limiter::Verdict::kEmit);
    EXPECT_EQ(limiter.Admit(), Limiter::Verdict::kEmit);
    EXPECT_EQ(limiter.Admit(), Limiter::Verdict::kFirstDrop);
    EXPECT_EQ(limiter.Admit(), Limiter::Verdict::kDrop);
    EXPECT_EQ(limiter.Admit(), Limiter::Verdict::kDrop);
    EXPECT_EQ(limiter.dropped(), 3u);
}

TEST(HipMappingTraceTest, LimiterCountsExactlyUnderContention) {
    Limiter limiter(100);
    std::atomic<int> emitted{0}, first{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&] {
            for (int i = 0; i < 1000; ++i) {
                switch (limiter.Admit()) {
                    case Limiter::Verdict::kEmit:
                        ++emitted;
                        break;
                    case Limiter::Verdict::kFirstDrop:
                        ++first;
                        break;
                    case Limiter::Verdict::kDrop:
                        break;
                }
            }
        });
    for (auto& t : threads) t.join();
    EXPECT_EQ(emitted.load(), 100);
    EXPECT_EQ(first.load(), 1);
    EXPECT_EQ(limiter.dropped(), 8000u - 100u);
}

TEST(HipMappingTraceTest, RecordsHoldThreeWithoutAllocating) {
    static_assert(std::is_trivially_copyable_v<Record>);
    static_assert(noexcept(std::declval<Records&>().push(Record{})));
    Records records;
    for (int i = 0; i < 5; ++i) {
        Record r;
        r.rc = i;
        records.push(r);
    }
    ASSERT_EQ(records.size(), 3u);
    int expected = 0;
    for (const auto& r : records) EXPECT_EQ(r.rc, expected++);
}

TEST(HipMappingTraceTest, BudgetEndsRecordBuildingAndCountsLaterMisses) {
    Limiter limiter(2);
    EXPECT_TRUE(limiter.HasBudget());
    limiter.Admit();
    EXPECT_TRUE(limiter.HasBudget());
    limiter.Admit();
    EXPECT_FALSE(limiter.HasBudget());
    limiter.CountUntraced();
    limiter.CountUntraced();
    EXPECT_EQ(limiter.untraced(), 2u);
    EXPECT_EQ(limiter.dropped(), 0u);
    Limiter off(0);
    EXPECT_FALSE(off.HasBudget());
}

TEST(HipMappingTraceTest, PointerFieldsDefaultToNotQueried) {
    Record r;
    const std::string line = Format(r);
    for (const char* part : {"query_prior_error=-1", "attr_rc=-1", "attr_type=-1",
                             "attr_device=-1"})
        EXPECT_NE(line.find(part), std::string::npos) << part;
    r.attr_rc = 0;
    r.attr_type = 2;
    r.attr_device = 3;
    r.query_prior_error = 0;
    const std::string set = Format(r);
    for (const char* part : {"query_prior_error=0", "attr_rc=0", "attr_type=2",
                             "attr_device=3"})
        EXPECT_NE(set.find(part), std::string::npos) << part << " in " << set;
}

TEST(HipMappingTraceTest, LongestLineIsNotTruncated) {
    Record r;
    r.event = Event::kReplace;
    r.rc = INT32_MIN;
    r.target_id = UINT64_MAX;
    r.remote_addr = UINT64_MAX;
    r.length = UINT64_MAX;
    r.kind = "undecodable";
    r.chunks = UINT32_MAX;
    r.generation = r.old_generation = UINT64_MAX;
    r.local_device = r.current_device = INT32_MIN;
    r.mapped_base = reinterpret_cast<void*>(UINTPTR_MAX);
    r.mask_before = r.mask_after = UINT64_MAX;
    r.open_ms = DBL_MAX;
    r.attr_rc = r.attr_type = r.attr_device = INT32_MIN;
    r.query_prior_error = INT32_MIN;
    const std::string line = Format(r);
    EXPECT_NE(line.find("attr_device=-2147483648"), std::string::npos) << line;
}

}  // namespace
}  // namespace mooncake::hip_mapping_trace
