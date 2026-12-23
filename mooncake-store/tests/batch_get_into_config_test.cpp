#include "../src/batch_get_into_config.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <optional>
#include <string>

namespace mooncake {
namespace {

constexpr const char* kGroupEnv = "MC_STORE_BATCH_GET_INTO_GROUP_BY_TARGET";

class BatchGetIntoConfigTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (const char* value = std::getenv(kGroupEnv)) original_ = value;
        unsetenv(kGroupEnv);
    }
    void TearDown() override {
        if (original_.has_value()) {
            setenv(kGroupEnv, original_->c_str(), 1);
        } else {
            unsetenv(kGroupEnv);
        }
    }
    std::optional<std::string> original_;
};

TEST_F(BatchGetIntoConfigTest, DefaultsToPerKeySubmission) {
    EXPECT_FALSE(BatchGetIntoConfig::FromEnvironment().group_by_target);
}

TEST_F(BatchGetIntoConfigTest, AcceptsCanonicalTrueValues) {
    for (const char* value : {"1", "true", "TRUE", " on ", "yes", "enable"}) {
        SCOPED_TRACE(value);
        setenv(kGroupEnv, value, 1);
        EXPECT_TRUE(BatchGetIntoConfig::FromEnvironment().group_by_target);
    }
}

TEST_F(BatchGetIntoConfigTest, AcceptsCanonicalFalseValues) {
    for (const char* value :
         {"0", "false", "FALSE", " off ", "no", "disable"}) {
        SCOPED_TRACE(value);
        setenv(kGroupEnv, value, 1);
        EXPECT_FALSE(BatchGetIntoConfig::FromEnvironment().group_by_target);
    }
}

TEST_F(BatchGetIntoConfigTest, InvalidValuesKeepGroupingDisabled) {
    for (const char* value : {"", " ", "2", "invalid", "true-extra"}) {
        SCOPED_TRACE(value);
        setenv(kGroupEnv, value, 1);
        EXPECT_FALSE(BatchGetIntoConfig::FromEnvironment().group_by_target);
    }
}

// Each child starts before this process has initialized the cached option.
TEST_F(BatchGetIntoConfigTest, ProcessOptionIsCapturedOnFirstUse) {
    EXPECT_EXIT(
        {
            setenv(kGroupEnv, "true", 1);
            const bool first = GetBatchGetIntoConfig().group_by_target;
            setenv(kGroupEnv, "false", 1);
            const bool second = GetBatchGetIntoConfig().group_by_target;
            _Exit(first && second ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        {
            unsetenv(kGroupEnv);
            const bool first = GetBatchGetIntoConfig().group_by_target;
            setenv(kGroupEnv, "true", 1);
            const bool second = GetBatchGetIntoConfig().group_by_target;
            _Exit(!first && !second ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

}  // namespace
}  // namespace mooncake
