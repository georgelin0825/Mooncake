#include "../src/batch_put_from_config.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <optional>
#include <string>

namespace mooncake {
namespace {

constexpr const char* kGroupEnv = "MC_STORE_BATCH_PUT_FROM_GROUP_BY_TARGET";

class BatchPutFromConfigTest : public ::testing::Test {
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

TEST_F(BatchPutFromConfigTest, DefaultsToPerKeySubmission) {
    EXPECT_FALSE(BatchPutFromConfig::FromEnvironment().group_by_target);
}

TEST_F(BatchPutFromConfigTest, AcceptsCanonicalTrueValues) {
    for (const char* value : {"1", "true", "TRUE", " on ", "yes", "enable"}) {
        SCOPED_TRACE(value);
        setenv(kGroupEnv, value, 1);
        EXPECT_TRUE(BatchPutFromConfig::FromEnvironment().group_by_target);
    }
}

TEST_F(BatchPutFromConfigTest, AcceptsCanonicalFalseValues) {
    for (const char* value :
         {"0", "false", "FALSE", " off ", "no", "disable"}) {
        SCOPED_TRACE(value);
        setenv(kGroupEnv, value, 1);
        EXPECT_FALSE(BatchPutFromConfig::FromEnvironment().group_by_target);
    }
}

TEST_F(BatchPutFromConfigTest, InvalidValuesKeepGroupingDisabled) {
    for (const char* value : {"", " ", "2", "invalid", "true-extra"}) {
        SCOPED_TRACE(value);
        setenv(kGroupEnv, value, 1);
        EXPECT_FALSE(BatchPutFromConfig::FromEnvironment().group_by_target);
    }
}

TEST_F(BatchPutFromConfigTest, ProcessOptionIsCapturedOnFirstUse) {
    setenv(kGroupEnv, "true", 1);
    EXPECT_TRUE(GetBatchPutFromConfig().group_by_target);
    setenv(kGroupEnv, "false", 1);
    EXPECT_TRUE(GetBatchPutFromConfig().group_by_target);
    EXPECT_FALSE(BatchPutFromConfig::FromEnvironment().group_by_target);
}

}  // namespace
}  // namespace mooncake
