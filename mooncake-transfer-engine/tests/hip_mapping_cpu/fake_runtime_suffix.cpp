int HipTransport::openMapping(const BufferDesc& e, int local, MappingPtr& out) {
    EXPECT_EQ(write_depth, 1);
    int id = ++opened;
    if (fail_open) return -17;
    hip_share::Descriptor decoded;
    hip_share::decodeFromShmName(e.shm_name, decoded);
    import_history.emplace_back(local, current_device_fake, decoded.kind);
    auto m = std::make_shared<RemoteMapping>();
    m->kind = decoded.kind;
    m->all_access = decoded.kind != hip_share::Kind::kFabric;
    m->base = reinterpret_cast<void*>(uintptr_t(0x100000 + id * 0x10000));
    m->length = e.length;
    m->shm_name = e.shm_name;
    m->chunks = 3;
    out = std::move(m);
    return 0;
}
int HipTransport::grantAccess(RemoteMapping& m, int device) {
    EXPECT_EQ(write_depth, 1);
    if (m.hasAccess(device)) return 0;
    ++grants;
    if (fail_grant) return -23;
    if (all_devices)
        m.all_access = true;
    else if (device >= 0 && device < 64)
        m.access_mask |= 1ull << device;
    return 0;
}
class MappingCacheCpu : public ::testing::Test {
   protected:
    void SetUp() override {
        set_device_calls = 0;
        fail_set_device = -1;
        get_device_calls = 0;
        close_calls = 0;
        unmap_calls = 0;
        free_calls = 0;
        locked_logs = 0;
        current_device_fake = 0;
        get_device_fails = false;
        fake_last_error = 0;
        fake_attr_result = 0;
        attr_calls = 0;
        peek_calls = 0;
        clear_calls = 0;
        attr_hook = {};
        unsetenv("MC_HIP_MAPPING_TRACE");
        std::lock_guard g(log_mutex);
        logs.clear();
    }
};
TEST_F(MappingCacheCpu,
       SameHandleConcurrentCallsOpenOnceAndGrantEachDeviceOnce) {
    HipTransport t(256);
    BufferDesc d;
    constexpr int n = 32;
    std::barrier start(n);
    std::vector<std::thread> threads;
    std::vector<HipTransport::MappingPtr> refs(n);
    for (int i = 0; i < n; ++i)
        threads.emplace_back([&, i] {
            current_device_fake = i % 4;
            start.arrive_and_wait();
            EXPECT_EQ(t.mapBuffer(7, d, i % 4, refs[i]), 0);
        });
    for (auto& th : threads) th.join();
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(t.grants, 4);
    EXPECT_EQ(t.remap_entries_.size(), 1u);
    for (auto& p : refs) EXPECT_EQ(p, refs[0]);
    EXPECT_EQ(refs[0]->access_mask, 15u);
    EXPECT_EQ(locked_logs, 0);
    EXPECT_EQ(logs.size(), 5u);
}
TEST_F(MappingCacheCpu, CacheHitDoesNotSampleDeviceOrEmit) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    auto n = logs.size();
    auto gets = get_device_calls.load();
    for (int i = 0; i < 100; ++i) ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_EQ(logs.size(), n);
    EXPECT_EQ(get_device_calls, gets);
    EXPECT_EQ(t.opened, 1);
}
TEST_F(MappingCacheCpu, ReplacementPreservesOldSharedReference) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr old, fresh;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.shm_name = "generation-B";
    ASSERT_EQ(t.mapBuffer(7, d, 1, fresh), 0);
    EXPECT_NE(old, fresh);
    EXPECT_EQ(unmap_calls, 0);
    EXPECT_EQ(old->shm_name, "generation-A");
    old.reset();
    EXPECT_EQ(unmap_calls, 1);
    EXPECT_EQ(free_calls, 1);
    EXPECT_EQ(logs.size(), 5u);
    EXPECT_NE(logs[2].find("event=replace"), std::string::npos);
    EXPECT_EQ(locked_logs, 0);
}
TEST_F(MappingCacheCpu, OpenFailureErasesSlotAndAllowsRetry) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    t.fail_open = true;
    EXPECT_EQ(t.mapBuffer(7, d, 0, m), -17);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_FALSE(m);
    ASSERT_EQ(logs.size(), 1u);
    EXPECT_NE(logs[0].find("event=open rc=-17"), std::string::npos);
    EXPECT_NE(logs[0].find("kind=fabric chunks=3"), std::string::npos);
    t.fail_open = false;
    EXPECT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_EQ(t.opened, 2);
    EXPECT_EQ(t.grants, 1);
    EXPECT_EQ(locked_logs, 0);
}
TEST_F(MappingCacheCpu, GrantFailureKeepsOpenedMappingForRetry) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    t.fail_grant = true;
    EXPECT_EQ(t.mapBuffer(7, d, 2, m), -23);
    EXPECT_EQ(t.remap_entries_.size(), 1u);
    EXPECT_FALSE(m);
    EXPECT_EQ(t.remap_entries_.begin()->second->access_mask, 0u);
    t.fail_grant = false;
    EXPECT_EQ(t.mapBuffer(7, d, 2, m), 0);
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(t.grants, 2);
    EXPECT_EQ(m->access_mask, 4u);
    EXPECT_EQ(logs.size(), 3u);
    EXPECT_NE(logs[1].find("event=grant rc=-23"), std::string::npos);
}
TEST_F(MappingCacheCpu, ReplacementFailureLeavesOldExternalReferenceAlive) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr old, m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.shm_name = "generation-B";
    t.fail_open = true;
    EXPECT_EQ(t.mapBuffer(7, d, 0, m), -17);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_EQ(unmap_calls, 0);
    EXPECT_EQ(old->shm_name, "generation-A");
    old.reset();
    EXPECT_EQ(unmap_calls, 1);
}
TEST_F(MappingCacheCpu, TraceOffPreservesCacheAndHasNoLogOrDeviceSample) {
    HipTransport t(0);
    BufferDesc d;
    HipTransport::MappingPtr m;
    for (int i = 0; i < 4; ++i) ASSERT_EQ(t.mapBuffer(7, d, i, m), 0);
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(t.grants, 4);
    EXPECT_EQ(get_device_calls, 0);
    EXPECT_TRUE(logs.empty());
    EXPECT_EQ(t.mapping_trace_.dropped(), 0u);
}
TEST_F(MappingCacheCpu, LocalIpcShortcutIsUncachedAndDoesNotTrace) {
    HipTransport t(20);
    BufferDesc d;
    d.shm_name = "same-process-export";
    HipTransport::MappingPtr m =
        std::make_shared<HipTransport::RemoteMapping>();
    EXPECT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_FALSE(m);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_EQ(t.opened, 0);
    EXPECT_EQ(get_device_calls, 0);
    EXPECT_TRUE(logs.empty());
}
TEST_F(MappingCacheCpu, TargetAndAddressFormDistinctCacheEntries) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    ASSERT_EQ(t.mapBuffer(8, d, 0, m), 0);
    d.addr += 4096;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_EQ(t.opened, 3);
    EXPECT_EQ(t.remap_entries_.size(), 3u);
}
TEST_F(MappingCacheCpu, GrantAllDevicesAvoidsFurtherGrantEvent) {
    HipTransport t(20);
    t.all_devices = true;
    BufferDesc d;
    HipTransport::MappingPtr m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    ASSERT_EQ(t.mapBuffer(7, d, 3, m), 0);
    EXPECT_EQ(t.grants, 1);
    EXPECT_EQ(logs.size(), 2u);
    EXPECT_NE(logs[1].find("all=0->1"), std::string::npos);
}
TEST_F(MappingCacheCpu, FailedDeviceQueryRecordsUnknownAndStillMaps) {
    HipTransport t(20);
    get_device_fails = true;
    BufferDesc d;
    HipTransport::MappingPtr m;
    ASSERT_EQ(t.mapBuffer(7, d, 2, m), 0);
    EXPECT_NE(logs[0].find("current_device=-1 device_match=unknown"),
              std::string::npos);
    EXPECT_EQ(t.opened, 1);
}
TEST_F(MappingCacheCpu, LimitCapsEventsAndStopsLaterDeviceSampling) {
    HipTransport t(1);
    BufferDesc d;
    HipTransport::MappingPtr m;
    for (int i = 0; i < 4; ++i) ASSERT_EQ(t.mapBuffer(7, d, i, m), 0);
    EXPECT_EQ(logs.size(), 2u);
    EXPECT_NE(logs[1].find("later events are only counted"), std::string::npos);
    EXPECT_EQ(t.mapping_trace_.dropped(), 1u);
    EXPECT_EQ(t.mapping_trace_.untraced(), 3u);
    EXPECT_EQ(get_device_calls, 1);
    EXPECT_EQ(t.grants, 4);
    EXPECT_EQ(locked_logs, 0);
}
TEST_F(MappingCacheCpu, EmptyCacheSlotIsSkippedAndRepaired) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    t.remap_entries_[{7, d.addr}] = nullptr;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_TRUE(m);
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(t.grants, 1);
}
TEST_F(MappingCacheCpu, UndecodableFailedHandleRecordsExplicitKind) {
    HipTransport t(20);
    BufferDesc d;
    d.shm_name = "bad-handle";
    HipTransport::MappingPtr m;
    t.fail_open = true;
    EXPECT_EQ(t.mapBuffer(7, d, 0, m), -17);
    ASSERT_EQ(logs.size(), 1u);
    EXPECT_NE(logs[0].find("kind=undecodable chunks=0"), std::string::npos);
    EXPECT_TRUE(t.remap_entries_.empty());
}
TEST_F(MappingCacheCpu, ConcurrentBudgetLimitsOutputAndPreservesCache) {
    HipTransport t(1);
    BufferDesc d;
    constexpr int n = 32;
    std::barrier start(n);
    std::vector<std::thread> th;
    std::vector<HipTransport::MappingPtr> refs(n);
    for (int i = 0; i < n; ++i)
        th.emplace_back([&, i] {
            current_device_fake = i % 4;
            start.arrive_and_wait();
            EXPECT_EQ(t.mapBuffer(7, d, i % 4, refs[i]), 0);
        });
    for (auto& x : th) x.join();
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(t.grants, 4);
    EXPECT_EQ(refs[0]->access_mask, 15u);
    size_t events = 0, limits = 0;
    for (const auto& l : logs) {
        events += l.find("event=") != std::string::npos;
        limits += l.find("limit 1 reached") != std::string::npos;
    }
    EXPECT_EQ(events, 1u);
    EXPECT_LE(limits, 1u);
    EXPECT_EQ(locked_logs, 0);
}
TEST_F(MappingCacheCpu, NewMappingQueriesPointerOutsideLock) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    current_device_fake = 3;
    ASSERT_EQ(t.mapBuffer(7, d, 3, m), 0);
    EXPECT_EQ(attr_calls, 1);
    EXPECT_EQ(peek_calls, 1);
    EXPECT_EQ(clear_calls, 0);
    EXPECT_NE(
        logs[0].find("query_prior_error=0 attr_rc=0 attr_type=2 attr_device=3"),
        std::string::npos);
}
TEST_F(MappingCacheCpu, ExistingErrorSkipsPointerAndPreservesError) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    fake_last_error = 19;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_EQ(attr_calls, 0);
    EXPECT_EQ(fake_last_error, 19);
    EXPECT_EQ(clear_calls, 0);
    EXPECT_NE(logs[0].find("query_prior_error=19 attr_rc=-1"),
              std::string::npos);
}
TEST_F(MappingCacheCpu, FailedPointerQueryDoesNotChangeMappingResult) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    fake_attr_result = 23;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_TRUE(m);
    EXPECT_EQ(clear_calls, 1);
    EXPECT_EQ(fake_last_error, 0);
    EXPECT_NE(logs[0].find("attr_rc=23 attr_type=-1 attr_device=-1"),
              std::string::npos);
}
TEST_F(MappingCacheCpu, HitAndGrantDoNotQueryPointerAgain) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    ASSERT_EQ(t.mapBuffer(7, d, 1, m), 0);
    EXPECT_EQ(attr_calls, 1);
    EXPECT_EQ(peek_calls, 1);
}
TEST_F(MappingCacheCpu, DisabledAndExhaustedTraceDoNotQueryPointer) {
    HipTransport t(0);
    BufferDesc d;
    HipTransport::MappingPtr m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_EQ(attr_calls, 0);
    EXPECT_EQ(peek_calls, 0);
    HipTransport limited(1);
    ASSERT_EQ(limited.mapBuffer(7, d, 0, m), 0);
    EXPECT_EQ(attr_calls, 1);
    d.addr += 4096;
    ASSERT_EQ(limited.mapBuffer(7, d, 0, m), 0);
    EXPECT_EQ(attr_calls, 1);
}
TEST_F(MappingCacheCpu, QueryKeepsMappingAliveAcrossConcurrentInvalidation) {
    HipTransport t(20);
    BufferDesc d;
    HipTransport::MappingPtr m;
    attr_hook = [&] {
        RWSpinlock::WriteGuard guard(t.remap_lock_);
        t.remap_entries_.clear();
        EXPECT_EQ(unmap_calls, 0);
    };
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_TRUE(m);
    EXPECT_EQ(unmap_calls, 0);
    m.reset();
    EXPECT_EQ(unmap_calls, 1);
}

struct RegisteredPinnedRegion {};
struct RegisteredPinnedMemoryManager {
    bool succeed = true;
    static RegisteredPinnedMemoryManager& instance() {
        static RegisteredPinnedMemoryManager manager;
        return manager;
    }
    std::shared_ptr<RegisteredPinnedRegion> try_pin(void*, size_t,
                                                    const std::string&) {
        return succeed ? std::make_shared<RegisteredPinnedRegion>() : nullptr;
    }
};
bool IsHostStoreSegmentProtocol(const std::string& protocol) {
    return protocol == "hip" || protocol == "rdma";
}

// INSERT_HOST_PIN_FUNCTION
TEST_F(MappingCacheCpu, HostSetupQueryIsDefaultOff) {
    EXPECT_TRUE(TryPinStoreSegment(reinterpret_cast<void*>(0x123400), 4096,
                                   "hip", "setup"));
    EXPECT_EQ(attr_calls, 0);
    EXPECT_TRUE(logs.empty());
}
TEST_F(MappingCacheCpu, HostSetupQueryReportsActualPointerAndSize) {
    setenv("MC_HIP_MAPPING_TRACE", "1", 1);
    current_device_fake = 2;
    EXPECT_TRUE(TryPinStoreSegment(reinterpret_cast<void*>(0x123400), 4096,
                                   "hip", "setup"));
    EXPECT_EQ(attr_calls, 1);
    ASSERT_EQ(logs.size(), 1u);
    EXPECT_NE(logs[0].find("base=0x123400 length=4096"), std::string::npos);
    EXPECT_NE(logs[0].find("attr_device=2"), std::string::npos);
}
TEST_F(MappingCacheCpu, HostSetupPreservesExistingErrorAndRegion) {
    setenv("MC_HIP_MAPPING_TRACE", "1", 1);
    fake_last_error = 19;
    EXPECT_TRUE(TryPinStoreSegment(reinterpret_cast<void*>(0x123400), 4096,
                                   "hip", "setup"));
    EXPECT_EQ(attr_calls, 0);
    EXPECT_EQ(clear_calls, 0);
    EXPECT_EQ(fake_last_error, 19);
    EXPECT_NE(logs[0].find("query_prior_error=19 attr_rc=-1"),
              std::string::npos);
}
TEST_F(MappingCacheCpu, HostSetupFailedQueryKeepsRegistration) {
    setenv("MC_HIP_MAPPING_TRACE", "1", 1);
    fake_attr_result = 23;
    EXPECT_TRUE(TryPinStoreSegment(reinterpret_cast<void*>(0x123400), 4096,
                                   "hip", "setup"));
    EXPECT_EQ(attr_calls, 1);
    EXPECT_EQ(clear_calls, 1);
    EXPECT_EQ(fake_last_error, 0);
}
TEST_F(MappingCacheCpu, HostAllocatedAndOtherProtocolsDoNotQuery) {
    setenv("MC_HIP_MAPPING_TRACE", "1", 1);
    EXPECT_TRUE(TryPinStoreSegment(reinterpret_cast<void*>(0x123400), 4096,
                                   "hip", "allocated"));
    EXPECT_TRUE(TryPinStoreSegment(reinterpret_cast<void*>(0x123400), 4096,
                                   "rdma", "setup"));
    EXPECT_EQ(attr_calls, 0);
}
TEST_F(MappingCacheCpu, HostPinFailureDoesNotQuery) {
    setenv("MC_HIP_MAPPING_TRACE", "1", 1);
    RegisteredPinnedMemoryManager::instance().succeed = false;
    EXPECT_FALSE(TryPinStoreSegment(reinterpret_cast<void*>(0x123400), 4096,
                                    "hip", "setup"));
    EXPECT_EQ(attr_calls, 0);
    RegisteredPinnedMemoryManager::instance().succeed = true;
}
