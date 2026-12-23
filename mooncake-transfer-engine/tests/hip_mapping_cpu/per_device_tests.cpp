TEST_F(MappingCacheCpu, EnvironmentFlagIsOffWhenUnsetEmptyOrZero) {
    const char* key = "MC_HIP_FABRIC_PER_DEVICE_MAPPING";
    unsetenv(key);
    EXPECT_FALSE(envFlag(key));
    setenv(key, "", 1);
    EXPECT_FALSE(envFlag(key));
    setenv(key, "0", 1);
    EXPECT_FALSE(envFlag(key));
    setenv(key, "1", 1);
    EXPECT_TRUE(envFlag(key));
    unsetenv(key);
}
TEST_F(MappingCacheCpu, DisabledModeKeepsOneSharedMapping) {
    HipTransport t(0);
    BufferDesc d;
    std::vector<HipTransport::MappingPtr> refs(4);
    for (int i = 0; i < 4; ++i) ASSERT_EQ(t.mapBuffer(7, d, i, refs[i]), 0);
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(t.grants, 4);
    EXPECT_TRUE(t.fabric_device_entries_.empty());
    EXPECT_EQ(set_device_calls, 0);
    for (auto& m : refs) EXPECT_EQ(m, refs[0]);
}
TEST_F(MappingCacheCpu, EnabledFabricImportsOnceOnEachLocalDevice) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    std::vector<HipTransport::MappingPtr> refs(4);
    current_device_fake = 2;
    for (int i = 0; i < 4; ++i) {
        ASSERT_EQ(t.mapBuffer(7, d, i, refs[i]), 0);
        EXPECT_EQ(current_device_fake, 2);
    }
    EXPECT_EQ(t.opened, 4);
    EXPECT_EQ(t.grants, 4);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_EQ(t.fabric_device_entries_.size(), 1u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(std::get<0>(t.import_history[i]), i);
        EXPECT_EQ(std::get<1>(t.import_history[i]), i);
        if (i) EXPECT_NE(refs[i], refs[0]);
    }
    auto calls = set_device_calls.load();
    HipTransport::MappingPtr hit;
    for (int i = 0; i < 4; ++i) {
        ASSERT_EQ(t.mapBuffer(7, d, i, hit), 0);
        EXPECT_EQ(hit, refs[i]);
    }
    EXPECT_EQ(set_device_calls, calls);
    EXPECT_EQ(t.opened, 4);
}
TEST_F(MappingCacheCpu,
       FabricGenerationDropsAllCachedDevicesAndHoldsOldInFlight) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    std::vector<HipTransport::MappingPtr> old(4);
    for (int i = 0; i < 4; ++i) ASSERT_EQ(t.mapBuffer(7, d, i, old[i]), 0);
    logs.clear();
    d.shm_name = "generation-B";
    HipTransport::MappingPtr fresh;
    ASSERT_EQ(t.mapBuffer(7, d, 1, fresh), 0);
    EXPECT_EQ(unmap_calls, 0);
    ASSERT_EQ(logs.size(), 3u);
    EXPECT_NE(logs[0].find("event=replace"), std::string::npos);
    EXPECT_NE(logs[1].find("event=open"), std::string::npos);
    EXPECT_NE(logs[2].find("event=grant"), std::string::npos);
    EXPECT_NE(logs[1].find("attr_rc=0"), std::string::npos);
    const auto& group = t.fabric_device_entries_.begin()->second;
    EXPECT_EQ(group.shm_name, "generation-B");
    EXPECT_FALSE(group.by_device[0]);
    EXPECT_EQ(group.by_device[1], fresh);
    EXPECT_FALSE(group.by_device[2]);
    EXPECT_FALSE(group.by_device[3]);
    old.clear();
    EXPECT_EQ(unmap_calls, 4);
}
TEST_F(MappingCacheCpu, FabricLengthChangeReplacesTheWholeGroup) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr a, b, fresh;
    ASSERT_EQ(t.mapBuffer(7, d, 0, a), 0);
    ASSERT_EQ(t.mapBuffer(7, d, 1, b), 0);
    d.length *= 2;
    ASSERT_EQ(t.mapBuffer(7, d, 0, fresh), 0);
    EXPECT_NE(a, fresh);
    EXPECT_EQ(fresh->length, d.length);
    EXPECT_FALSE(t.fabric_device_entries_.begin()->second.by_device[1]);
}
TEST_F(MappingCacheCpu, FabricToIpcClearsGroupWithoutClosingHeldMappings) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr old0, old1, shared;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old0), 0);
    ASSERT_EQ(t.mapBuffer(7, d, 1, old1), 0);
    d.shm_name = "ipc-new";
    ASSERT_EQ(t.mapBuffer(7, d, 3, shared), 0);
    EXPECT_TRUE(t.fabric_device_entries_.empty());
    EXPECT_EQ(t.remap_entries_.size(), 1u);
    EXPECT_EQ(unmap_calls, 0);
    EXPECT_EQ(shared->kind, hip_share::Kind::kIpc);
    old0.reset();
    old1.reset();
    EXPECT_EQ(unmap_calls, 2);
}
TEST_F(MappingCacheCpu, IpcToFabricClearsSharedCacheAndKeepsHeldIpcAlive) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    d.shm_name = "ipc-old";
    HipTransport::MappingPtr old, fresh;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.shm_name = "fabric-new";
    ASSERT_EQ(t.mapBuffer(7, d, 2, fresh), 0);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_EQ(t.fabric_device_entries_.size(), 1u);
    EXPECT_EQ(close_calls, 0);
    old.reset();
    EXPECT_EQ(close_calls, 1);
}
TEST_F(MappingCacheCpu, PosixAndFabricTransitionsClearOppositeCache) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    d.shm_name = "posix-old";
    HipTransport::MappingPtr old, fresh, third;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.shm_name = "fabric-new";
    ASSERT_EQ(t.mapBuffer(7, d, 2, fresh), 0);
    EXPECT_TRUE(t.remap_entries_.empty());
    d.shm_name = "posix-final";
    ASSERT_EQ(t.mapBuffer(7, d, 3, third), 0);
    EXPECT_TRUE(t.fabric_device_entries_.empty());
    EXPECT_EQ(unmap_calls, 0);
    old.reset();
    fresh.reset();
    EXPECT_EQ(unmap_calls, 2);
}
TEST_F(MappingCacheCpu,
       FabricToSameProcessIpcDropsCacheAndUsesOriginalAddress) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr old, m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.shm_name = "same-process-export";
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_FALSE(m);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_TRUE(t.fabric_device_entries_.empty());
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(unmap_calls, 0);
    old.reset();
    EXPECT_EQ(unmap_calls, 1);
}
TEST_F(MappingCacheCpu, SharedToSameProcessIpcDropsStaleSharedCache) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    d.shm_name = "ipc-old";
    HipTransport::MappingPtr old, m;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.shm_name = "same-process-export";
    ASSERT_EQ(t.mapBuffer(7, d, 0, m), 0);
    EXPECT_FALSE(m);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_EQ(close_calls, 0);
    old.reset();
    EXPECT_EQ(close_calls, 1);
}
TEST_F(MappingCacheCpu, EnabledIpcAndPosixStillShareOneMapping) {
    for (const auto& name : {"ipc-handle", "posix-handle"}) {
        HipTransport t(0);
        t.fabric_per_device_ = true;
        BufferDesc d;
        d.shm_name = name;
        HipTransport::MappingPtr first, hit;
        ASSERT_EQ(t.mapBuffer(7, d, 0, first), 0);
        for (int i = 1; i < 4; ++i) {
            ASSERT_EQ(t.mapBuffer(7, d, i, hit), 0);
            EXPECT_EQ(first, hit);
        }
        EXPECT_EQ(t.opened, 1);
        EXPECT_EQ(t.grants, 0);
        EXPECT_TRUE(t.fabric_device_entries_.empty());
    }
    EXPECT_EQ(set_device_calls, 0);
}
TEST_F(MappingCacheCpu, FailedNewDeviceOpenPreservesOtherDevice) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr good, bad, hit;
    ASSERT_EQ(t.mapBuffer(7, d, 0, good), 0);
    t.fail_open = true;
    EXPECT_EQ(t.mapBuffer(7, d, 1, bad), -17);
    EXPECT_FALSE(bad);
    EXPECT_EQ(t.fabric_device_entries_.size(), 1u);
    ASSERT_EQ(t.mapBuffer(7, d, 0, hit), 0);
    EXPECT_EQ(hit, good);
    EXPECT_FALSE(t.fabric_device_entries_.begin()->second.by_device[1]);
    t.fail_open = false;
    ASSERT_EQ(t.mapBuffer(7, d, 1, bad), 0);
    EXPECT_NE(bad, good);
}
TEST_F(MappingCacheCpu, FailedOnlyDeviceOpenErasesEmptyGroup) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr m;
    t.fail_open = true;
    EXPECT_EQ(t.mapBuffer(7, d, 1, m), -17);
    EXPECT_TRUE(t.fabric_device_entries_.empty());
    t.fail_open = false;
    ASSERT_EQ(t.mapBuffer(7, d, 1, m), 0);
}
TEST_F(MappingCacheCpu,
       FailedContextSelectionLeavesOtherMappingAndRestoresDevice) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr a, b;
    ASSERT_EQ(t.mapBuffer(7, d, 0, a), 0);
    current_device_fake = 3;
    fail_set_device = 1;
    EXPECT_EQ(t.mapBuffer(7, d, 1, b), ERR_INVALID_ARGUMENT);
    EXPECT_EQ(current_device_fake, 3);
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(t.fabric_device_entries_.size(), 1u);
    EXPECT_FALSE(b);
}
TEST_F(MappingCacheCpu, InvalidLocalDeviceDoesNotChangeExistingGroup) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr a, b;
    ASSERT_EQ(t.mapBuffer(7, d, 0, a), 0);
    d.shm_name = "generation-B";
    EXPECT_EQ(t.mapBuffer(7, d, -1, b), ERR_INVALID_ARGUMENT);
    EXPECT_EQ(t.mapBuffer(7, d, 4, b), ERR_INVALID_ARGUMENT);
    EXPECT_EQ(t.fabric_device_entries_.begin()->second.shm_name,
              "generation-A");
    EXPECT_EQ(t.opened, 1);
}
TEST_F(MappingCacheCpu, FailedGrantRetainsOpenedDeviceForRetry) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr good, bad;
    ASSERT_EQ(t.mapBuffer(7, d, 0, good), 0);
    t.fail_grant = true;
    EXPECT_EQ(t.mapBuffer(7, d, 2, bad), -23);
    EXPECT_FALSE(bad);
    EXPECT_TRUE(t.fabric_device_entries_.begin()->second.by_device[2]);
    EXPECT_EQ(t.opened, 2);
    t.fail_grant = false;
    ASSERT_EQ(t.mapBuffer(7, d, 2, bad), 0);
    EXPECT_EQ(t.opened, 2);
    EXPECT_NE(good, bad);
}
TEST_F(MappingCacheCpu, AllDeviceAccessDoesNotMergeFabricMappings) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    t.all_devices = true;
    BufferDesc d;
    HipTransport::MappingPtr a, b;
    ASSERT_EQ(t.mapBuffer(7, d, 0, a), 0);
    ASSERT_EQ(t.mapBuffer(7, d, 1, b), 0);
    EXPECT_NE(a, b);
    EXPECT_EQ(t.opened, 2);
    EXPECT_TRUE(a->all_access);
    EXPECT_TRUE(b->all_access);
}
TEST_F(MappingCacheCpu,
       SegmentInvalidationClearsBothCacheTypesAndPreservesReferences) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc f, i;
    i.shm_name = "ipc-handle";
    i.addr += 4096;
    HipTransport::MappingPtr f0, f1, ipc, other;
    ASSERT_EQ(t.mapBuffer(7, f, 0, f0), 0);
    ASSERT_EQ(t.mapBuffer(7, f, 1, f1), 0);
    ASSERT_EQ(t.mapBuffer(7, i, 0, ipc), 0);
    ASSERT_EQ(t.mapBuffer(8, f, 0, other), 0);
    t.invalidateSegment(7);
    EXPECT_TRUE(t.remap_entries_.empty());
    EXPECT_EQ(t.fabric_device_entries_.size(), 1u);
    EXPECT_EQ(unmap_calls, 0);
    EXPECT_EQ(close_calls, 0);
    f0.reset();
    f1.reset();
    ipc.reset();
    EXPECT_EQ(unmap_calls, 2);
    EXPECT_EQ(close_calls, 1);
}
TEST_F(MappingCacheCpu, BindAllImportsOnEachDeviceAndRestoresCaller) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    t.metadata_->desc = std::make_shared<SegmentDesc>();
    t.metadata_->desc->buffers.push_back(BufferDesc{});
    current_device_fake = 3;
    ASSERT_EQ(t.bindSegment(7, -1), 0);
    EXPECT_EQ(current_device_fake, 3);
    EXPECT_EQ(t.opened, 4);
    EXPECT_EQ(t.fabric_device_entries_.size(), 1u);
}
TEST_F(MappingCacheCpu, BindOneSkipsNonHipBuffers) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    t.metadata_->desc = std::make_shared<SegmentDesc>();
    BufferDesc skip;
    skip.protocol = "rdma";
    t.metadata_->desc->buffers = {skip, BufferDesc{}};
    current_device_fake = 3;
    ASSERT_EQ(t.bindSegment(7, 1), 0);
    EXPECT_EQ(current_device_fake, 3);
    EXPECT_EQ(t.opened, 1);
    EXPECT_EQ(std::get<1>(t.import_history[0]), 1);
}
TEST_F(MappingCacheCpu, ConcurrentFabricFirstAccessOpensOncePerDevice) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    constexpr int n = 32;
    std::barrier start(n);
    std::vector<std::thread> threads;
    std::vector<HipTransport::MappingPtr> refs(n);
    for (int i = 0; i < n; ++i)
        threads.emplace_back([&, i] {
            current_device_fake = 3;
            start.arrive_and_wait();
            ASSERT_EQ(t.mapBuffer(7, d, i % 4, refs[i]), 0);
            EXPECT_EQ(current_device_fake, 3);
        });
    for (auto& th : threads) th.join();
    EXPECT_EQ(t.opened, 4);
    EXPECT_EQ(t.grants, 4);
    for (int i = 0; i < n; ++i) EXPECT_EQ(refs[i], refs[i % 4]);
    EXPECT_EQ(locked_logs, 0);
}
TEST_F(MappingCacheCpu, TransportDestructionDoesNotUnmapHeldDeviceReferences) {
    auto t = std::make_unique<HipTransport>(0);
    t->fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr held;
    ASSERT_EQ(t->mapBuffer(7, d, 1, held), 0);
    t.reset();
    EXPECT_EQ(unmap_calls, 0);
    held.reset();
    EXPECT_EQ(unmap_calls, 1);
}
TEST_F(MappingCacheCpu, PerDeviceQueryHoldsMappingAcrossInvalidation) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    HipTransport::MappingPtr held;
    attr_hook = [&] {
        t.invalidateSegment(7);
        EXPECT_TRUE(t.fabric_device_entries_.empty());
        EXPECT_EQ(unmap_calls, 0);
    };
    ASSERT_EQ(t.mapBuffer(7, d, 1, held), 0);
    EXPECT_TRUE(held);
    EXPECT_EQ(unmap_calls, 0);
    held.reset();
    EXPECT_EQ(unmap_calls, 1);
}
TEST_F(MappingCacheCpu,
       FabricConcurrentInvalidationKeepsReturnedReferencesAlive) {
    HipTransport t(0);
    t.fabric_per_device_ = true;
    BufferDesc d;
    std::barrier start(5);
    std::vector<std::thread> workers;
    std::vector<std::vector<HipTransport::MappingPtr>> holds(4);
    for (int dev = 0; dev < 4; ++dev)
        workers.emplace_back([&, dev] {
            current_device_fake = dev;
            start.arrive_and_wait();
            for (int i = 0; i < 32; ++i) {
                HipTransport::MappingPtr m;
                ASSERT_EQ(t.mapBuffer(7, d, dev, m), 0);
                holds[dev].push_back(std::move(m));
                std::this_thread::yield();
            }
        });
    workers.emplace_back([&] {
        start.arrive_and_wait();
        for (int i = 0; i < 64; ++i) {
            t.invalidateSegment(7);
            std::this_thread::yield();
        }
    });
    for (auto& thread : workers) thread.join();
    t.invalidateSegment(7);
    EXPECT_EQ(unmap_calls, 0);
    for (const auto& group : holds)
        for (const auto& m : group) {
            ASSERT_TRUE(m);
            EXPECT_EQ(m->shm_name, d.shm_name);
        }
    holds.clear();
    EXPECT_EQ(unmap_calls, t.opened.load());
    EXPECT_TRUE(t.fabric_device_entries_.empty());
}
TEST_F(MappingCacheCpu, EnabledIpcLengthChangeReplacesSharedMapping) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    d.shm_name = "ipc-handle";
    HipTransport::MappingPtr old, fresh;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.length *= 2;
    ASSERT_EQ(t.mapBuffer(7, d, 0, fresh), 0);
    EXPECT_NE(old, fresh);
    EXPECT_EQ(fresh->length, d.length);
    EXPECT_EQ(t.opened, 2);
    EXPECT_EQ(close_calls, 0);
    old.reset();
    EXPECT_EQ(close_calls, 1);
}
TEST_F(MappingCacheCpu, EnabledPosixLengthChangeReplacesSharedMapping) {
    HipTransport t(100);
    t.fabric_per_device_ = true;
    BufferDesc d;
    d.shm_name = "posix-handle";
    HipTransport::MappingPtr old, fresh;
    ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
    d.length *= 2;
    ASSERT_EQ(t.mapBuffer(7, d, 0, fresh), 0);
    EXPECT_NE(old, fresh);
    EXPECT_EQ(fresh->length, d.length);
    EXPECT_EQ(t.opened, 2);
    EXPECT_EQ(unmap_calls, 0);
    old.reset();
    EXPECT_EQ(unmap_calls, 1);
}
TEST_F(MappingCacheCpu, DisabledSharedLengthChangeKeepsBaselineFastHit) {
    for (const auto& name : {"ipc-handle", "posix-handle", "generation-A"}) {
        HipTransport t(0);
        BufferDesc d;
        d.shm_name = name;
        HipTransport::MappingPtr old, hit;
        ASSERT_EQ(t.mapBuffer(7, d, 0, old), 0);
        const auto original_length = d.length;
        d.length *= 2;
        ASSERT_EQ(t.mapBuffer(7, d, 0, hit), 0);
        EXPECT_EQ(old, hit);
        EXPECT_EQ(hit->length, original_length);
        EXPECT_EQ(t.opened, 1);
    }
}
}  // namespace mooncake
