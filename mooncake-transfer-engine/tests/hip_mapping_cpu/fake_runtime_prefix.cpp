// CPU harness with exact extracted candidate mapping functions.
// HIP open/grant, the surrounding transport, and lock implementation are
// simulated.
#include <gtest/gtest.h>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <functional>
#include <tuple>
#include <cstring>
#include <unistd.h>
#include "transport/hip_transport/hip_mapping_trace.h"
namespace mooncake {
thread_local int write_depth = 0;
thread_local int current_device_fake = 0;
thread_local bool get_device_fails = false;
std::atomic<int> get_device_calls{0}, close_calls{0}, unmap_calls{0},
    free_calls{0}, locked_logs{0};
std::mutex log_mutex;
std::vector<std::string> logs;
constexpr int hipSuccess = 0;
using hipDeviceptr_t = uintptr_t;
int hipGetDevice(int* p) {
    ++get_device_calls;
    if (get_device_fails) return -1;
    *p = current_device_fake;
    return 0;
}
using hipError_t = int;
struct hipPointerAttribute_t {
    int type = 0, device = -1;
};
thread_local int fake_last_error = 0, fake_attr_result = 0;
std::atomic<int> attr_calls{0}, peek_calls{0}, clear_calls{0};
thread_local std::function<void()> attr_hook;
thread_local int fail_set_device = -1;
std::atomic<int> set_device_calls{0};
int hipSetDevice(int n) {
    ++set_device_calls;
    if (n == fail_set_device) {
        fake_last_error = 97;
        return 97;
    }
    current_device_fake = n;
    return 0;
}
int hipPeekAtLastError() {
    ++peek_calls;
    return fake_last_error;
}
int hipGetLastError() {
    ++clear_calls;
    int old = fake_last_error;
    fake_last_error = 0;
    return old;
}
int hipPointerGetAttributes(hipPointerAttribute_t* attr, const void*) {
    EXPECT_EQ(write_depth, 0);
    ++attr_calls;
    if (attr_hook) attr_hook();
    if (fake_attr_result) {
        fake_last_error = fake_attr_result;
        return fake_attr_result;
    }
    attr->type = 2;
    attr->device = current_device_fake;
    return hipSuccess;
}
int hipIpcCloseMemHandle(void*) {
    ++close_calls;
    return 0;
}
int hipMemUnmap(hipDeviceptr_t, uint64_t) {
    ++unmap_calls;
    return 0;
}
int hipMemAddressFree(hipDeviceptr_t, uint64_t) {
    ++free_calls;
    return 0;
}
namespace hip_share {
enum class Kind { kUnknown, kIpc, kPosixFd, kFabric };
struct Descriptor {
    Kind kind = Kind::kFabric;
    std::vector<int> chunks;
};
bool decodeFromShmName(const std::string& name, Descriptor& d) {
    if (name == "bad-handle") return false;
    d.kind = name.starts_with("ipc")     ? Kind::kIpc
             : name.starts_with("posix") ? Kind::kPosixFd
                                         : Kind::kFabric;
    d.chunks = {1, 2, 3};
    return true;
}
const char* kindName(Kind kind) {
    switch (kind) {
        case Kind::kIpc:
            return "ipc";
        case Kind::kPosixFd:
            return "posixfd";
        case Kind::kFabric:
            return "fabric";
        default:
            return "unknown";
    }
}
}
using SegmentID = uint64_t;
constexpr int ERR_INVALID_ARGUMENT = -11, ERR_DEVICE_NOT_FOUND = -12;
bool checkHip(int rc, const char*) { return rc == hipSuccess; }
struct RWSpinlock {
    std::shared_mutex lock;
    struct ReadGuard {
        RWSpinlock& p;
        explicit ReadGuard(RWSpinlock& q) : p(q) { p.lock.lock_shared(); }
        ~ReadGuard() { p.lock.unlock_shared(); }
    };
    struct WriteGuard {
        RWSpinlock& p;
        explicit WriteGuard(RWSpinlock& q) : p(q) {
            p.lock.lock();
            ++write_depth;
        }
        ~WriteGuard() {
            --write_depth;
            p.lock.unlock();
        }
    };
};
struct FakeLog {
    std::ostringstream text;
    template <class T>
    FakeLog& operator<<(const T& t) {
        text << t;
        return *this;
    }
    ~FakeLog() {
        if (write_depth) ++locked_logs;
        std::lock_guard g(log_mutex);
        logs.push_back(text.str());
    }
};
#define LOG(level) FakeLog()
struct BufferDesc {
    uint64_t addr = 0x1000, length = 4096;
    std::string shm_name = "generation-A";
    std::string protocol = "hip";
};
bool isLocalIpcExport(uint64_t, const std::string& name) {
    return name == "same-process-export";
}
struct PairHash {
    size_t operator()(const std::pair<uint64_t, uint64_t>& k) const {
        return std::hash<uint64_t>{}(k.first) ^
               (std::hash<uint64_t>{}(k.second) << 1);
    }
};
// INSERT_DEVICE_GUARD
struct SegmentDesc {
    std::string name = "peer";
    std::vector<BufferDesc> buffers;
};
struct FakeMetadata {
    std::shared_ptr<SegmentDesc> desc;
    std::shared_ptr<SegmentDesc> getSegmentDescByID(uint64_t) { return desc; }
};
class HipTransport {
   public:
    struct RemoteMapping;
    using MappingPtr = std::shared_ptr<RemoteMapping>;
    // INSERT_CACHE_MEMBERS
    bool fabric_per_device_ = false;
    int num_devices_ = 4;
    std::shared_ptr<FakeMetadata> metadata_ = std::make_shared<FakeMetadata>();
    std::vector<std::tuple<int, int, hip_share::Kind>> import_history;
    void invalidateSegment(SegmentID);
    int bindSegment(SegmentID, int);
    RWSpinlock remap_lock_;
    hip_mapping_trace::Limiter mapping_trace_;
    std::atomic<int> opened{0}, grants{0};
    bool fail_open = false, fail_grant = false, all_devices = false;
    explicit HipTransport(uint64_t limit) : mapping_trace_(limit) {}
    int mapBuffer(uint64_t, const BufferDesc&, int, MappingPtr&);
    int mapBufferLocked(uint64_t, const BufferDesc&, int, MappingPtr&,
                        hip_mapping_trace::Records*, int);
    void emitMappingTrace(const hip_mapping_trace::Record&);
    int openMapping(const BufferDesc&, int, MappingPtr&);
    int grantAccess(RemoteMapping&, int);
};
