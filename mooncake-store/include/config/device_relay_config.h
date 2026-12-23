#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mooncake {

struct DeviceRelayConfig {
    // Device memory to reserve for staging on each device; 0 leaves the
    // relay off.
    size_t staging_bytes = 0;
    // Largest piece moved in one round. Half of a device's slots stage this
    // client's own transfers, the other half serve its peers.
    size_t slot_bytes = 16ull << 20;
    // Devices holding staging memory; empty means every visible device.
    std::vector<int32_t> devices;
    // Also relay to other processes on this host.
    bool same_host = false;
    // Smaller transfers stay on the transfer engine.
    size_t min_bytes = 0;
    // Also relay transfers whose local buffer is device memory.
    bool device_source = true;
    // Rounds of one operation that run at once, each in a slot of its own.
    size_t rounds_in_flight = 1;
    // Registered device buffers the owner can open skip this client's slot
    // (opt-in).
    bool direct = false;
    // Host memory of another host goes through the relay or fails. Holds
    // even when the rest of the configuration leaves the relay off.
    bool strict = false;
    // Port of the relay service; 0 takes a free one.
    uint16_t port = 0;
    // Tests only: stage in host memory on this many simulated devices
    // instead of device memory; 0 stages on the accelerators.
    size_t host_staging_devices = 0;
    // Tests only, with host staging: every buffer of the process counts as
    // device memory of this device.
    std::optional<int32_t> simulated_device;
    // Tests only, with host staging: relay endpoints by segment or host.
    std::unordered_map<std::string, std::string> peers;
    // Serve a request in one hop when the requester's slot is mapped here.
    bool one_hop = true;
    // Opt-in for staged owner one-hop copies whose source is ready and whose
    // destination has no prior access in flight. Direct requests are excluded.
    bool owner_one_hop_buffers_ready = false;

    static DeviceRelayConfig FromEnvironment();
};

// "0,2,3" as device ids, each once and in the order given. Nullopt for
// anything that is not a list of non-negative integers.
std::optional<std::vector<int32_t>> ParseDeviceRelayDevices(
    std::string_view text);

// "<segment or host>=<host>:<port>,..." as a map. Nullopt for anything else.
std::optional<std::unordered_map<std::string, std::string>>
ParseDeviceRelayPeers(std::string_view text);

}  // namespace mooncake
