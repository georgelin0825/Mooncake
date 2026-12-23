# CPU tests for HipTransport NoCU selection

The runner extracts the current production `submitDeviceCopies` method,
constructor NoCU configuration, boolean parser, configuration loading block,
and NoCU configuration tests. Their bodies are compiled unchanged against a
private fake HIP runtime. The generated source and extracted sections receive
SHA256 identities.

Four builds cover NoCU enum support present or absent and batch API support
present or absent. The fake header omits the enum in unsupported builds. Tests
cover default behavior, device and host copy selection, batch bypass, batch
fallback, enqueue failures, event failure draining, and mapping ownership.
They also run the same configuration tests registered in `config_test.cpp`.

Run from the repository root with an existing GoogleTest installation.

```sh
python3 mooncake-transfer-engine/tests/hip_copy_cpu/run.py \
  --output /tmp/mooncake-hip-copy-cpu --gtest-prefix /path/to/gtest/install
python3 mooncake-transfer-engine/tests/hip_copy_cpu/run.py \
  --output /tmp/mooncake-hip-copy-asan --gtest-prefix /path/to/gtest/install \
  --sanitize
```

Without `--gtest-prefix`, the runner uses `pkg-config` or the compiler's normal
GoogleTest library search paths. These tests use CPU memory only. They do not
validate real HIP device behavior, payloads, physical routes, or performance.
Device classification is supplied to the extracted submission method. Existing
registration and `prepareRequest` classification remain unchanged.

The remote-target device classification relies on the existing registration
contract. `registerLocalMemory` calls `pointerDevice` before publishing a share
handle and skips every pointer whose HIP attribute type is not
`hipMemoryTypeDevice`. Batch registration delegates to this same method. Fabric,
POSIX-fd, and IPC descriptors are all exported downstream of that check. The
same-process IPC shortcut also refers to exports recorded by this registration
path. Local targets are checked with `pointerDevice` in `prepareRequest`. Thus
remote host buffers registered through the supported API do not acquire a HIP
share descriptor. The CPU submission tests supply the resulting classification
and do not independently execute this registration or classification path.
