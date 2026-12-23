# HIP mapping CPU regression tests

This standalone GoogleTest runner exercises the current mapping cache implementation without a GPU, HIP headers, or HIP libraries. It uses a C++20 host compiler, Python 3.10 or newer, and an installed GoogleTest development package. It does not modify production files or build the complete Transfer Engine.

Run it from the repository root.

```bash
python3 mooncake-transfer-engine/tests/hip_mapping_cpu/run.py \
  --output /tmp/mooncake-mapping-cpu \
  --sanitize --repeat-concurrency 100
```

GoogleTest is discovered through `pkg-config gtest_main` or the compiler's normal include and library search paths. A separate installation can be selected with `--gtest-prefix /path/to/prefix`. `--cxx` selects a host compiler command and defaults to `CXX` or `c++`. Sanitizers are optional. The `--sanitize` mode enables AddressSanitizer and UndefinedBehaviorSanitizer with leak detection and stops on an undefined-behavior finding.

The runner extracts method bodies from the selected checkout on every invocation. It includes the mapping methods, mapping representation, cache member declarations, device guard, segment binding and invalidation, and Store host-pointer observation. The existing `hip_mapping_trace_test.cpp` is compiled directly from that checkout. Generated C++ and binaries stay in the specified output directory.

`source_identity.json` records the checkout commit when available, hashes of all source inputs, exact extracted sections, fixtures, and generated C++. Each extraction boundary and fixture marker must occur exactly once. Changed production sources are detected again after execution. The production transport destructor's cache clearing is checked statically. `--source-root` allows an explicit checkout, and `--generate-only` produces the source and identity record without compiling.

Run the Python extraction checks separately.

```bash
python3 -m unittest discover \
  -s mooncake-transfer-engine/tests/hip_mapping_cpu -p 'test_runner.py'
```

## Coverage and limits

At the validated dcb implementation, the complete run contains 65 tests. These cover mapping reuse, generation and length changes, fabric/IPC/POSIX transitions, failed import and grant retries, device selection, in-flight references, invalidation, pointer observation, default-off behavior, and trace formatting. The optional concurrency run repeats two selected cache cases, so `--repeat-concurrency 100` adds 200 case executions.

The surrounding transport and HIP open, grant, pointer, unmap, and free operations are simulated. Metadata and share-handle decoding are fixtures, and locking uses a `std::shared_mutex` adapter. Cache method bodies and the device guard come from production source. These tests establish behavior in that simulated environment. Actual HIP import, GPU context teardown, physical routes, payload correctness, bandwidth, and complete transport destruction require separate evidence.

The enabled-mode IPC/POSIX length tests reproduce the shared-cache fast-hit regression. They fail against the preceding 804 implementation and pass with the dcb fix. The disabled-mode test preserves the baseline behavior. All test bodies originated in the per-device review fixtures. Host-pointer observation tests are retained so extraction continues to cover the surrounding pointer-lifetime change.

Compilation commands, test logs, GoogleTest JSON, optional concurrency logs, and `summary.json` are stored under the output directory. A failing compiler or test produces a nonzero runner exit. No generated results are checked into the repository.
