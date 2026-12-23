#!/usr/bin/env python3
"""Build CPU mapping tests from current production method bodies and fake HIP."""

import argparse
import hashlib
import json
import os
import pathlib
import shlex
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
SOURCE_FILES = {
    "transport": "mooncake-transfer-engine/src/transport/hip_transport/hip_transport.cpp",
    "header": "mooncake-transfer-engine/include/transport/hip_transport/hip_transport.h",
    "guard": "mooncake-transfer-engine/include/hip_device_guard.h",
    "trace": "mooncake-transfer-engine/include/transport/hip_transport/hip_mapping_trace.h",
    "trace_tests": "mooncake-transfer-engine/tests/hip_mapping_trace_test.cpp",
    "client": "mooncake-store/src/real_client.cpp",
}
CONCURRENCY_FILTER = (
    "MappingCacheCpu.ConcurrentFabricFirstAccessOpensOncePerDevice:"
    "MappingCacheCpu.FabricConcurrentInvalidationKeepsReturnedReferencesAlive"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def section(source, begin, end):
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError(
            f"Extraction boundaries are missing or ambiguous for {begin!r}"
        )
    start = source.index(begin)
    stop = source.index(end)
    if stop <= start:
        raise ValueError(f"Extraction boundaries reversed for {begin!r}")
    return source[start:stop]


def replace_marker(source, marker, replacement):
    if source.count(marker) != 1:
        raise ValueError(f"Expected one fixture marker {marker!r}")
    return source.replace(marker, replacement)


def generate(root, output):
    sources = {name: (root / path).read_text() for name, path in SOURCE_FILES.items()}
    source = sources["transport"]
    parts = {
        "environment_flag": section(
            source, "static bool envFlag(", "\n// Wrapper around hipMemImport"
        ),
        "remote_mapping": section(
            source,
            "struct HipTransport::RemoteMapping {",
            "\nHipTransport::HipTransport()",
        ),
        "fabric_kind": section(
            source, "static bool isFabricShmName(", "\n// Maps every chunk"
        ),
        "mapping_methods": section(
            source, "int HipTransport::mapBuffer(", "\nint HipTransport::relocate("
        ),
        "bind_and_invalidate": section(
            source,
            "int HipTransport::bindSegment(",
            "\nbool HipTransport::isFabricReachable(",
        ),
        "device_guard": section(
            sources["guard"], "class HipDeviceGuard {", "\n}  // namespace mooncake"
        ),
        "cache_members": section(
            sources["header"],
            "    std::unordered_map<std::pair<uint64_t, uint64_t>, MappingPtr, PairHash>\n        remap_entries_;",
            "    RWSpinlock remap_lock_;",
        ),
        "host_pin": section(
            sources["client"],
            "std::shared_ptr<RegisteredPinnedRegion> TryPinStoreSegment(",
            "\nbool ReleasePinnedRegionForFree(",
        ),
    }
    destructor = section(
        source, "HipTransport::~HipTransport()", "\nint HipTransport::install("
    )
    if not all(
        token in destructor
        for token in ("remap_entries_.clear();", "fabric_device_entries_.clear();")
    ):
        raise ValueError("Production destructor no longer clears both caches")
    if 'fabric_per_device_ = envFlag("MC_HIP_FABRIC_PER_DEVICE_MAPPING")' not in source:
        raise ValueError("Production environment selection changed")
    if "bool fabric_per_device_ = false;" not in sources["header"]:
        raise ValueError("Production per-device default changed")
    fixtures = {
        name: (HERE / name).read_text()
        for name in (
            "fake_runtime_prefix.cpp",
            "fake_runtime_suffix.cpp",
            "per_device_tests.cpp",
        )
    }
    prefix = replace_marker(
        fixtures["fake_runtime_prefix.cpp"],
        "// INSERT_DEVICE_GUARD",
        parts["device_guard"],
    )
    prefix = replace_marker(prefix, "// INSERT_CACHE_MEMBERS", parts["cache_members"])
    suffix = replace_marker(
        fixtures["fake_runtime_suffix.cpp"],
        "// INSERT_HOST_PIN_FUNCTION",
        parts["host_pin"],
    )
    functions = "\n".join(
        parts[name]
        for name in (
            "environment_flag",
            "remote_mapping",
            "fabric_kind",
            "mapping_methods",
            "bind_and_invalidate",
        )
    )
    generated = prefix + functions + suffix + fixtures["per_device_tests.cpp"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "mapping_cpu_generated.cpp").write_text(generated)
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    identity = {
        "checkout_commit": commit,
        "source_sha256": {
            SOURCE_FILES[name]: digest(text.encode()) for name, text in sources.items()
        },
        "extracted_parts_sha256": {
            name: digest(text.encode()) for name, text in parts.items()
        },
        "fixture_sha256": {
            name: digest(text.encode()) for name, text in fixtures.items()
        },
        "generated_sha256": digest(generated.encode()),
        "method_bodies_modified": False,
        "production_destructor_clear_checked_statically": True,
        "runtime_scope": "Fake HIP open, grant, metadata and memory lifetime. Locks use a shared_mutex adapter. Real HIP, device-context teardown, payload, route and performance are outside this test.",
    }
    (output / "source_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    return identity


def check_sources(root, identity):
    for relative, expected in identity["source_sha256"].items():
        if digest((root / relative).read_bytes()) != expected:
            raise ValueError(f"Source changed during test execution {relative}")
    for name, expected in identity.get("fixture_sha256", {}).items():
        if digest((HERE / name).read_bytes()) != expected:
            raise ValueError(f"Fixture changed during test execution {name}")


def gtest_flags(prefix):
    if prefix:
        candidates = [prefix / "lib/libgtest_main.a", prefix / "lib64/libgtest_main.a"]
        candidates.extend(prefix.glob("lib/*/libgtest_main.a"))
        for main in candidates:
            library = main.with_name("libgtest.a")
            if main.is_file() and library.is_file():
                return ["-isystem", str(prefix / "include")], [str(main), str(library)]
        raise ValueError("GoogleTest static libraries not found under --gtest-prefix")
    try:
        compile_flags = shlex.split(
            subprocess.check_output(["pkg-config", "--cflags", "gtest_main"], text=True)
        )
        link_flags = shlex.split(
            subprocess.check_output(["pkg-config", "--libs", "gtest_main"], text=True)
        )
        return compile_flags, link_flags
    except (OSError, subprocess.CalledProcessError):
        return [], ["-lgtest_main", "-lgtest"]


def execute(argv, output, name, timeout, env=None):
    with (output / (name + ".log")).open("w") as log:
        result = subprocess.run(
            argv,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            env=env,
            check=False,
        )
    record = {"argv": argv, "returncode": result.returncode}
    (output / (name + ".command.json")).write_text(json.dumps(record, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(
            f"{name} exited {result.returncode}, see {output / (name + '.log')}"
        )


def run(args):
    root = args.source_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "results.json"):
        (output / name).unlink(missing_ok=True)
    identity = generate(root, output)
    if args.generate_only:
        return
    compile_flags, link_flags = gtest_flags(args.gtest_prefix)
    binary = output / "mapping_cpu_tests"
    command = shlex.split(args.cxx) + [
        "-std=c++20",
        "-DUSE_HIP",
        "-DENABLE_MULTI_PROTOCOL",
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
    ]
    if args.sanitize:
        command += ["-fsanitize=address,undefined"]
    command += [
        "-I" + str(root / "mooncake-transfer-engine/include"),
        *compile_flags,
        str(root / SOURCE_FILES["trace_tests"]),
        str(output / "mapping_cpu_generated.cpp"),
        *link_flags,
        "-pthread",
        "-o",
        str(binary),
    ]
    execute(command, output, "compile", 180)
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("GTEST_")
    }
    if args.sanitize:
        environment["ASAN_OPTIONS"] = "detect_leaks=1"
        environment["UBSAN_OPTIONS"] = "halt_on_error=1"
    execute(
        [str(binary), "--gtest_output=json:" + str(output / "results.json")],
        output,
        "tests",
        args.timeout,
        environment,
    )
    if args.repeat_concurrency:
        execute(
            [
                str(binary),
                "--gtest_filter=" + CONCURRENCY_FILTER,
                "--gtest_repeat=" + str(args.repeat_concurrency),
            ],
            output,
            "concurrency",
            args.timeout,
            environment,
        )
    check_sources(root, identity)
    results = json.loads((output / "results.json").read_text())
    summary = {
        "tests": results["tests"],
        "failures": results["failures"],
        "errors": results["errors"],
        "concurrency_repetitions": args.repeat_concurrency,
        "sanitizers": args.sanitize,
        "source_identity_sha256": digest(
            (output / "source_identity.json").read_bytes()
        ),
        "gpu_used": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=pathlib.Path, default=HERE.parents[2])
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    parser.add_argument("--gtest-prefix", type=pathlib.Path)
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--repeat-concurrency", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    if args.repeat_concurrency < 0 or args.timeout <= 0:
        parser.error("repeat count must be nonnegative and timeout must be positive")
    run(args)


if __name__ == "__main__":
    main()
