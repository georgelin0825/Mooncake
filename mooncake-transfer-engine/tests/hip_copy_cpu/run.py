#!/usr/bin/env python3
"""Run the unchanged production submission body with CPU fake HIP in four builds."""

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import shlex

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "mapping_cpu_runner", HERE.parent / "hip_mapping_cpu/run.py"
)
SUPPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUPPORT)


def generate(root, output):
    files = {
        "transport": "mooncake-transfer-engine/src/transport/hip_transport/hip_transport.cpp",
        "config": "mooncake-transfer-engine/src/config.cpp",
        "config_header": "mooncake-transfer-engine/include/config.h",
        "config_tests": "mooncake-transfer-engine/tests/config_test.cpp",
    }
    sources = {key: (root / name).read_text() for key, name in files.items()}
    section = SUPPORT.section
    transport = sources["transport"]
    constructor = section(
        transport, "HipTransport::HipTransport()", "\nHipTransport::~HipTransport()"
    )
    parts = {
        "CONSTRUCTOR_CONFIGURATION": section(
            constructor,
            "#ifdef MC_HIP_HAS_MEMCPY_D2D_NOCU",
            "    fabric_per_device_ =",
        ),
        "COMPLETION_STRUCT": section(
            transport, "struct HipCompletionEvent {", "\nvoid releaseCompletionEvent("
        ),
        "SUBMISSION_METHOD": section(
            transport,
            "Status HipTransport::submitDeviceCopies(",
            "\nStatus HipTransport::submitRequests(",
        ),
        "BOOL_PARSER": section(
            sources["config"], "bool parseBoolConfigEnv(", "\n// Parses an all|local"
        ),
        "CONFIG_LOADER": section(
            sources["config"],
            '    if (const char* value = std::getenv("MC_HIP_D2D_NOCU"))',
            '    if (const char* value = std::getenv("MC_HIP_KFD_PIN_FIX"))',
        ),
        "CONFIG_TESTS": section(
            sources["config_tests"],
            "class HipD2DNoCuConfigTest",
            "\nclass IbTimeoutEnvTest",
        ),
    }
    member = "bool hip_d2d_nocu = false;"
    if sources["config_header"].count(member) != 1:
        raise ValueError("Expected the production default-off config member")
    parts["CONFIG_MEMBER"] = member
    fixture = (HERE / "fake_runtime.cpp").read_text()
    generated = fixture
    for key, value in parts.items():
        generated = SUPPORT.replace_marker(generated, "// INSERT_" + key, value)
    output.mkdir(parents=True, exist_ok=True)
    (output / "copy_cpu_generated.cpp").write_text(generated)
    identity = {
        "source_sha256": {
            files[key]: SUPPORT.digest(text.encode()) for key, text in sources.items()
        },
        "extracted_parts_sha256": {
            key: SUPPORT.digest(text.encode()) for key, text in parts.items()
        },
        "fixture_sha256": SUPPORT.digest(fixture.encode()),
        "generated_sha256": SUPPORT.digest(generated.encode()),
        "production_method_body_modified": False,
        "scope": "CPU fake HIP submission, copy-kind selection, config and failure handling. No real GPU, payload or performance proof.",
    }
    (output / "source_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    return identity


def run(args):
    root, output = args.source_root.resolve(), args.output.resolve()
    identity = generate(root, output)
    includes, libraries = SUPPORT.gtest_flags(args.gtest_prefix)
    records = []
    for nocu in (False, True):
        for batch in (False, True):
            name = f"nocu{int(nocu)}_batch{int(batch)}"
            command = shlex.split(args.cxx) + [
                "-std=c++17",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fno-omit-frame-pointer",
            ]
            if args.sanitize:
                command += ["-fsanitize=address,undefined", "-no-pie"]
            if nocu:
                command += ["-DMC_HIP_HAS_MEMCPY_D2D_NOCU"]
            if batch:
                command += ["-DMC_HIP_HAS_MEMCPY_BATCH"]
            binary = output / name
            command += [
                *includes,
                str(output / "copy_cpu_generated.cpp"),
                *libraries,
                "-pthread",
                "-o",
                str(binary),
            ]
            SUPPORT.execute(command, output, name + "_compile", 180)
            env = {
                key: val
                for key, val in os.environ.items()
                if not key.startswith("GTEST_")
            }
            if args.sanitize:
                env.update(
                    ASAN_OPTIONS="detect_leaks=1", UBSAN_OPTIONS="halt_on_error=1"
                )
            results = output / (name + "_results.json")
            SUPPORT.execute(
                [str(binary), "--gtest_output=json:" + str(results)],
                output,
                name + "_tests",
                60,
                env,
            )
            result = json.loads(results.read_text())
            records.append(
                dict(
                    name=name,
                    tests=result["tests"],
                    failures=result["failures"],
                    binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                )
            )
    for name, digest in identity["source_sha256"].items():
        if SUPPORT.digest((root / name).read_bytes()) != digest:
            raise ValueError("Production source changed during CPU tests " + name)
    report = dict(
        passed=True,
        sanitize=args.sanitize,
        configurations=records,
        real_GPU_used=False,
        production_method_body_modified=False,
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=pathlib.Path, default=HERE.parents[2])
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--gtest-prefix", type=pathlib.Path)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--sanitize", action="store_true")
    run(parser.parse_args())
