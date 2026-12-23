#!/usr/bin/env python3
"""Exercise the production batch_put_from binding with CPU-only client doubles."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest


class SourceReadyBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import nanobind
        except ImportError:
            raise unittest.SkipTest("nanobind is required for binding compilation")
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise unittest.SkipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[2]
        production = (root / "mooncake-integration/store/store_py.cpp").read_text()
        start = production.index('        .def(\n            "batch_put_from",')
        end = production.index("\n        .def(", start + 1)
        binding = production[start:end]
        cls.directory = tempfile.TemporaryDirectory(prefix="source-ready-binding-")
        directory = Path(cls.directory.name)
        source = directory / "binding.cpp"
        source.write_text(
            r"""
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
namespace py = nanobind;
#define LOG(level) std::cerr
struct ReplicateConfig { int marker = 0; };
enum class ErrorCode { INVALID_PARAMS = -1 };
int to_py_ret(ErrorCode value) { return static_cast<int>(value); }
struct PyClient {
    virtual ~PyClient() = default;
    virtual std::vector<int> batch_put_from(
        const std::vector<std::string>& keys, const std::vector<void*>&,
        const std::vector<size_t>&, const ReplicateConfig& config) {
        return std::vector<int>(keys.size(), 10 + config.marker);
    }
};
struct RealClient : PyClient {
    std::vector<int> batch_put_from(
        const std::vector<std::string>& keys, const std::vector<void*>&,
        const std::vector<size_t>&, const ReplicateConfig& config,
        bool source_ready) {
        return std::vector<int>(keys.size(), (source_ready ? 20 : 10) + config.marker);
    }
};
struct MooncakeStorePyWrapper {
    std::shared_ptr<PyClient> store_;
    explicit MooncakeStorePyWrapper(bool real) {
        if (real) store_ = std::make_shared<RealClient>();
        else store_ = std::make_shared<PyClient>();
    }
};
NB_MODULE(_source_ready_binding_test, m) {
    py::class_<ReplicateConfig>(m, "ReplicateConfig")
        .def(py::init<>()).def_rw("marker", &ReplicateConfig::marker);
    py::class_<MooncakeStorePyWrapper>(m, "Store")
        .def(py::init<bool>())
"""
            + binding
            + ";\n}\n"
        )
        library = directory / (
            "_source_ready_binding_test" + sysconfig.get_config_var("EXT_SUFFIX")
        )
        package = Path(nanobind.__file__).resolve().parent
        command = [
            compiler,
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O0",
            "-I" + sysconfig.get_paths()["include"],
            "-I" + nanobind.include_dir(),
            "-I" + str(package / "ext/robin_map/include"),
            str(source),
            str(Path(nanobind.source_dir()) / "nb_combined.cpp"),
            "-pthread",
            "-o",
            str(library),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if completed.returncode:
            raise AssertionError(completed.stdout + completed.stderr)
        spec = importlib.util.spec_from_file_location(
            "_source_ready_binding_test", library
        )
        cls.module = importlib.util.module_from_spec(spec)
        # Keep the extension registered until interpreter shutdown so nanobind
        # can release its default argument objects during normal module cleanup.
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_legacy_three_arguments(self):
        self.assertEqual(
            self.module.Store(True).batch_put_from(["k"], [4096], [32]), [10]
        )

    def test_legacy_four_arguments(self):
        config = self.module.ReplicateConfig()
        config.marker = 7
        self.assertEqual(
            self.module.Store(True).batch_put_from(["k"], [4096], [32], config), [17]
        )

    def test_explicit_false_preserves_legacy_path(self):
        self.assertEqual(
            self.module.Store(True).batch_put_from(
                ["k"], [4096], [32], source_ready=False
            ),
            [10],
        )

    def test_true_reaches_local_overload(self):
        self.assertEqual(
            self.module.Store(True).batch_put_from(
                ["k"], [4096], [32], source_ready=True
            ),
            [20],
        )

    def test_config_and_true_are_both_preserved(self):
        config = self.module.ReplicateConfig()
        config.marker = 3
        self.assertEqual(
            self.module.Store(True).batch_put_from(
                ["a", "b"], [1, 2], [8, 9], config, source_ready=True
            ),
            [23, 23],
        )

    def test_source_ready_is_keyword_only(self):
        with self.assertRaises(TypeError):
            self.module.Store(True).batch_put_from(
                ["k"], [4096], [32], self.module.ReplicateConfig(), True
            )

    def test_original_keyword_names_stay_supported(self):
        self.assertEqual(
            self.module.Store(True).batch_put_from(
                keys=["k"], buffer_ptrs=[4096], sizes=[32], source_ready=True
            ),
            [20],
        )

    def test_dummy_true_is_explicitly_rejected(self):
        self.assertEqual(
            self.module.Store(False).batch_put_from(
                ["a", "b"], [1, 2], [8, 9], source_ready=True
            ),
            [-1, -1],
        )

    def test_dummy_default_stays_supported(self):
        self.assertEqual(
            self.module.Store(False).batch_put_from(["k"], [4096], [32]), [10]
        )


if __name__ == "__main__":
    unittest.main()
