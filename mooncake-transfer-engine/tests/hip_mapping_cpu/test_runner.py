"""CPU checks for source extraction and source identity bookkeeping."""

import importlib.util
import pathlib
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "mapping_cpu_runner", pathlib.Path(__file__).with_name("run.py")
)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class ExtractionTests(unittest.TestCase):
    def test_exact_section(self):
        self.assertEqual(
            RUNNER.section("a BEGIN body END z", "BEGIN", "END"), "BEGIN body "
        )

    def test_missing_boundary(self):
        with self.assertRaises(ValueError):
            RUNNER.section("BEGIN body", "BEGIN", "END")

    def test_ambiguous_boundary(self):
        for text in ("BEGIN BEGIN END", "BEGIN END END"):
            with self.assertRaises(ValueError):
                RUNNER.section(text, "BEGIN", "END")

    def test_reversed_boundary(self):
        with self.assertRaises(ValueError):
            RUNNER.section("END BEGIN", "BEGIN", "END")

    def test_fixture_marker_must_be_unique(self):
        self.assertEqual(
            RUNNER.replace_marker("a TOKEN b", "TOKEN", "body"), "a body b"
        )
        for text in ("", "TOKEN TOKEN"):
            with self.assertRaises(ValueError):
                RUNNER.replace_marker(text, "TOKEN", "body")

    def test_current_checkout_generation_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = RUNNER.generate(RUNNER.HERE.parents[2], pathlib.Path(directory))
            RUNNER.check_sources(RUNNER.HERE.parents[2], identity)
            generated = (
                pathlib.Path(directory) / "mapping_cpu_generated.cpp"
            ).read_bytes()
            self.assertEqual(RUNNER.digest(generated), identity["generated_sha256"])
            self.assertNotIn(b"// INSERT_", generated)
            self.assertFalse(identity["method_bodies_modified"])

    def test_source_change_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            source = root / "source.cpp"
            source.write_text("before")
            identity = {
                "source_sha256": {source.name: RUNNER.digest(source.read_bytes())}
            }
            RUNNER.check_sources(root, identity)
            source.write_text("after")
            with self.assertRaises(ValueError):
                RUNNER.check_sources(root, identity)


if __name__ == "__main__":
    unittest.main()
