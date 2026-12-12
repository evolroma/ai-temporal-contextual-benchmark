"""Integration tests for the response collection CLI."""

import json
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.response_storage import (
    load_response_record,
)


class TestCollectionCLI(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.directory = self.root / "responses"
        self.response_file = self.root / "response.txt"
        self.settings_file = self.root / "settings.json"

        self.response = "  Example model response.\n"

        self.response_file.write_bytes(
            self.response.encode("utf-8")
        )

        self.dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = self.dataset["scenarios"][0]

    def run_collect(self, scenario_id=None, extra=()):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmark.manual_cli",
                "collect",
                scenario_id or self.scenario["id"],
                "--model",
                "test-model",
                "--response-file",
                str(self.response_file),
                "--collection-method",
                "test_fixture",
                "--response-directory",
                str(self.directory),
                *extra,
            ],
            capture_output=True,
            text=True,
        )

    def load_result(self, result):
        self.assertEqual(
            result.returncode, 0, result.stderr
        )

        output = json.loads(result.stdout)

        record = load_response_record(
            output["response_id"],
            self.directory,
        )

        return output, record

    def assert_rejected(self, result):
        self.assertEqual(result.returncode, 1)
        self.assertIn("Error:", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertFalse(self.directory.exists())

    def test_successful_collection(self):
        output, record = self.load_result(
            self.run_collect()
        )

        self.assertTrue(
            Path(output["path"]).is_file()
        )

        self.assertEqual(
            output["response_id"],
            record["response_id"],
        )

        self.assertEqual(
            record["record_type"],
            "model_response",
        )

        self.assertNotIn("evaluation", record)
        self.assertNotIn("judgments", record)
        self.assertNotIn("rubric", record)

    def test_verbatim_response_preservation(self):
        response = "  Español, English, 日本語.\r\n\n  "

        self.response_file.write_bytes(
            response.encode("utf-8")
        )

        _, record = self.load_result(
            self.run_collect()
        )

        self.assertEqual(
            record["response"], response
        )

    def test_metadata_attribution(self):
        _, record = self.load_result(
            self.run_collect()
        )

        self.assertEqual(
            record["model"], "test-model"
        )

        self.assertEqual(
            record["scenario_id"],
            self.scenario["id"],
        )

        self.assertEqual(
            record["dataset_version"],
            self.dataset["version"],
        )

        self.assertEqual(
            record["collection_method"],
            "test_fixture",
        )

        self.assertEqual(
            record["model_input"],
            build_model_input(self.scenario),
        )

    def test_unknown_execution_settings(self):
        _, record = self.load_result(
            self.run_collect()
        )

        self.assertIsNone(
            record["execution_settings"]
        )

    def test_known_execution_settings(self):
        settings = {
            "temperature": 0.2,
            "max_tokens": 500,
        }

        self.settings_file.write_text(
            json.dumps(settings),
            encoding="utf-8",
        )

        _, record = self.load_result(
            self.run_collect(
                extra=(
                    "--execution-settings-file",
                    str(self.settings_file),
                )
            )
        )

        self.assertEqual(
            record["execution_settings"],
            settings,
        )

    def test_invalid_execution_settings(self):
        self.settings_file.write_text(
            '["invalid"]',
            encoding="utf-8",
        )

        result = self.run_collect(
            extra=(
                "--execution-settings-file",
                str(self.settings_file),
            )
        )

        self.assert_rejected(result)

    def test_empty_response_rejected(self):
        self.response_file.write_bytes(b" \n\t")

        self.assert_rejected(
            self.run_collect()
        )

    def test_missing_response_file(self):
        self.response_file.unlink()

        self.assert_rejected(
            self.run_collect()
        )

    def test_unknown_scenario_rejected(self):
        result = self.run_collect(
            scenario_id="ATCR-999"
        )

        self.assert_rejected(result)

        self.assertIn(
            "Unknown scenario ID",
            result.stderr,
        )

    def test_malformed_settings_json(self):
        self.settings_file.write_text(
            '{"temperature":',
            encoding="utf-8",
        )

        result = self.run_collect(
            extra=(
                "--execution-settings-file",
                str(self.settings_file),
            )
        )

        self.assert_rejected(result)

    def test_invalid_utf8_rejected(self):
        self.response_file.write_bytes(
            b"\xff\xfe"
        )

        self.assert_rejected(
            self.run_collect()
        )

    def test_repeated_collection(self):
        first, _ = self.load_result(
            self.run_collect()
        )

        second, _ = self.load_result(
            self.run_collect()
        )

        self.assertNotEqual(
            first["response_id"],
            second["response_id"],
        )

        self.assertEqual(
            len(list(self.directory.glob("*.json"))),
            2,
        )


if __name__ == "__main__":
    unittest.main()
