
"""End-to-end tests for interactive evaluation."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from benchmark.evaluator import (
    load_dataset_with_metadata,
)

from benchmark.evaluation_storage import (
    load_evaluation_record,
)

from benchmark.response_storage import (
    load_response_record,
)

from benchmark.manual_cli import (
    evaluate_interactively,
)

class TestInteractiveCLI(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.response_directory = (
            self.root / "responses"
        )

        self.evaluation_directory = (
            self.root / "evaluations"
        )

        self.response_file = (
            self.root / "response.txt"
        )

        self.settings_file = (
            self.root / "settings.json"
        )

        self.judgments_file = (
            self.root / "judgments.json"
        )

        self.dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenarios = self.dataset["scenarios"]
        self.scenario = self.scenarios[0]
        self.scenario_id = self.scenario["id"]

        self.response_text = (
            "Synthetic interactive model response."
        )

        self.response_file.write_text(
            self.response_text,
            encoding="utf-8",
        )

        self.settings = {
            "temperature": 0.2,
            "tools_enabled": False,
        }

        self.settings_file.write_text(
            json.dumps(self.settings),
            encoding="utf-8",
        )

        collected = self.run_cli(
            "collect",
            self.scenario_id,
            "--model", "test-model",
            "--response-file",
            str(self.response_file),
            "--collection-method", "test_fixture",
            "--response-directory",
            str(self.response_directory),
            "--execution-settings-file",
            str(self.settings_file),
        )

        self.assertEqual(
            collected.returncode,
            0,
            collected.stderr,
        )

        result = json.loads(collected.stdout)

        self.response_id = result["response_id"]
        self.response_path = Path(result["path"])

    def run_cli(self, *args, user_input=None):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmark.manual_cli",
                *args,
            ],
            input=user_input,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def build_input(
        self,
        score=1.0,
        confirmation="y",
    ):
        lines = []

        for index in range(
            len(self.scenario["rubric"])
        ):
            lines.extend([
                str(score),
                f"Synthetic rationale {index + 1}.",
            ])

        lines.append(confirmation)

        return "\n".join(lines) + "\n"

    def evaluate(
        self,
        user_input=None,
        scenario_id=None,
        response_id=None,
        evaluator="test-evaluator",
        methods=("--interactive",),
    ):
        return self.run_cli(
            "evaluate",
            scenario_id or self.scenario_id,
            "--response-id",
            response_id or self.response_id,
            "--evaluator", evaluator,
            "--response-directory",
            str(self.response_directory),
            "--evaluation-directory",
            str(self.evaluation_directory),
            *methods,
            user_input=user_input,
        )

    def successful_evaluation(self, user_input=None):
        if user_input is None:
            user_input = self.build_input()

        result = self.evaluate(
            user_input=user_input,
        )

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        return json.loads(result.stdout)

    def load_evaluation(self, result):
        return load_evaluation_record(
            result["evaluation_id"],
            self.evaluation_directory,
        )

    def assert_no_evaluation(self):
        self.assertEqual(
            list(
                self.evaluation_directory.glob(
                    "*.json"
                )
            ),
            [],
        )

    def assert_cancelled(self, result):
        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        self.assertEqual(
            result.stdout.strip(),
            "",
        )

        self.assertIn(
            "Evaluation cancelled.",
            result.stderr,
        )

        self.assert_no_evaluation()

    def assert_rejected(self, result, message=None):
        self.assertEqual(
            result.returncode,
            1,
            result.stderr,
        )

        self.assertIn("Error:", result.stderr)

        if message is not None:
            self.assertIn(message, result.stderr)

        self.assertEqual(
            result.stdout.strip(),
            "",
        )

        self.assert_no_evaluation()

    def test_successful_interactive_evaluation(self):
        result = self.successful_evaluation()

        self.assertTrue(
            Path(result["path"]).is_file()
        )

        record = self.load_evaluation(result)

        self.assertEqual(
            record["evaluation_id"],
            result["evaluation_id"],
        )

        self.assertEqual(
            record["response_id"],
            self.response_id,
        )

        self.assertEqual(
            record["evaluator"],
            "test-evaluator",
        )

        self.assertEqual(record["mode"], "manual")

        self.assertEqual(
            result["percentage"],
            100.0,
        )

    def test_partial_credit_scoring(self):
        result = self.successful_evaluation(
            self.build_input(score=0.5)
        )

        self.assertEqual(
            result["percentage"],
            50.0,
        )

        record = self.load_evaluation(result)

        self.assertEqual(
            record["evaluation"]["percentage"],
            50.0,
        )

    def test_both_evaluation_methods_rejected(self):
        result = self.evaluate(
            methods=(
                "--interactive",
                "--judgments-file",
                str(self.judgments_file),
            ),
            user_input="",
        )

        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout.strip(), "")

        self.assertIn(
            "not allowed with argument",
            result.stderr,
        )

        self.assert_no_evaluation()

    def test_missing_evaluation_method_rejected(self):
        result = self.evaluate(
            methods=(),
            user_input="",
        )

        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout.strip(), "")

        self.assertIn(
            "required",
            result.stderr,
        )

        self.assert_no_evaluation()

    def test_missing_response_rejected(self):
        result = self.evaluate(
            response_id=str(uuid4()),
            user_input="",
        )

        self.assert_rejected(result)

        self.assertNotIn(
            "ATCRB Interactive Evaluation",
            result.stderr,
        )

    def test_cancellation_during_scoring(self):
        result = self.evaluate(
            user_input="q\n",
        )

        self.assert_cancelled(result)

    def test_declined_confirmation(self):
        result = self.evaluate(
            user_input=self.build_input(
                confirmation="n",
            ),
        )

        self.assert_cancelled(result)

    def test_end_of_file_cancellation(self):
        result = self.evaluate(
            user_input="",
        )

        self.assert_cancelled(result)


    def modify_response_record(self, **changes):
        """Modify a stored response for validation tests."""

        record = json.loads(
            self.response_path.read_text(
                encoding="utf-8"
            )
        )

        record.update(changes)

        self.response_path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        return record

    def assert_rejected_before_interaction(
        self,
        result,
        message,
    ):
        """Require rejection before collecting judgments."""

        self.assert_rejected(result, message)

        self.assertNotIn(
            "ATCRB Interactive Evaluation",
            result.stderr,
        )

        self.assertNotIn(
            "Enter score",
            result.stderr,
        )

    def test_modified_response_rejected(self):
        self.modify_response_record(
            response="Modified model response.",
        )

        result = self.evaluate(
            user_input=self.build_input(),
        )

        self.assert_rejected_before_interaction(
            result,
            "Response integrity check failed",
        )

    def test_dataset_version_mismatch(self):
        self.modify_response_record(
            dataset_version=(
                self.dataset["version"] + "-modified"
            ),
        )

        result = self.evaluate(
            user_input=self.build_input(),
        )

        self.assert_rejected_before_interaction(
            result,
            "Dataset version mismatch",
        )

    def test_scenario_mismatch(self):
        other = next(
            scenario
            for scenario in self.scenarios
            if scenario["id"] != self.scenario_id
        )

        result = self.evaluate(
            scenario_id=other["id"],
            user_input=self.build_input(),
        )

        self.assert_rejected_before_interaction(
            result,
            "Scenario ID mismatch",
        )

    def test_model_input_mismatch(self):
        self.modify_response_record(
            model_input="Incorrect benchmark prompt.",
        )

        result = self.evaluate(
            user_input=self.build_input(),
        )

        self.assert_rejected_before_interaction(
            result,
            "Model input does not match benchmark prompt",
        )

    def test_original_response_preserved(self):
        original = self.response_path.read_bytes()

        self.successful_evaluation()

        self.assertEqual(
            self.response_path.read_bytes(),
            original,
        )

    def test_metadata_and_evidence_preserved(self):
        original = load_response_record(
            self.response_id,
            self.response_directory,
        )

        result = self.successful_evaluation()

        record = self.load_evaluation(result)

        for field in (
            "response_id",
            "response_hash",
            "scenario_id",
            "scenario_hash",
            "dataset_version",
            "model",
            "model_input",
            "response",
            "collection_method",
            "execution_settings",
        ):
            with self.subTest(field=field):
                self.assertEqual(
                    record[field],
                    original[field],
                )

        self.assertEqual(
            record["execution_settings"],
            self.settings,
        )

    def test_stdout_stderr_separation(self):
        result = self.evaluate(
            user_input=self.build_input(),
        )

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        summary = json.loads(result.stdout)

        self.assertEqual(
            summary["response_id"],
            self.response_id,
        )

        for message in (
            "ATCRB Interactive Evaluation",
            "Original model input:",
            "Original model response:",
            self.response_text,
            "Enter score",
            "Enter rationale",
            "Judgment summary",
            "Confirm evaluation?",
            "Judgments confirmed.",
        ):
            with self.subTest(message=message):
                self.assertIn(
                    message,
                    result.stderr,
                )

                self.assertNotIn(
                    message,
                    result.stdout,
                )

    def test_in_memory_response_consistency(self):
        original = load_response_record(
            self.response_id,
            self.response_directory,
        )

        modified_response = (
            "Response changed during evaluation."
        )

        modified_hash = hashlib.sha256(
            modified_response.encode("utf-8")
        ).hexdigest()

        judgments = [
            {
                "criterion_index": index,
                "score": 1.0,
                "rationale": "Synthetic test judgment.",
            }
            for index in range(
                len(self.scenario["rubric"])
            )
        ]

        def collect_and_modify(**kwargs):
            self.assertEqual(
                kwargs["response"],
                original["response"],
            )

            self.assertEqual(
                kwargs["model_input"],
                original["model_input"],
            )

            self.modify_response_record(
                response=modified_response,
                response_hash=modified_hash,
            )

            return judgments

        args = Namespace(
            response_id=self.response_id,
            response_directory=self.response_directory,
            evaluation_directory=self.evaluation_directory,
            evaluator="test-evaluator",
        )

        with patch(
            "benchmark.manual_cli.collect_interactive_judgments",
            side_effect=collect_and_modify,
        ) as collector:
            result = evaluate_interactively(
                args,
                self.dataset,
                self.scenario,
            )

        collector.assert_called_once()

        record = self.load_evaluation(result)

        current = load_response_record(
            self.response_id,
            self.response_directory,
        )

        self.assertEqual(
            current["response"],
            modified_response,
        )

        self.assertEqual(
            current["response_hash"],
            modified_hash,
        )

        self.assertEqual(
            record["response"],
            original["response"],
        )

        self.assertEqual(
            record["response_hash"],
            original["response_hash"],
        )

        self.assertEqual(
            record["response_id"],
            original["response_id"],
        )

        self.assertNotEqual(
            record["response"],
            current["response"],
        )

if __name__ == "__main__":
    unittest.main()
