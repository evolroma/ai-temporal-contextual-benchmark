"""End-to-end tests for the manual evaluation CLI."""

import json
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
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


class TestEvaluationCLI(unittest.TestCase):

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

        self.judgments_file = (
            self.root / "judgments.json"
        )

        self.settings_file = (
            self.root / "settings.json"
        )

        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenarios = dataset["scenarios"]
        self.scenario = self.scenarios[0]
        self.scenario_id = self.scenario["id"]

        self.response_file.write_text(
            "Synthetic model response.",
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

        self.judgments = [
            {
                "criterion_index": index,
                "score": 1.0,
                "rationale": "Synthetic test judgment.",
            }
            for index in range(
                len(self.scenario["rubric"])
            )
        ]

        self.write_judgments(self.judgments)

        collected = self.run_cli(
            "collect",
            self.scenario_id,
            "--model", "test-model",
            "--response-file", str(self.response_file),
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

    def run_cli(self, *args):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmark.manual_cli",
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )

    def write_judgments(self, judgments):
        self.judgments_file.write_text(
            json.dumps(judgments),
            encoding="utf-8",
        )

    def evaluate(
        self,
        scenario_id=None,
        response_id=None,
        judgments_file=None,
    ):
        return self.run_cli(
            "evaluate",
            scenario_id or self.scenario_id,
            "--response-id",
            response_id or self.response_id,
            "--evaluator", "test-evaluator",
            "--judgments-file",
            str(judgments_file or self.judgments_file),
            "--response-directory",
            str(self.response_directory),
            "--evaluation-directory",
            str(self.evaluation_directory),
        )

    def successful_evaluation(self):
        result = self.evaluate()

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        return json.loads(result.stdout)

    def assert_rejected(self, result, message=None):
        self.assertEqual(result.returncode, 1)

        self.assertIn("Error:", result.stderr)

        if message is not None:
            self.assertIn(message, result.stderr)

        self.assertEqual(result.stdout.strip(), "")

        self.assertFalse(
            self.evaluation_directory.exists()
        )

    def load_evaluation(self, result):
        return load_evaluation_record(
            result["evaluation_id"],
            self.evaluation_directory,
        )

    def test_successful_evaluation(self):
        result = self.successful_evaluation()

        self.assertTrue(
            Path(result["path"]).is_file()
        )

        record = self.load_evaluation(result)

        self.assertEqual(
            record["evaluation_id"],
            result["evaluation_id"],
        )

        self.assertEqual(record["mode"], "manual")

        self.assertEqual(
            record["evaluator"],
            "test-evaluator",
        )

    def test_response_attribution(self):
        result = self.successful_evaluation()

        record = self.load_evaluation(result)

        original = load_response_record(
            self.response_id,
            self.response_directory,
        )

        self.assertEqual(
            result["response_id"],
            self.response_id,
        )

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
        ):
            with self.subTest(field=field):
                self.assertEqual(
                    record[field],
                    original[field],
                )

    def test_score_accuracy(self):
        for judgment in self.judgments:
            judgment["score"] = 0.5

        self.write_judgments(self.judgments)

        result = self.successful_evaluation()

        self.assertEqual(
            result["percentage"],
            50.0,
        )

        record = self.load_evaluation(result)

        self.assertEqual(
            record["evaluation"]["percentage"],
            50.0,
        )

    def test_original_response_preserved(self):
        original = self.response_path.read_bytes()

        self.successful_evaluation()

        self.assertEqual(
            self.response_path.read_bytes(),
            original,
        )

    def test_missing_response_rejected(self):
        result = self.evaluate(
            response_id=str(uuid4())
        )

        self.assert_rejected(result)

    def test_invalid_response_uuid_rejected(self):
        result = self.evaluate(
            response_id="invalid-uuid"
        )

        self.assert_rejected(result)

    def test_modified_response_rejected(self):
        record = json.loads(
            self.response_path.read_text(
                encoding="utf-8"
            )
        )

        record["response"] = "Modified response."

        self.response_path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        result = self.evaluate()

        self.assert_rejected(
            result,
            "Response integrity check failed",
        )

    def test_unknown_scenario_rejected(self):
        result = self.evaluate(
            scenario_id="unknown-scenario"
        )

        self.assert_rejected(
            result,
            "Unknown scenario ID",
        )

    def test_scenario_mismatch_rejected(self):
        other = next(
            scenario
            for scenario in self.scenarios
            if scenario["id"] != self.scenario_id
        )

        result = self.evaluate(
            scenario_id=other["id"]
        )

        self.assert_rejected(
            result,
            "Scenario ID mismatch",
        )

    def test_missing_judgments_file(self):
        result = self.evaluate(
            judgments_file=self.root / "missing.json"
        )

        self.assert_rejected(result)

    def test_malformed_judgments_json(self):
        self.judgments_file.write_text(
            "{invalid json",
            encoding="utf-8",
        )

        result = self.evaluate()

        self.assert_rejected(result)

    def test_invalid_criterion_judgments(self):
        self.write_judgments([])

        result = self.evaluate()

        self.assert_rejected(
            result,
            "Each criterion requires one judgment",
        )

    def test_repeated_evaluation(self):
        first = self.successful_evaluation()

        first_path = Path(first["path"])
        original = first_path.read_bytes()

        second = self.successful_evaluation()

        self.assertNotEqual(
            first["evaluation_id"],
            second["evaluation_id"],
        )

        self.assertEqual(
            first["response_id"],
            second["response_id"],
        )

        self.assertEqual(
            first_path.read_bytes(),
            original,
        )

        self.assertEqual(
            len(list(
                self.evaluation_directory.glob("*.json")
            )),
            2,
        )

    def test_execution_settings_preserved(self):
        result = self.successful_evaluation()

        record = self.load_evaluation(result)

        self.assertEqual(
            record["execution_settings"],
            self.settings,
        )

    def report(self, *args, model="test-model"):
        return self.run_cli(
            "report",
            "--model", model,
            "--evaluation-directory",
            str(self.evaluation_directory),
            *args,
        )

    def successful_report(self, *args):
        result = self.report(*args)

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        self.assertEqual(result.stderr.strip(), "")

        return json.loads(result.stdout)

    def assert_report_rejected(self, result, message=None):
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.strip(), "")
        self.assertIn("Error:", result.stderr)

        if message is not None:
            self.assertIn(message, result.stderr)

    def collect_and_evaluate_scenario(
        self,
        scenario,
        score=1.0,
        collection_method="test_fixture",
        settings_file=None,
    ):
        collected = self.run_cli(
            "collect",
            scenario["id"],
            "--model", "test-model",
            "--response-file", str(self.response_file),
            "--collection-method", collection_method,
            "--response-directory",
            str(self.response_directory),
            "--execution-settings-file",
            str(settings_file or self.settings_file),
        )

        self.assertEqual(
            collected.returncode,
            0,
            collected.stderr,
        )

        response_id = json.loads(
            collected.stdout
        )["response_id"]

        judgments = [
            {
                "criterion_index": index,
                "score": score,
                "rationale": "Synthetic test judgment.",
            }
            for index in range(len(scenario["rubric"]))
        ]

        self.write_judgments(judgments)

        evaluated = self.evaluate(
            scenario_id=scenario["id"],
            response_id=response_id,
        )

        self.assertEqual(
            evaluated.returncode,
            0,
            evaluated.stderr,
        )

        return json.loads(evaluated.stdout)

    def test_report_successful(self):
        evaluation = self.successful_evaluation()
        report = self.successful_report()

        self.assertEqual(report["benchmark"], "ATCRB")
        self.assertEqual(report["mode"], "manual")
        self.assertEqual(report["aggregation_level"], "model")
        self.assertEqual(report["model"], "test-model")
        self.assertEqual(report["evaluation_count"], 1)
        self.assertEqual(report["response_count"], 1)

        self.assertIn(
            evaluation["evaluation_id"],
            report["evaluation_ids"],
        )

    def test_report_partial_coverage(self):
        self.successful_evaluation()

        report = self.successful_report()

        self.assertFalse(report["coverage_complete"])
        self.assertIsNone(report["weighted_score"])

        self.assertEqual(
            report["score_status"],
            "incomplete_coverage",
        )

        self.assertEqual(
            report["evaluated_scenario_count"],
            1,
        )

        self.assertEqual(
            report["missing_scenario_count"],
            len(self.scenarios) - 1,
        )

    def test_report_complete_coverage(self):
        category_scores = {
            "temporal_reasoning": 100.0,
            "contextual_accuracy": 50.0,
            "state_change_recognition": 100.0,
            "epistemic_calibration": 0.0,
            "independent_reasoning": 50.0,
        }

        for scenario in self.scenarios:
            self.collect_and_evaluate_scenario(
                scenario=scenario,
                score=category_scores[
                    scenario["category"]
                ] / 100,
            )

        report = self.successful_report()

        self.assertTrue(report["coverage_complete"])
        self.assertEqual(report["score_status"], "complete")
        self.assertEqual(report["coverage_percentage"], 100.0)
        self.assertEqual(report["weighted_score"], 65.0)
        self.assertEqual(report["category_scores"], category_scores)
        self.assertEqual(report["complete_category_count"], 5)
        self.assertEqual(report["missing_scenario_count"], 0)

        self.assertEqual(
            report["evaluation_count"],
            len(self.scenarios),
        )

    def test_report_unknown_model(self):
        self.successful_evaluation()

        result = self.report(model="unknown-model")

        self.assert_report_rejected(
            result,
            "No evaluations match",
        )

    def test_report_without_evaluations(self):
        result = self.report()

        self.assert_report_rejected(
            result,
            "No evaluations match",
        )

    def test_report_collection_method_filter(self):
        original = self.successful_evaluation()

        self.collect_and_evaluate_scenario(
            scenario=self.scenario,
            collection_method="alternate_fixture",
        )

        report = self.successful_report(
            "--collection-method", "test_fixture",
        )

        self.assertEqual(report["evaluation_count"], 1)

        self.assertEqual(
            report["evaluation_ids"],
            [original["evaluation_id"]],
        )

        self.assertEqual(
            report["collection_method"],
            "test_fixture",
        )

    def test_report_execution_settings_filter(self):
        original = self.successful_evaluation()

        alternate_file = self.root / "alternate_settings.json"

        alternate_file.write_text(
            json.dumps({
                "temperature": 0.8,
                "tools_enabled": False,
            }),
            encoding="utf-8",
        )

        self.collect_and_evaluate_scenario(
            scenario=self.scenario,
            settings_file=alternate_file,
        )

        report = self.successful_report(
            "--execution-settings-file",
            str(self.settings_file),
        )

        self.assertEqual(report["evaluation_count"], 1)

        self.assertEqual(
            report["evaluation_ids"],
            [original["evaluation_id"]],
        )

        self.assertEqual(
            report["execution_settings"],
            self.settings,
        )

    def test_report_ambiguous_collection_method(self):
        self.successful_evaluation()

        self.collect_and_evaluate_scenario(
            scenario=self.scenario,
            collection_method="alternate_fixture",
        )

        self.assert_report_rejected(
            self.report(),
            "Multiple experimental configurations",
        )

    def test_report_ambiguous_execution_settings(self):
        self.successful_evaluation()

        alternate_file = self.root / "alternate_settings.json"

        alternate_file.write_text(
            json.dumps({"temperature": 0.8}),
            encoding="utf-8",
        )

        self.collect_and_evaluate_scenario(
            scenario=self.scenario,
            settings_file=alternate_file,
        )

        self.assert_report_rejected(
            self.report(),
            "Multiple experimental configurations",
        )

    def test_report_malformed_settings_json(self):
        self.settings_file.write_text(
            "{invalid json",
            encoding="utf-8",
        )

        result = self.report(
            "--execution-settings-file",
            str(self.settings_file),
        )

        self.assert_report_rejected(result)

    def test_report_invalid_settings_object(self):
        self.settings_file.write_text(
            json.dumps([]),
            encoding="utf-8",
        )

        result = self.report(
            "--execution-settings-file",
            str(self.settings_file),
        )

        self.assert_report_rejected(
            result,
            "Execution settings must be an object",
        )

    def test_report_missing_settings_file(self):
        result = self.report(
            "--execution-settings-file",
            str(self.root / "missing.json"),
        )

        self.assert_report_rejected(result)

    def test_report_corrupted_evaluation(self):
        evaluation = self.successful_evaluation()
        path = Path(evaluation["path"])

        record = json.loads(
            path.read_text(encoding="utf-8")
        )

        record["evaluator"] = "modified-evaluator"

        path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        self.assert_report_rejected(
            self.report(),
            "Evaluation integrity check failed",
        )

    def test_report_original_records_preserved(self):
        evaluation = self.successful_evaluation()
        evaluation_path = Path(evaluation["path"])

        original_response = self.response_path.read_bytes()
        original_evaluation = evaluation_path.read_bytes()

        original_files = sorted(
            self.evaluation_directory.iterdir()
        )

        self.successful_report()

        self.assertEqual(
            self.response_path.read_bytes(),
            original_response,
        )

        self.assertEqual(
            evaluation_path.read_bytes(),
            original_evaluation,
        )

        self.assertEqual(
            sorted(self.evaluation_directory.iterdir()),
            original_files,
        )

    def test_report_deterministic_output(self):
        self.successful_evaluation()

        first = self.successful_report()
        second = self.successful_report()

        self.assertEqual(first, second)

if __name__ == "__main__":
    unittest.main()
