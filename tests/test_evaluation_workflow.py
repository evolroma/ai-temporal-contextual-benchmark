
"""Integration tests for collected response evaluation."""

import copy
import json
import tempfile
import unittest

from pathlib import Path
from uuid import uuid4

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.response_collector import (
    build_response_record,
)

from benchmark.response_storage import (
    save_response_record,
)

from benchmark.evaluation_workflow import (
    evaluate_response_record,
    evaluate_stored_response,
)


class TestEvaluationWorkflow(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = copy.deepcopy(
            dataset["scenarios"][0]
        )

        self.dataset_version = dataset["version"]

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.directory = (
            Path(self.temp.name) / "responses"
        )

        self.response_record = build_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            model="test-model",
            model_input=build_model_input(
                self.scenario
            ),
            response=" Synthetic test response.\n",
            collection_method="test_fixture",
            execution_settings={
                "temperature": 0.2,
                "max_tokens": 500,
            },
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

        self.arguments = {
            "scenario": self.scenario,
            "dataset_version": self.dataset_version,
            "response_record": self.response_record,
            "evaluator": "test-evaluator",
            "judgments": self.judgments,
        }

    def evaluate(self, **overrides):
        arguments = dict(self.arguments)
        arguments.update(overrides)

        return evaluate_response_record(
            **arguments
        )

    def evaluate_from_disk(self, response_id=None):
        if response_id is None:
            response_id = self.response_record[
                "response_id"
            ]

        return evaluate_stored_response(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            response_id=response_id,
            evaluator="test-evaluator",
            judgments=self.judgments,
            directory=self.directory,
        )

    def test_successful_response_evaluation(self):
        evaluation = self.evaluate()

        self.assertEqual(
            evaluation["benchmark"], "ATCRB"
        )

        self.assertEqual(
            evaluation["mode"], "manual"
        )

        self.assertEqual(
            evaluation["evaluation"]["percentage"],
            100.0,
        )

        self.assertEqual(
            evaluation["response"],
            self.response_record["response"],
        )

    def test_successful_stored_evaluation(self):
        save_response_record(
            self.response_record,
            self.directory,
        )

        evaluation = self.evaluate_from_disk()

        self.assertEqual(
            evaluation["response_id"],
            self.response_record["response_id"],
        )

        self.assertEqual(
            evaluation["evaluation"]["percentage"],
            100.0,
        )

    def test_dataset_version_mismatch(self):
        with self.assertRaisesRegex(
            ValueError,
            "Dataset version mismatch",
        ):
            self.evaluate(
                dataset_version="incorrect-version"
            )

    def test_scenario_id_mismatch(self):
        altered = copy.deepcopy(
            self.response_record
        )

        altered["scenario_id"] = "incorrect-id"

        with self.assertRaisesRegex(
            ValueError,
            "Scenario ID mismatch",
        ):
            self.evaluate(
                response_record=altered
            )

    def test_scenario_hash_mismatch(self):
        altered = copy.deepcopy(
            self.response_record
        )

        altered["scenario_hash"] = "0" * 64

        with self.assertRaisesRegex(
            ValueError,
            "Scenario integrity check failed",
        ):
            self.evaluate(
                response_record=altered
            )

    def test_modified_response_rejected(self):
        path = save_response_record(
            self.response_record,
            self.directory,
        )

        altered = copy.deepcopy(
            self.response_record
        )

        altered["response"] = "Modified response."

        path.write_text(
            json.dumps(altered),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            self.evaluate_from_disk()

    def test_missing_collection_method(self):
        altered = copy.deepcopy(
            self.response_record
        )

        del altered["collection_method"]

        with self.assertRaises(ValueError):
            self.evaluate(
                response_record=altered
            )

    def test_missing_stored_response(self):
        with self.assertRaises(FileNotFoundError):
            self.evaluate_from_disk(
                response_id=str(uuid4())
            )

    def test_response_provenance_preserved(self):
        evaluation = self.evaluate()

        for field in (
            "response_id",
            "response_hash",
            "scenario_hash",
            "scenario_id",
            "dataset_version",
            "collection_method",
            "execution_settings",
            "model",
            "model_input",
            "response",
        ):
            with self.subTest(field=field):
                self.assertEqual(
                    evaluation[field],
                    self.response_record[field],
                )

    def test_scoring_accuracy(self):
        judgments = copy.deepcopy(
            self.judgments
        )

        judgments[0]["score"] = 0.5

        evaluation = self.evaluate(
            judgments=judgments
        )

        expected = round(
            (len(judgments) - 0.5)
            / len(judgments) * 100,
            2,
        )

        self.assertEqual(
            evaluation["evaluation"]["percentage"],
            expected,
        )

    def test_stored_response_remains_unchanged(self):
        path = save_response_record(
            self.response_record,
            self.directory,
        )

        original = path.read_bytes()

        self.evaluate_from_disk()

        self.assertEqual(
            path.read_bytes(),
            original,
        )

    def test_modified_prompt_rejected(self):
        altered = copy.deepcopy(
            self.response_record
        )

        altered["model_input"] = "Modified prompt"

        with self.assertRaisesRegex(
            ValueError,
            "Model input does not match benchmark prompt",
        ):
            self.evaluate(
                response_record=altered
            )

    def test_unknown_execution_settings_preserved(self):
        altered = copy.deepcopy(
            self.response_record
        )

        altered["execution_settings"] = None

        evaluation = self.evaluate(
            response_record=altered
        )

        self.assertIsNone(
            evaluation["execution_settings"]
        )

    def test_invalid_judgments_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate(judgments=[])


if __name__ == "__main__":
    unittest.main()

