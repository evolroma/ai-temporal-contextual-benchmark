import copy
import json
import unittest

from datetime import datetime, timedelta
from uuid import UUID

from benchmark.evaluator import (
    build_model_input,
    load_dataset_with_metadata,
)

from benchmark.manual_evaluator import (
    build_evaluation_record,
)


class TestEvaluationRecord(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = copy.deepcopy(
            dataset["scenarios"][0]
        )

        self.arguments = {
            "scenario": self.scenario,
            "dataset_version": dataset["version"],
            "model": "test-model",
            "evaluator": "test-evaluator",
            "model_input": build_model_input(
                self.scenario
            ),
            "response": " Synthetic test response. ",
            "judgments": [
                {
                    "criterion_index": index,
                    "score": 1.0,
                    "rationale": "Synthetic test judgment.",
                }
                for index in range(
                    len(self.scenario["rubric"])
                )
            ],
        }

    def build_record(self, **overrides):
        arguments = dict(self.arguments)
        arguments.update(overrides)
        return build_evaluation_record(**arguments)

    def test_record_metadata(self):
        record = self.build_record()

        self.assertEqual(record["benchmark"], "ATCRB")
        self.assertEqual(record["mode"], "manual")
        self.assertEqual(record["model"], "test-model")
        self.assertEqual(
            record["evaluator"], "test-evaluator"
        )
        self.assertEqual(
            record["scenario_id"], self.scenario["id"]
        )
        self.assertEqual(
            record["dataset_version"],
            self.arguments["dataset_version"],
        )
        self.assertEqual(
            record["category"], self.scenario["category"]
        )
        self.assertEqual(
            record["difficulty"],
            self.scenario["difficulty"],
        )

    def test_response_preservation(self):
        record = self.build_record()

        self.assertEqual(
            record["response"],
            self.arguments["response"],
        )
        self.assertEqual(
            record["model_input"],
            self.arguments["model_input"],
        )

    def test_evaluation_accuracy(self):
        judgments = copy.deepcopy(
            self.arguments["judgments"]
        )
        judgments[0]["score"] = 0.5

        record = self.build_record(
            judgments=judgments
        )

        expected = round(
            (len(judgments) - 0.5)
            / len(judgments) * 100,
            2,
        )

        self.assertEqual(
            record["evaluation"]["percentage"],
            expected,
        )

    def test_unique_identifiers(self):
        first = self.build_record()
        second = self.build_record()

        self.assertNotEqual(
            first["evaluation_id"],
            second["evaluation_id"],
        )

        self.assertEqual(
            UUID(first["evaluation_id"]).version, 4
        )

    def test_stable_fingerprint(self):
        first = self.build_record()

        reordered = dict(
            reversed(list(self.scenario.items()))
        )

        second = self.build_record(
            scenario=reordered
        )

        self.assertRegex(
            first["scenario_hash"],
            r"^[0-9a-f]{64}$",
        )

        self.assertEqual(
            first["scenario_hash"],
            second["scenario_hash"],
        )

    def test_modified_scenario_fingerprint(self):
        first = self.build_record()

        modified = copy.deepcopy(self.scenario)
        modified["expected_reasoning"] += " Revised."

        second = self.build_record(
            scenario=modified
        )

        self.assertNotEqual(
            first["scenario_hash"],
            second["scenario_hash"],
        )

    def test_utc_timestamp(self):
        record = self.build_record()

        timestamp = datetime.fromisoformat(
            record["timestamp"]
        )

        self.assertEqual(
            timestamp.utcoffset(),
            timedelta(0),
        )

    def test_prompt_mismatch(self):
        with self.assertRaisesRegex(
            ValueError,
            "Model input does not match benchmark prompt",
        ):
            self.build_record(
                model_input="Modified prompt"
            )

    def test_missing_metadata(self):
        for field in (
            "dataset_version",
            "model",
            "evaluator",
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    self.build_record(**{field: ""})

    def test_empty_response(self):
        with self.assertRaises(ValueError):
            self.build_record(response="   ")

    def test_invalid_judgments(self):
        with self.assertRaises(ValueError):
            self.build_record(judgments=[])

    def test_json_serialization(self):
        record = self.build_record()

        restored = json.loads(
            json.dumps(record)
        )

        self.assertEqual(record, restored)


if __name__ == "__main__":
    unittest.main()
