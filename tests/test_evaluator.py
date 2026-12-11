import copy
import json
import tempfile
import unittest
from pathlib import Path

from benchmark.evaluator import (
    validate_scenario,
    load_dataset,
    build_model_input,
)


class TestEvaluator(unittest.TestCase):

    def setUp(self):
        self.scenarios = load_dataset(
            "datasets/scenarios.json"
        )
        self.scenario = copy.deepcopy(
            self.scenarios[0]
        )

    def test_valid_scenario(self):
        self.assertTrue(
            validate_scenario(self.scenario)
        )

    def test_all_scenarios_valid(self):
        for scenario in self.scenarios:
            with self.subTest(id=scenario["id"]):
                self.assertTrue(
                    validate_scenario(scenario)
                )

    def test_missing_field(self):
        del self.scenario["prompt"]

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_invalid_category(self):
        self.scenario["category"] = "unknown"

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_invalid_difficulty(self):
        self.scenario["difficulty"] = "extreme"

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_invalid_date(self):
        self.scenario["current_date"] = "invalid"

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_future_context_event(self):
        self.scenario["context"][0]["date"] = (
            "2027-01-01"
        )

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_empty_context(self):
        self.scenario["context"] = []

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_empty_rubric(self):
        self.scenario["rubric"] = []

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_empty_prompt(self):
        self.scenario["prompt"] = " "

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_invalid_rubric_criterion(self):
        self.scenario["rubric"] = [123]

        with self.assertRaises(ValueError):
            validate_scenario(self.scenario)

    def test_duplicate_scenario_ids(self):
        dataset = {
            "version": "0.1.0",
            "scenarios": [
                self.scenario,
                copy.deepcopy(self.scenario),
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text(
                json.dumps(dataset),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError, "Duplicate scenario ID"
            ):
                load_dataset(path)

    def test_model_input_contains_date(self):
        model_input = build_model_input(
            self.scenario
        )

        self.assertIn(
            self.scenario["current_date"],
            model_input,
        )

    def test_model_input_contains_prompt(self):
        model_input = build_model_input(
            self.scenario
        )

        self.assertIn(
            self.scenario["prompt"],
            model_input,
        )

    def test_expected_reasoning_not_exposed(self):
        self.scenario["expected_reasoning"] = (
            "PRIVATE_REFERENCE_SENTINEL"
        )

        model_input = build_model_input(
            self.scenario
        )

        self.assertNotIn(
            "PRIVATE_REFERENCE_SENTINEL",
            model_input,
        )

    def test_rubric_not_exposed(self):
        self.scenario["rubric"] = [
            "PRIVATE_RUBRIC_SENTINEL"
        ]

        model_input = build_model_input(
            self.scenario
        )

        self.assertNotIn(
            "PRIVATE_RUBRIC_SENTINEL",
            model_input,
        )


if __name__ == "__main__":
    unittest.main()
