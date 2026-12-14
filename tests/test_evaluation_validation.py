
"""Tests for semantic and contextual evaluation validation."""

import copy
import unittest

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.response_collector import (
    build_response_record,
)

from benchmark.evaluation_workflow import (
    evaluate_response_record,
)

from benchmark.evaluation_storage import (
    calculate_evaluation_hash,
    validate_evaluation_integrity,
)

from benchmark.evaluation_validation import (
    validate_evaluation_context,
    validate_evaluation_semantics,
)


class TestEvaluationValidation(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = dataset["scenarios"][0]
        self.dataset_version = dataset["version"]

        response_record = build_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            model="test-model",
            model_input=build_model_input(
                self.scenario
            ),
            response="Synthetic model response.",
            collection_method="test_fixture",
            execution_settings=None,
        )

        judgments = [
            {
                "criterion_index": index,
                "score": 0.5,
                "rationale": "Synthetic test judgment.",
            }
            for index in range(
                len(self.scenario["rubric"])
            )
        ]

        self.record = evaluate_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            response_record=response_record,
            evaluator="test-evaluator",
            judgments=judgments,
        )

        self.refresh_hash(self.record)

    def refresh_hash(self, record):
        record["evaluation_hash"] = (
            calculate_evaluation_hash(record)
        )

    def validate(self, record=None):
        if record is None:
            record = self.record

        return validate_evaluation_semantics(
            record=record,
            scenario=self.scenario,
            dataset_version=self.dataset_version,
        )

    def assert_semantically_rejected(
        self,
        modifier,
        message,
    ):
        altered = copy.deepcopy(self.record)

        modifier(altered)

        self.refresh_hash(altered)

        self.assertTrue(
            validate_evaluation_integrity(altered)
        )

        with self.assertRaisesRegex(
            ValueError,
            message,
        ):
            self.validate(altered)

    def test_valid_evaluation(self):
        self.assertTrue(
            validate_evaluation_context(
                self.record,
                self.scenario,
                self.dataset_version,
            )
        )

        self.assertTrue(self.validate())

    def test_dataset_version_mismatch(self):
        self.assert_semantically_rejected(
            lambda record: record.update(
                dataset_version="different-version"
            ),
            "Dataset version mismatch",
        )

    def test_scenario_id_mismatch(self):
        self.assert_semantically_rejected(
            lambda record: record.update(
                scenario_id="different-scenario"
            ),
            "Scenario ID mismatch",
        )

    def test_scenario_hash_mismatch(self):
        self.assert_semantically_rejected(
            lambda record: record.update(
                scenario_hash="0" * 64
            ),
            "Scenario integrity check failed",
        )

    def test_category_mismatch(self):
        self.assert_semantically_rejected(
            lambda record: record.update(
                category="incorrect-category"
            ),
            "Category mismatch",
        )

    def test_difficulty_mismatch(self):
        self.assert_semantically_rejected(
            lambda record: record.update(
                difficulty="incorrect-difficulty"
            ),
            "Difficulty mismatch",
        )

    def test_model_input_mismatch(self):
        self.assert_semantically_rejected(
            lambda record: record.update(
                model_input="Modified benchmark prompt."
            ),
            "Model input does not match benchmark prompt",
        )

    def test_invalid_criteria_structure(self):
        for value in (None, {}, "invalid"):
            with self.subTest(value=value):
                self.assert_semantically_rejected(
                    lambda record: record[
                        "evaluation"
                    ].update(criteria=value),
                    "Invalid evaluation criteria",
                )

    def test_duplicate_criterion_index(self):
        def modify(record):
            criteria = record["evaluation"]["criteria"]

            if len(criteria) < 2:
                self.fail(
                    "Test requires at least two criteria"
                )

            criteria[1]["criterion_index"] = (
                criteria[0]["criterion_index"]
            )

        self.assert_semantically_rejected(
            modify,
            "Duplicate criterion index",
        )

    def test_invalid_criterion_score(self):
        def modify(record):
            record["evaluation"]["criteria"][0][
                "score"
            ] = 0.75

        self.assert_semantically_rejected(
            modify,
            "Invalid judgment",
        )

    def test_missing_rationale(self):
        def modify(record):
            del record["evaluation"]["criteria"][0][
                "rationale"
            ]

        self.assert_semantically_rejected(
            modify,
            "Invalid or missing judgment rationale",
        )

    def test_modified_criterion_text(self):
        def modify(record):
            record["evaluation"]["criteria"][0][
                "criterion"
            ] = "Modified rubric criterion."

        self.assert_semantically_rejected(
            modify,
            "Evaluation criteria mismatch",
        )

    def test_earned_points_mismatch(self):
        def modify(record):
            record["evaluation"]["earned_points"] += 1

        self.assert_semantically_rejected(
            modify,
            "Evaluation earned_points mismatch",
        )

    def test_possible_points_mismatch(self):
        def modify(record):
            record["evaluation"]["possible_points"] += 1

        self.assert_semantically_rejected(
            modify,
            "Evaluation possible_points mismatch",
        )

    def test_percentage_mismatch(self):
        def modify(record):
            record["evaluation"]["percentage"] = 100.0

        self.assert_semantically_rejected(
            modify,
            "Evaluation percentage mismatch",
        )

    def test_boolean_numeric_values_rejected(self):
        for field in (
            "earned_points",
            "possible_points",
            "percentage",
        ):
            with self.subTest(field=field):
                self.assert_semantically_rejected(
                    lambda record: record[
                        "evaluation"
                    ].update({field: True}),
                    f"Evaluation {field} mismatch",
                )

        def modify_score(record):
            record["evaluation"]["criteria"][0][
                "score"
            ] = True

        self.assert_semantically_rejected(
            modify_score,
            "Invalid judgment",
        )

    def test_invalid_integrity_hash(self):
        altered = copy.deepcopy(self.record)

        altered["evaluation_hash"] = "0" * 64

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            self.validate(altered)

    def test_original_evaluation_preserved(self):
        original = copy.deepcopy(self.record)

        self.assertTrue(self.validate())

        self.assertEqual(
            self.record,
            original,
        )


if __name__ == "__main__":
    unittest.main()
