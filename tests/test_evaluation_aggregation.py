
"""Tests for response-level evaluation aggregation."""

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
)

from benchmark.evaluation_aggregation import (
    aggregate_response_evaluations,
    aggregate_scenario_evaluations,
)


class TestEvaluationAggregation(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = dataset["scenarios"][0]
        self.dataset_version = dataset["version"]

        self.response_record = build_response_record(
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

    def build_record(
        self,
        evaluator="evaluator-a",
        score=1.0,
        scores=None,
        response_record=None,
    ):
        if response_record is None:
            response_record = self.response_record

        if scores is None:
            scores = [
                score
            ] * len(self.scenario["rubric"])

        judgments = [
            {
                "criterion_index": index,
                "score": value,
                "rationale": (
                    f"Judgment from {evaluator}."
                ),
            }
            for index, value in enumerate(scores)
        ]

        record = evaluate_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            response_record=response_record,
            evaluator=evaluator,
            judgments=judgments,
        )

        self.refresh_hash(record)

        return record

    def refresh_hash(self, record):
        record["evaluation_hash"] = (
            calculate_evaluation_hash(record)
        )

    def aggregate(self, records):
        return aggregate_response_evaluations(
            records=records,
            scenario=self.scenario,
            dataset_version=self.dataset_version,
        )

    def test_single_evaluation(self):
        record = self.build_record()

        result = self.aggregate([record])

        self.assertEqual(
            result["evaluation_count"], 1
        )

        self.assertEqual(
            result["evaluator_count"], 1
        )

        self.assertEqual(
            result["mean_percentage"], 100.0
        )

        self.assertEqual(
            result["response_id"],
            record["response_id"],
        )

    def test_multiple_evaluations(self):
        records = [
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.5),
            self.build_record("evaluator-c", 0.0),
        ]

        result = self.aggregate(records)

        self.assertEqual(
            result["evaluation_count"], 3
        )

        self.assertEqual(
            result["evaluator_count"], 3
        )

        self.assertEqual(
            result["mean_percentage"], 50.0
        )

    def test_score_boundaries(self):
        result = self.aggregate([
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.5),
        ])

        self.assertEqual(
            result["minimum_percentage"], 50.0
        )

        self.assertEqual(
            result["maximum_percentage"], 100.0
        )

        self.assertEqual(
            result["percentage_range"], 50.0
        )

    def test_standard_deviation(self):
        result = self.aggregate([
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.5),
        ])

        self.assertEqual(
            result["population_standard_deviation"],
            25.0,
        )

    def test_single_evaluator_agreement(self):
        result = self.aggregate([
            self.build_record()
        ])

        self.assertFalse(
            result["agreement_assessable"]
        )

        self.assertIsNone(
            result["agreement_percentage"]
        )

    def test_unanimous_agreement(self):
        result = self.aggregate([
            self.build_record("evaluator-a", 0.5),
            self.build_record("evaluator-b", 0.5),
        ])

        self.assertTrue(
            result["agreement_assessable"]
        )

        self.assertEqual(
            result["agreement_percentage"], 100.0
        )

        self.assertEqual(
            result["disagreement_count"], 0
        )

    def test_complete_disagreement(self):
        result = self.aggregate([
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.0),
        ])

        self.assertEqual(
            result["agreement_percentage"], 0.0
        )

        self.assertEqual(
            result["disagreement_count"],
            len(self.scenario["rubric"]),
        )

    def test_partial_disagreement(self):
        count = len(self.scenario["rubric"])

        first = [1.0] * count
        second = [1.0] * count

        second[0] = 0.0

        result = self.aggregate([
            self.build_record(
                "evaluator-a", scores=first
            ),
            self.build_record(
                "evaluator-b", scores=second
            ),
        ])

        self.assertEqual(
            result["disagreement_count"], 1
        )

        self.assertEqual(
            result["agreement_percentage"],
            round((count - 1) / count * 100, 2),
        )

    def test_criterion_distribution(self):
        result = self.aggregate([
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.5),
            self.build_record("evaluator-c", 0.0),
        ])

        for criterion in result["criteria"]:
            self.assertEqual(
                criterion["score_distribution"],
                {
                    "0.0": 1,
                    "0.5": 1,
                    "1.0": 1,
                },
            )

            self.assertEqual(
                criterion["mean_score"], 0.5
            )

            self.assertFalse(
                criterion["unanimous"]
            )

    def test_judgment_attribution(self):
        records = [
            self.build_record("evaluator-a"),
            self.build_record("evaluator-b"),
        ]

        result = self.aggregate(records)

        originals = {
            record["evaluation_id"]: record
            for record in records
        }

        for criterion in result["criteria"]:
            index = criterion["criterion_index"]

            for judgment in criterion["judgments"]:
                original = originals[
                    judgment["evaluation_id"]
                ]

                expected = original[
                    "evaluation"
                ]["criteria"][index]

                self.assertEqual(
                    judgment["evaluator"],
                    original["evaluator"],
                )

                self.assertEqual(
                    judgment["rationale"],
                    expected["rationale"],
                )

                self.assertEqual(
                    judgment["score"],
                    expected["score"],
                )

    def test_duplicate_evaluation_rejected(self):
        record = self.build_record()

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate evaluation ID",
        ):
            self.aggregate([record, record])

    def test_duplicate_evaluator_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Duplicate evaluator",
        ):
            self.aggregate([
                self.build_record("evaluator-a"),
                self.build_record("evaluator-a"),
            ])

    def test_evaluator_whitespace_duplicate(self):
        with self.assertRaisesRegex(
            ValueError,
            "Duplicate evaluator",
        ):
            self.aggregate([
                self.build_record("evaluator-a"),
                self.build_record(" evaluator-a "),
            ])

    def test_different_response_rejected(self):
        other_response = build_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            model="test-model",
            model_input=build_model_input(
                self.scenario
            ),
            response="Different model response.",
            collection_method="test_fixture",
            execution_settings=None,
        )

        records = [
            self.build_record("evaluator-a"),
            self.build_record(
                "evaluator-b",
                response_record=other_response,
            ),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Response context mismatch: response_id",
        ):
            self.aggregate(records)

    def test_execution_settings_mismatch(self):
        first = self.build_record("evaluator-a")
        second = self.build_record("evaluator-b")

        second["execution_settings"] = {
            "temperature": 0.9
        }

        self.refresh_hash(second)

        with self.assertRaisesRegex(
            ValueError,
            "Response context mismatch: execution_settings",
        ):
            self.aggregate([first, second])

    def test_semantically_invalid_record(self):
        record = self.build_record(score=0.5)

        record["evaluation"]["percentage"] = 100.0

        self.refresh_hash(record)

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation percentage mismatch",
        ):
            self.aggregate([record])

    def test_invalid_integrity_hash(self):
        record = self.build_record()

        record["evaluation_hash"] = "0" * 64

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            self.aggregate([record])

    def test_empty_records_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Evaluations must be a nonempty list",
        ):
            self.aggregate([])

    def test_invalid_collection_rejected(self):
        for records in (None, {}, "invalid"):
            with self.subTest(records=records):
                with self.assertRaisesRegex(
                    ValueError,
                    "Evaluations must be a nonempty list",
                ):
                    self.aggregate(records)

    def test_deterministic_ordering(self):
        records = [
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.5),
            self.build_record("evaluator-c", 0.0),
        ]

        self.assertEqual(
            self.aggregate(records),
            self.aggregate(list(reversed(records))),
        )

    def test_original_records_preserved(self):
        records = [
            self.build_record("evaluator-a"),
            self.build_record("evaluator-b"),
        ]

        original = copy.deepcopy(records)

        self.aggregate(records)

        self.assertEqual(records, original)

    def test_equal_totals_different_judgments(self):
        count = len(self.scenario["rubric"])

        self.assertGreaterEqual(count, 2)

        first = [0.5] * count
        second = [0.5] * count

        first[0], first[1] = 1.0, 0.0
        second[0], second[1] = 0.0, 1.0

        result = self.aggregate([
            self.build_record(
                "evaluator-a", scores=first
            ),
            self.build_record(
                "evaluator-b", scores=second
            ),
        ])

        self.assertEqual(
            result["mean_percentage"], 50.0
        )

        self.assertEqual(
            result["percentage_range"], 0.0
        )

        self.assertEqual(
            result["disagreement_count"], 2
        )


    def build_alternative_response(
        self,
        response="Alternative synthetic response.",
        model="test-model",
        collection_method="test_fixture",
        execution_settings=None,
    ):
        return build_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            model=model,
            model_input=build_model_input(
                self.scenario
            ),
            response=response,
            collection_method=collection_method,
            execution_settings=execution_settings,
        )

    def aggregate_scenario(self, records):
        return aggregate_scenario_evaluations(
            records=records,
            scenario=self.scenario,
            dataset_version=self.dataset_version,
        )

    def test_scenario_single_response(self):
        result = self.aggregate_scenario([
            self.build_record(score=0.5)
        ])

        self.assertEqual(
            result["response_count"], 1
        )

        self.assertEqual(
            result["mean_percentage"], 50.0
        )

    def test_scenario_multiple_responses(self):
        other = self.build_alternative_response()

        result = self.aggregate_scenario([
            self.build_record(score=1.0),
            self.build_record(
                score=0.5,
                response_record=other,
            ),
        ])

        self.assertEqual(
            result["response_count"], 2
        )

        self.assertEqual(
            result["mean_percentage"], 75.0
        )

    def test_scenario_equal_response_weighting(self):
        other = self.build_alternative_response()

        records = [
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 1.0),
        ]

        for index in range(8):
            records.append(
                self.build_record(
                    evaluator=f"evaluator-{index}",
                    score=0.5,
                    response_record=other,
                )
            )

        result = self.aggregate_scenario(records)

        self.assertEqual(
            result["response_count"], 2
        )

        self.assertEqual(
            result["evaluation_count"], 10
        )

        self.assertEqual(
            result["mean_percentage"], 75.0
        )

    def test_scenario_evaluator_count_invariance(self):
        other = self.build_alternative_response()

        records = [
            self.build_record(score=1.0),
            self.build_record(
                score=0.5,
                response_record=other,
            ),
        ]

        original = self.aggregate_scenario(records)

        records.append(
            self.build_record(
                evaluator="evaluator-b",
                score=0.5,
                response_record=other,
            )
        )

        expanded = self.aggregate_scenario(records)

        self.assertEqual(
            original["mean_percentage"],
            expanded["mean_percentage"],
        )

    def test_scenario_duplicate_evaluation(self):
        record = self.build_record()

        with self.assertRaises(ValueError):
            self.aggregate_scenario([
                record, record
            ])

    def test_scenario_duplicate_id_across_responses(self):
        other = self.build_alternative_response()

        first = self.build_record()

        second = self.build_record(
            response_record=other
        )

        second["evaluation_id"] = (
            first["evaluation_id"]
        )

        self.refresh_hash(second)

        with self.assertRaises(ValueError):
            self.aggregate_scenario([
                first, second
            ])

    def test_scenario_different_models(self):
        other = self.build_alternative_response(
            model="different-model"
        )

        with self.assertRaises(ValueError):
            self.aggregate_scenario([
                self.build_record(),
                self.build_record(
                    response_record=other
                ),
            ])

    def test_scenario_different_scenario_ids(self):
        record = self.build_record()

        record["scenario_id"] = "invalid-scenario"

        self.refresh_hash(record)

        with self.assertRaises(ValueError):
            self.aggregate_scenario([record])

    def test_scenario_different_dataset_versions(self):
        record = self.build_record()

        record["dataset_version"] = (
            "different-version"
        )

        self.refresh_hash(record)

        with self.assertRaises(ValueError):
            self.aggregate_scenario([record])

    def test_scenario_execution_settings_mismatch(self):
        other = self.build_alternative_response(
            execution_settings={
                "temperature": 0.9
            }
        )

        with self.assertRaises(ValueError):
            self.aggregate_scenario([
                self.build_record(),
                self.build_record(
                    response_record=other
                ),
            ])

    def test_scenario_collection_method_mismatch(self):
        other = self.build_alternative_response(
            collection_method="alternative_fixture"
        )

        with self.assertRaises(ValueError):
            self.aggregate_scenario([
                self.build_record(),
                self.build_record(
                    response_record=other
                ),
            ])

    def test_scenario_invalid_integrity_hash(self):
        record = self.build_record()

        record["evaluation_hash"] = "0" * 64

        with self.assertRaises(ValueError):
            self.aggregate_scenario([record])

    def test_scenario_semantically_invalid_record(self):
        record = self.build_record(score=0.5)

        record["evaluation"]["percentage"] = 100.0

        self.refresh_hash(record)

        with self.assertRaises(ValueError):
            self.aggregate_scenario([record])

    def test_scenario_empty_collection(self):
        with self.assertRaises(ValueError):
            self.aggregate_scenario([])

    def test_scenario_invalid_collection(self):
        for records in (None, {}, "invalid"):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    self.aggregate_scenario(records)

    def test_scenario_score_boundaries(self):
        other = self.build_alternative_response()

        result = self.aggregate_scenario([
            self.build_record(score=1.0),
            self.build_record(
                score=0.0,
                response_record=other,
            ),
        ])

        self.assertEqual(
            result["mean_percentage"], 50.0
        )

        self.assertEqual(
            result["minimum_percentage"], 0.0
        )

        self.assertEqual(
            result["maximum_percentage"], 100.0
        )

        self.assertEqual(
            result["percentage_range"], 100.0
        )

    def test_scenario_deterministic_ordering(self):
        other = self.build_alternative_response()

        records = [
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.5),
            self.build_record(
                score=0.0,
                response_record=other,
            ),
        ]

        self.assertEqual(
            self.aggregate_scenario(records),
            self.aggregate_scenario(
                list(reversed(records))
            ),
        )

    def test_scenario_original_records_preserved(self):
        other = self.build_alternative_response()

        records = [
            self.build_record(),
            self.build_record(
                response_record=other
            ),
        ]

        original = copy.deepcopy(records)

        self.aggregate_scenario(records)

        self.assertEqual(records, original)



    def test_scenario_response_variability(self):
        other = self.build_alternative_response()

        result = self.aggregate_scenario([
            self.build_record(score=1.0),
            self.build_record(
                score=0.5,
                response_record=other,
            ),
        ])

        self.assertTrue(
            result["variability_assessable"]
        )

        self.assertEqual(
            result["mean_percentage"], 75.0
        )

        self.assertEqual(
            result["population_standard_deviation"],
            25.0,
        )

    def test_scenario_consistent_responses(self):
        other = self.build_alternative_response()

        result = self.aggregate_scenario([
            self.build_record(score=0.5),
            self.build_record(
                score=0.5,
                response_record=other,
            ),
        ])

        self.assertTrue(
            result["variability_assessable"]
        )

        self.assertEqual(
            result["population_standard_deviation"],
            0.0,
        )

    def test_scenario_single_response_variability(self):
        result = self.aggregate_scenario([
            self.build_record(score=1.0)
        ])

        self.assertFalse(
            result["variability_assessable"]
        )

        self.assertEqual(
            result["population_standard_deviation"],
            0.0,
        )

    def test_scenario_disagreement_preserved(self):
        result = self.aggregate_scenario([
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.0),
        ])

        self.assertEqual(
            result["mean_percentage"], 50.0
        )

        self.assertEqual(
            result["responses_with_disagreement"],
            1,
        )

        self.assertEqual(
            result["mean_agreement_percentage"],
            0.0,
        )

        response = result["responses"][0]

        self.assertEqual(
            response["disagreement_count"],
            len(self.scenario["rubric"]),
        )

        for criterion in response["criteria"]:
            self.assertFalse(
                criterion["unanimous"]
            )

            self.assertEqual(
                len(criterion["judgments"]), 2
            )

            self.assertEqual(
                {
                    judgment["score"]
                    for judgment in criterion["judgments"]
                },
                {0.0, 1.0},
            )

    def test_scenario_agreement_excludes_unassessable(self):
        other = self.build_alternative_response()

        result = self.aggregate_scenario([
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.0),
            self.build_record(
                score=1.0,
                response_record=other,
            ),
        ])

        self.assertEqual(
            result[
                "agreement_assessable_response_count"
            ],
            1,
        )

        self.assertEqual(
            result[
                "agreement_unassessable_response_count"
            ],
            1,
        )

        self.assertEqual(
            result["mean_agreement_percentage"],
            0.0,
        )

    def test_scenario_agreement_unassessable(self):
        other = self.build_alternative_response()

        result = self.aggregate_scenario([
            self.build_record(),
            self.build_record(
                response_record=other
            ),
        ])

        self.assertEqual(
            result[
                "agreement_assessable_response_count"
            ],
            0,
        )

        self.assertEqual(
            result[
                "agreement_unassessable_response_count"
            ],
            2,
        )

        self.assertIsNone(
            result["mean_agreement_percentage"]
        )

    def test_scenario_response_attribution(self):
        other = self.build_alternative_response()

        records = [
            self.build_record("evaluator-a", 1.0),
            self.build_record("evaluator-b", 0.5),
            self.build_record(
                response_record=other
            ),
        ]

        result = self.aggregate_scenario(records)

        self.assertEqual(
            result["response_ids"],
            sorted({
                record["response_id"]
                for record in records
            }),
        )

        self.assertEqual(
            result["evaluation_ids"],
            sorted(
                record["evaluation_id"]
                for record in records
            ),
        )

        for response in result["responses"]:
            expected_ids = sorted(
                record["evaluation_id"]
                for record in records
                if record["response_id"]
                == response["response_id"]
            )

            self.assertEqual(
                response["evaluation_ids"],
                expected_ids,
            )

    def test_scenario_weighting_attribution(self):
        result = self.aggregate_scenario([
            self.build_record()
        ])

        self.assertEqual(
            result["weighting_method"],
            "equal_response",
        )

        self.assertEqual(
            result["aggregation_level"],
            "scenario",
        )

        self.assertEqual(
            result["mode"], "manual"
        )



if __name__ == "__main__":
    unittest.main()
