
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
    aggregate_category_evaluations,
    aggregate_model_evaluations,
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


class TestCategoryAggregation(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.dataset_version = dataset["version"]
        self.scenarios = dataset["scenarios"]
        self.category = "temporal_reasoning"

        self.category_scenarios = [
            scenario
            for scenario in self.scenarios
            if scenario["category"] == self.category
        ]

        self.assertEqual(
            len(self.category_scenarios), 2
        )

        self.first = self.category_scenarios[0]
        self.second = self.category_scenarios[1]

    def build_response(
        self,
        scenario,
        response="Synthetic category response.",
        model="test-model",
        collection_method="test_fixture",
        execution_settings=None,
    ):
        return build_response_record(
            scenario=scenario,
            dataset_version=self.dataset_version,
            model=model,
            model_input=build_model_input(scenario),
            response=response,
            collection_method=collection_method,
            execution_settings=execution_settings,
        )

    def build_record(
        self,
        scenario,
        score=1.0,
        evaluator="evaluator-a",
        response_record=None,
    ):
        if response_record is None:
            response_record = self.build_response(
                scenario
            )

        judgments = [
            {
                "criterion_index": index,
                "score": score,
                "rationale": (
                    f"Judgment from {evaluator}."
                ),
            }
            for index in range(
                len(scenario["rubric"])
            )
        ]

        record = evaluate_response_record(
            scenario=scenario,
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
        return aggregate_category_evaluations(
            records=records,
            scenarios=self.scenarios,
            dataset_version=self.dataset_version,
            category=self.category,
        )

    def test_category_complete_coverage(self):
        result = self.aggregate([
            self.build_record(self.first),
            self.build_record(self.second),
        ])

        self.assertTrue(result["coverage_complete"])
        self.assertEqual(
            result["coverage_percentage"], 100.0
        )
        self.assertEqual(
            result["expected_scenario_count"], 2
        )
        self.assertEqual(
            result["evaluated_scenario_count"], 2
        )
        self.assertEqual(
            result["missing_scenario_count"], 0
        )
        self.assertEqual(
            result["missing_scenario_ids"], []
        )

    def test_category_partial_coverage(self):
        result = self.aggregate([
            self.build_record(self.first)
        ])

        self.assertFalse(result["coverage_complete"])
        self.assertEqual(
            result["coverage_percentage"], 50.0
        )
        self.assertEqual(
            result["missing_scenario_count"], 1
        )
        self.assertEqual(
            result["missing_scenario_ids"],
            [self.second["id"]],
        )
        self.assertEqual(
            result["mean_percentage"], 100.0
        )

    def test_category_absent_coverage(self):
        result = self.aggregate([])

        self.assertFalse(result["coverage_complete"])
        self.assertEqual(
            result["coverage_percentage"], 0.0
        )
        self.assertEqual(
            result["evaluated_scenario_count"], 0
        )
        self.assertEqual(
            result["missing_scenario_count"], 2
        )
        self.assertEqual(result["response_count"], 0)
        self.assertEqual(result["evaluation_count"], 0)
        self.assertIsNone(result["mean_percentage"])
        self.assertIsNone(result["minimum_percentage"])
        self.assertIsNone(result["maximum_percentage"])
        self.assertIsNone(result["percentage_range"])
        self.assertIsNone(
            result["population_standard_deviation"]
        )
        self.assertIsNone(result["model"])
        self.assertFalse(result["variability_assessable"])

    def test_category_zero_performance(self):
        result = self.aggregate([
            self.build_record(self.first, score=0.0),
            self.build_record(self.second, score=0.0),
        ])

        self.assertTrue(result["coverage_complete"])
        self.assertEqual(
            result["mean_percentage"], 0.0
        )
        self.assertEqual(
            result["coverage_percentage"], 100.0
        )

    def test_category_equal_scenario_weighting(self):
        records = [
            self.build_record(
                self.second, score=0.0
            )
        ]

        for index in range(5):
            response = self.build_response(
                self.first,
                response=f"Synthetic response {index}.",
            )

            records.append(
                self.build_record(
                    self.first,
                    score=1.0,
                    response_record=response,
                )
            )

        result = self.aggregate(records)

        self.assertEqual(result["response_count"], 6)
        self.assertEqual(
            result["evaluated_scenario_count"], 2
        )
        self.assertEqual(
            result["mean_percentage"], 50.0
        )

    def test_category_response_count_invariance(self):
        records = [
            self.build_record(self.first, score=1.0),
            self.build_record(self.second, score=0.5),
        ]

        original = self.aggregate(records)

        response = self.build_response(
            self.first,
            response="Additional synthetic response.",
        )

        records.append(
            self.build_record(
                self.first,
                score=1.0,
                response_record=response,
            )
        )

        expanded = self.aggregate(records)

        self.assertEqual(
            original["mean_percentage"],
            expanded["mean_percentage"],
        )
        self.assertEqual(
            expanded["mean_percentage"], 75.0
        )

    def test_category_evaluator_count_invariance(self):
        response = self.build_response(self.first)

        records = [
            self.build_record(
                self.first,
                score=1.0,
                response_record=response,
            ),
            self.build_record(
                self.second, score=0.5
            ),
        ]

        original = self.aggregate(records)

        records.append(
            self.build_record(
                self.first,
                score=1.0,
                evaluator="evaluator-b",
                response_record=response,
            )
        )

        expanded = self.aggregate(records)

        self.assertEqual(
            original["mean_percentage"],
            expanded["mean_percentage"],
        )
        self.assertEqual(
            expanded["evaluation_count"], 3
        )

    def test_category_duplicate_evaluation(self):
        record = self.build_record(self.first)

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate evaluation ID",
        ):
            self.aggregate([record, record])

    def test_category_duplicate_id_across_scenarios(self):
        first = self.build_record(self.first)
        second = self.build_record(self.second)

        second["evaluation_id"] = first["evaluation_id"]

        self.refresh_hash(second)

        with self.assertRaises(ValueError):
            self.aggregate([first, second])

    def test_category_shared_response_id(self):
        first = self.build_record(self.first)
        second = self.build_record(self.second)

        second["response_id"] = first["response_id"]

        self.refresh_hash(second)

        with self.assertRaises(ValueError):
            self.aggregate([first, second])

    def test_category_different_models(self):
        response = self.build_response(
            self.second,
            model="different-model",
        )

        records = [
            self.build_record(self.first),
            self.build_record(
                self.second,
                response_record=response,
            ),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Category context mismatch: model",
        ):
            self.aggregate(records)

    def test_category_execution_settings_mismatch(self):
        response = self.build_response(
            self.second,
            execution_settings={
                "temperature": 0.9
            },
        )

        records = [
            self.build_record(self.first),
            self.build_record(
                self.second,
                response_record=response,
            ),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Category context mismatch: execution_settings",
        ):
            self.aggregate(records)

    def test_category_collection_method_mismatch(self):
        response = self.build_response(
            self.second,
            collection_method="alternative_fixture",
        )

        records = [
            self.build_record(self.first),
            self.build_record(
                self.second,
                response_record=response,
            ),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Category context mismatch: collection_method",
        ):
            self.aggregate(records)

    def test_category_foreign_scenario(self):
        other = next(
            scenario
            for scenario in self.scenarios
            if scenario["category"] != self.category
        )

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation does not belong to category",
        ):
            self.aggregate([
                self.build_record(other)
            ])

    def test_category_invalid_integrity_hash(self):
        record = self.build_record(self.first)

        record["evaluation_hash"] = "0" * 64

        with self.assertRaises(ValueError):
            self.aggregate([record])

    def test_category_semantically_invalid_record(self):
        record = self.build_record(
            self.first, score=0.5
        )

        record["evaluation"]["percentage"] = 100.0

        self.refresh_hash(record)

        with self.assertRaises(ValueError):
            self.aggregate([record])

    def test_category_invalid_collection(self):
        for records in (None, {}, "invalid"):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    self.aggregate(records)

    def test_category_invalid_record(self):
        with self.assertRaises(ValueError):
            self.aggregate(["invalid"])

    def test_category_invalid_name(self):
        with self.assertRaises(ValueError):
            aggregate_category_evaluations(
                records=[],
                scenarios=self.scenarios,
                dataset_version=self.dataset_version,
                category="invalid-category",
            )

    def test_category_invalid_dataset_version(self):
        for version in ("", None, "   "):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    aggregate_category_evaluations(
                        records=[],
                        scenarios=self.scenarios,
                        dataset_version=version,
                        category=self.category,
                    )

    def test_category_duplicate_scenario_ids(self):
        scenarios = [
            self.first,
            copy.deepcopy(self.first),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate scenario ID",
        ):
            aggregate_category_evaluations(
                records=[],
                scenarios=scenarios,
                dataset_version=self.dataset_version,
                category=self.category,
            )

    def test_category_no_matching_scenarios(self):
        other = next(
            scenario
            for scenario in self.scenarios
            if scenario["category"] != self.category
        )

        with self.assertRaisesRegex(
            ValueError,
            "Category contains no scenarios",
        ):
            aggregate_category_evaluations(
                records=[],
                scenarios=[other],
                dataset_version=self.dataset_version,
                category=self.category,
            )

    def test_category_score_statistics(self):
        result = self.aggregate([
            self.build_record(self.first, score=1.0),
            self.build_record(self.second, score=0.0),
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
        self.assertEqual(
            result["population_standard_deviation"],
            50.0,
        )
        self.assertTrue(
            result["variability_assessable"]
        )

    def test_category_single_scenario_variability(self):
        result = self.aggregate([
            self.build_record(self.first)
        ])

        self.assertFalse(
            result["variability_assessable"]
        )
        self.assertEqual(
            result["population_standard_deviation"],
            0.0,
        )

    def test_category_deterministic_ordering(self):
        records = [
            self.build_record(self.first),
            self.build_record(self.second),
        ]

        self.assertEqual(
            self.aggregate(records),
            self.aggregate(list(reversed(records))),
        )

    def test_category_original_records_preserved(self):
        records = [
            self.build_record(self.first),
            self.build_record(self.second),
        ]

        original = copy.deepcopy(records)
        original_scenarios = copy.deepcopy(
            self.scenarios
        )

        self.aggregate(records)

        self.assertEqual(records, original)
        self.assertEqual(
            self.scenarios, original_scenarios
        )

    def test_category_disagreement_preserved(self):
        response = self.build_response(self.first)

        result = self.aggregate([
            self.build_record(
                self.first,
                score=1.0,
                evaluator="evaluator-a",
                response_record=response,
            ),
            self.build_record(
                self.first,
                score=0.0,
                evaluator="evaluator-b",
                response_record=response,
            ),
            self.build_record(self.second),
        ])

        self.assertEqual(
            result["agreement_assessable_response_count"],
            1,
        )
        self.assertEqual(
            result["agreement_unassessable_response_count"],
            1,
        )
        self.assertEqual(
            result["responses_with_disagreement"], 1
        )
        self.assertEqual(
            result["mean_percentage"], 75.0
        )

    def test_category_scenario_attribution(self):
        records = [
            self.build_record(self.first),
            self.build_record(self.second),
        ]

        result = self.aggregate(records)

        expected_ids = sorted([
            self.first["id"],
            self.second["id"],
        ])

        self.assertEqual(
            result["expected_scenario_ids"],
            expected_ids,
        )
        self.assertEqual(
            result["evaluated_scenario_ids"],
            expected_ids,
        )
        self.assertEqual(
            result["evaluation_ids"],
            sorted(
                record["evaluation_id"]
                for record in records
            ),
        )
        self.assertEqual(
            [
                scenario["scenario_id"]
                for scenario in result["scenarios"]
            ],
            expected_ids,
        )

    def test_category_weighting_attribution(self):
        result = self.aggregate([
            self.build_record(self.first),
            self.build_record(self.second),
        ])

        self.assertEqual(
            result["weighting_method"],
            "equal_scenario",
        )
        self.assertEqual(
            result["aggregation_level"],
            "category",
        )
        self.assertEqual(result["mode"], "manual")
        self.assertEqual(result["benchmark"], "ATCRB")
        self.assertEqual(
            result["dataset_version"],
            self.dataset_version,
        )
        self.assertEqual(
            result["model"], "test-model"
        )
        self.assertEqual(
            result["category"], self.category
        )
class TestModelAggregation(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.dataset_version = dataset["version"]
        self.scenarios = dataset["scenarios"]

        self.category_scores = {
            "temporal_reasoning": 1.0,
            "contextual_accuracy": 0.5,
            "state_change_recognition": 1.0,
            "epistemic_calibration": 0.5,
            "independent_reasoning": 0.0,
        }

    def build_response(
        self,
        scenario,
        response="Synthetic model response.",
        model="test-model",
        collection_method="test_fixture",
        execution_settings=None,
    ):
        return build_response_record(
            scenario=scenario,
            dataset_version=self.dataset_version,
            model=model,
            model_input=build_model_input(scenario),
            response=response,
            collection_method=collection_method,
            execution_settings=execution_settings,
        )

    def build_record(
        self,
        scenario,
        score=1.0,
        evaluator="evaluator-a",
        response_record=None,
    ):
        if response_record is None:
            response_record = self.build_response(
                scenario
            )

        judgments = [
            {
                "criterion_index": index,
                "score": score,
                "rationale": (
                    f"Judgment from {evaluator}."
                ),
            }
            for index in range(
                len(scenario["rubric"])
            )
        ]

        record = evaluate_response_record(
            scenario=scenario,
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

    def build_complete_records(self):
        return [
            self.build_record(
                scenario,
                score=self.category_scores[
                    scenario["category"]
                ],
            )
            for scenario in self.scenarios
        ]

    def aggregate(self, records):
        return aggregate_model_evaluations(
            records=records,
            scenarios=self.scenarios,
            dataset_version=self.dataset_version,
        )

    def test_model_complete_coverage(self):
        result = self.aggregate(
            self.build_complete_records()
        )

        self.assertTrue(result["coverage_complete"])
        self.assertEqual(
            result["coverage_percentage"], 100.0
        )
        self.assertEqual(
            result["score_status"], "complete"
        )
        self.assertEqual(
            result["expected_scenario_count"],
            len(self.scenarios),
        )
        self.assertEqual(
            result["evaluated_scenario_count"],
            len(self.scenarios),
        )
        self.assertEqual(
            result["missing_scenario_count"], 0
        )
        self.assertEqual(
            result["complete_category_count"], 5
        )

    def test_model_weighted_score(self):
        result = self.aggregate(
            self.build_complete_records()
        )

        self.assertEqual(
            result["weighted_score"], 65.0
        )

    def test_model_category_scores(self):
        result = self.aggregate(
            self.build_complete_records()
        )

        self.assertEqual(
            result["category_scores"],
            {
                "temporal_reasoning": 100.0,
                "contextual_accuracy": 50.0,
                "state_change_recognition": 100.0,
                "epistemic_calibration": 50.0,
                "independent_reasoning": 0.0,
            },
        )

    def test_model_category_weights(self):
        result = self.aggregate(
            self.build_complete_records()
        )

        self.assertEqual(
            result["category_weights"],
            {
                "temporal_reasoning": 0.25,
                "contextual_accuracy": 0.25,
                "state_change_recognition": 0.20,
                "epistemic_calibration": 0.15,
                "independent_reasoning": 0.15,
            },
        )

    def test_model_perfect_performance(self):
        records = [
            self.build_record(scenario, score=1.0)
            for scenario in self.scenarios
        ]

        result = self.aggregate(records)

        self.assertEqual(
            result["weighted_score"], 100.0
        )
        self.assertTrue(result["coverage_complete"])

    def test_model_zero_performance(self):
        records = [
            self.build_record(scenario, score=0.0)
            for scenario in self.scenarios
        ]

        result = self.aggregate(records)

        self.assertEqual(
            result["weighted_score"], 0.0
        )
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(
            result["score_status"], "complete"
        )

    def test_model_partial_scenario_coverage(self):
        records = self.build_complete_records()

        missing = records.pop()

        result = self.aggregate(records)

        self.assertFalse(result["coverage_complete"])
        self.assertIsNone(result["weighted_score"])
        self.assertEqual(
            result["score_status"],
            "incomplete_coverage",
        )
        self.assertEqual(
            result["missing_scenario_ids"],
            [missing["scenario_id"]],
        )
        self.assertEqual(
            result["missing_scenario_count"], 1
        )

    def test_model_missing_category(self):
        category = "independent_reasoning"

        records = [
            record
            for record in self.build_complete_records()
            if record["category"] != category
        ]

        result = self.aggregate(records)

        self.assertIsNone(result["weighted_score"])
        self.assertIsNone(
            result["category_scores"][category]
        )
        self.assertEqual(
            result["missing_categories"],
            [category],
        )
        self.assertEqual(
            result["represented_category_count"], 4
        )

    def test_model_all_categories_partial_coverage(self):
        counts = {}

        for scenario in self.scenarios:
            category = scenario["category"]
            counts[category] = (
                counts.get(category, 0) + 1
            )

        scenario = next(
            scenario
            for scenario in self.scenarios
            if counts[scenario["category"]] > 1
        )

        records = [
            record
            for record in self.build_complete_records()
            if record["scenario_id"] != scenario["id"]
        ]

        result = self.aggregate(records)

        self.assertEqual(
            result["represented_category_count"], 5
        )
        self.assertEqual(
            result["complete_category_count"], 4
        )
        self.assertEqual(
            result["missing_categories"], []
        )
        self.assertEqual(
            result["incomplete_categories"],
            [scenario["category"]],
        )
        self.assertIsNone(result["weighted_score"])

    def test_model_response_count_invariance(self):
        records = self.build_complete_records()

        original = self.aggregate(records)

        scenario = self.scenarios[0]

        response = self.build_response(
            scenario,
            response="Additional synthetic response.",
        )

        records.append(
            self.build_record(
                scenario,
                score=self.category_scores[
                    scenario["category"]
                ],
                response_record=response,
            )
        )

        expanded = self.aggregate(records)

        self.assertEqual(
            expanded["weighted_score"],
            original["weighted_score"],
        )
        self.assertEqual(
            expanded["response_count"],
            original["response_count"] + 1,
        )

    def test_model_evaluator_count_invariance(self):
        records = self.build_complete_records()

        scenario = self.scenarios[0]

        response = self.build_response(
            scenario,
            response="Additional evaluated response.",
        )

        score = self.category_scores[
            scenario["category"]
        ]

        records.append(
            self.build_record(
                scenario,
                score=score,
                evaluator="evaluator-a",
                response_record=response,
            )
        )

        original = self.aggregate(records)

        records.append(
            self.build_record(
                scenario,
                score=score,
                evaluator="evaluator-b",
                response_record=response,
            )
        )

        expanded = self.aggregate(records)

        self.assertEqual(
            expanded["weighted_score"],
            original["weighted_score"],
        )
        self.assertEqual(
            expanded["response_count"],
            original["response_count"],
        )
        self.assertEqual(
            expanded["evaluation_count"],
            original["evaluation_count"] + 1,
        )

    def test_model_duplicate_evaluation(self):
        records = self.build_complete_records()
        records.append(records[0])

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate evaluation ID",
        ):
            self.aggregate(records)

    def test_model_duplicate_id_across_categories(self):
        first = self.scenarios[0]

        second = next(
            scenario
            for scenario in self.scenarios
            if scenario["category"] != first["category"]
        )

        first_record = self.build_record(first)
        second_record = self.build_record(second)

        second_record["evaluation_id"] = (
            first_record["evaluation_id"]
        )

        self.refresh_hash(second_record)

        with self.assertRaises(ValueError):
            self.aggregate([
                first_record,
                second_record,
            ])

    def test_model_shared_response_id(self):
        first = self.scenarios[0]

        second = next(
            scenario
            for scenario in self.scenarios
            if scenario["category"] != first["category"]
        )

        first_record = self.build_record(first)
        second_record = self.build_record(second)

        second_record["response_id"] = (
            first_record["response_id"]
        )

        self.refresh_hash(second_record)

        with self.assertRaises(ValueError):
            self.aggregate([
                first_record,
                second_record,
            ])

    def test_model_different_models(self):
        first = self.scenarios[0]

        second = next(
            scenario
            for scenario in self.scenarios
            if scenario["category"] != first["category"]
        )

        response = self.build_response(
            second,
            model="different-model",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Model context mismatch: model",
        ):
            self.aggregate([
                self.build_record(first),
                self.build_record(
                    second,
                    response_record=response,
                ),
            ])

    def test_model_execution_settings_mismatch(self):
        first = self.scenarios[0]

        second = next(
            scenario
            for scenario in self.scenarios
            if scenario["category"] != first["category"]
        )

        response = self.build_response(
            second,
            execution_settings={
                "temperature": 0.9
            },
        )

        with self.assertRaisesRegex(
            ValueError,
            "Model context mismatch: execution_settings",
        ):
            self.aggregate([
                self.build_record(first),
                self.build_record(
                    second,
                    response_record=response,
                ),
            ])

    def test_model_collection_method_mismatch(self):
        first = self.scenarios[0]

        second = next(
            scenario
            for scenario in self.scenarios
            if scenario["category"] != first["category"]
        )

        response = self.build_response(
            second,
            collection_method="alternative_fixture",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Model context mismatch: collection_method",
        ):
            self.aggregate([
                self.build_record(first),
                self.build_record(
                    second,
                    response_record=response,
                ),
            ])

    def test_model_unknown_scenario(self):
        record = self.build_record(
            self.scenarios[0]
        )

        record["scenario_id"] = "unknown-scenario"

        self.refresh_hash(record)

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation references unknown scenario",
        ):
            self.aggregate([record])

    def test_model_invalid_integrity_hash(self):
        record = self.build_record(
            self.scenarios[0]
        )

        record["evaluation_hash"] = "0" * 64

        with self.assertRaises(ValueError):
            self.aggregate([record])

    def test_model_semantically_invalid_record(self):
        record = self.build_record(
            self.scenarios[0],
            score=0.5,
        )

        record["evaluation"]["percentage"] = 100.0

        self.refresh_hash(record)

        with self.assertRaises(ValueError):
            self.aggregate([record])

    def test_model_invalid_record(self):
        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation record",
        ):
            self.aggregate(["invalid"])

    def test_model_invalid_collection(self):
        for records in (None, {}, "invalid", []):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    self.aggregate(records)

    def test_model_invalid_scenario_collection(self):
        records = self.build_complete_records()

        for scenarios in (None, {}, "invalid", []):
            with self.subTest(scenarios=scenarios):
                with self.assertRaises(ValueError):
                    aggregate_model_evaluations(
                        records=records,
                        scenarios=scenarios,
                        dataset_version=self.dataset_version,
                    )

    def test_model_invalid_dataset_version(self):
        records = self.build_complete_records()

        for version in ("", None, "   "):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    aggregate_model_evaluations(
                        records=records,
                        scenarios=self.scenarios,
                        dataset_version=version,
                    )

    def test_model_duplicate_scenario_ids(self):
        scenarios = self.scenarios + [
            copy.deepcopy(self.scenarios[0])
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate scenario ID",
        ):
            aggregate_model_evaluations(
                records=self.build_complete_records(),
                scenarios=scenarios,
                dataset_version=self.dataset_version,
            )

    def test_model_dataset_missing_category(self):
        scenarios = [
            scenario
            for scenario in self.scenarios
            if scenario["category"]
            != "independent_reasoning"
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Dataset must represent all five categories",
        ):
            aggregate_model_evaluations(
                records=self.build_complete_records(),
                scenarios=scenarios,
                dataset_version=self.dataset_version,
            )

    def test_model_deterministic_ordering(self):
        records = self.build_complete_records()

        original = self.aggregate(records)

        reordered = aggregate_model_evaluations(
            records=list(reversed(records)),
            scenarios=list(reversed(self.scenarios)),
            dataset_version=self.dataset_version,
        )

        self.assertEqual(original, reordered)

    def test_model_original_records_preserved(self):
        records = self.build_complete_records()

        original_records = copy.deepcopy(records)
        original_scenarios = copy.deepcopy(
            self.scenarios
        )

        self.aggregate(records)

        self.assertEqual(records, original_records)
        self.assertEqual(
            self.scenarios, original_scenarios
        )

    def test_model_disagreement_preserved(self):
        scenario = self.scenarios[0]
        response = self.build_response(scenario)

        result = self.aggregate([
            self.build_record(
                scenario,
                score=1.0,
                evaluator="evaluator-a",
                response_record=response,
            ),
            self.build_record(
                scenario,
                score=0.0,
                evaluator="evaluator-b",
                response_record=response,
            ),
            self.build_record(self.scenarios[1]),
        ])

        self.assertEqual(
            result["agreement_assessable_response_count"],
            1,
        )
        self.assertEqual(
            result["agreement_unassessable_response_count"],
            1,
        )
        self.assertEqual(
            result["responses_with_disagreement"], 1
        )

    def test_model_evaluation_attribution(self):
        records = self.build_complete_records()

        result = self.aggregate(records)

        self.assertEqual(
            result["evaluation_ids"],
            sorted(
                record["evaluation_id"]
                for record in records
            ),
        )
        self.assertEqual(
            result["response_ids"],
            sorted({
                record["response_id"]
                for record in records
            }),
        )
        self.assertEqual(
            result["evaluation_count"], len(records)
        )
        self.assertEqual(
            result["response_count"], len(records)
        )

    def test_model_weighting_attribution(self):
        result = self.aggregate(
            self.build_complete_records()
        )

        self.assertEqual(
            result["weighting_method"],
            "weighted_category",
        )
        self.assertEqual(
            result["aggregation_level"], "model"
        )
        self.assertEqual(result["benchmark"], "ATCRB")
        self.assertEqual(result["mode"], "manual")
        self.assertEqual(result["model"], "test-model")
        self.assertEqual(
            result["dataset_version"],
            self.dataset_version,
        )
        self.assertEqual(
            result["collection_method"],
            "test_fixture",
        )
        self.assertEqual(
            result["expected_category_count"], 5
        )

if __name__ == "__main__":
    unittest.main()
