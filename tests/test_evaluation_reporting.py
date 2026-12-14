
"""Tests for manual evaluation reporting."""

import unittest

from copy import deepcopy
from unittest.mock import patch

from benchmark.evaluation_reporting import (
    select_evaluation_records,
    generate_model_report,
)


class TestEvaluationReporting(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                "evaluation_id": "evaluation-002",
                "dataset_version": "0.2.0",
                "model": "model-a",
                "collection_method": "manual",
                "execution_settings": {
                    "temperature": 0.0,
                },
            },
            {
                "evaluation_id": "evaluation-001",
                "dataset_version": "0.2.0",
                "model": "model-a",
                "collection_method": "manual",
                "execution_settings": {
                    "temperature": 0.0,
                },
            },
            {
                "evaluation_id": "evaluation-003",
                "dataset_version": "0.2.0",
                "model": "model-b",
                "collection_method": "manual",
                "execution_settings": {
                    "temperature": 0.0,
                },
            },
            {
                "evaluation_id": "evaluation-004",
                "dataset_version": "0.1.0",
                "model": "model-a",
                "collection_method": "manual",
                "execution_settings": {
                    "temperature": 0.0,
                },
            },
        ]

    def select(self, **overrides):
        arguments = {
            "records": self.records,
            "dataset_version": "0.2.0",
            "model": "model-a",
        }

        arguments.update(overrides)

        return select_evaluation_records(**arguments)

    def test_select_model(self):
        selected = self.select()

        self.assertEqual(len(selected), 2)

        self.assertTrue(
            all(
                record["model"] == "model-a"
                for record in selected
            )
        )

    def test_select_dataset_version(self):
        selected = self.select(
            dataset_version="0.1.0"
        )

        self.assertEqual(len(selected), 1)

        self.assertEqual(
            selected[0]["evaluation_id"],
            "evaluation-004",
        )

    def test_deterministic_ordering(self):
        selected = self.select()

        self.assertEqual(
            [
                record["evaluation_id"]
                for record in selected
            ],
            [
                "evaluation-001",
                "evaluation-002",
            ],
        )

        self.assertEqual(
            selected,
            self.select(
                records=list(reversed(self.records))
            ),
        )

    def test_original_records_preserved(self):
        original = deepcopy(self.records)

        selected = self.select()

        selected[0]["model"] = "modified"

        selected[0]["execution_settings"][
            "temperature"
        ] = 1.0

        self.assertEqual(self.records, original)

    def test_collection_method_filter(self):
        self.records[0]["collection_method"] = "api"

        selected = self.select(
            collection_method="manual"
        )

        self.assertEqual(len(selected), 1)

        self.assertEqual(
            selected[0]["evaluation_id"],
            "evaluation-001",
        )

    def test_execution_settings_filter(self):
        self.records[0]["execution_settings"] = {
            "temperature": 0.7,
        }

        selected = self.select(
            execution_settings={
                "temperature": 0.0,
            }
        )

        self.assertEqual(len(selected), 1)

        self.assertEqual(
            selected[0]["evaluation_id"],
            "evaluation-001",
        )

    def test_empty_execution_settings_filter(self):
        self.records[0]["execution_settings"] = {}

        selected = self.select(
            execution_settings={}
        )

        self.assertEqual(len(selected), 1)

        self.assertEqual(
            selected[0]["evaluation_id"],
            "evaluation-002",
        )

    def test_ambiguous_collection_methods(self):
        self.records[0]["collection_method"] = "api"

        with self.assertRaisesRegex(
            ValueError,
            "Multiple experimental configurations",
        ):
            self.select()

    def test_ambiguous_execution_settings(self):
        self.records[0]["execution_settings"] = {
            "temperature": 0.7,
        }

        with self.assertRaisesRegex(
            ValueError,
            "Multiple experimental configurations",
        ):
            self.select()

    def test_no_matching_model(self):
        with self.assertRaisesRegex(
            ValueError,
            "No evaluations match",
        ):
            self.select(model="unknown-model")

    def test_no_matching_dataset_version(self):
        with self.assertRaisesRegex(
            ValueError,
            "No evaluations match",
        ):
            self.select(dataset_version="9.9.9")

    def test_empty_collection(self):
        with self.assertRaisesRegex(
            ValueError,
            "No evaluations match",
        ):
            self.select(records=[])

    def test_invalid_collection(self):
        for records in (None, {}, "invalid"):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    self.select(records=records)

    def test_invalid_record(self):
        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation record",
        ):
            self.select(records=[None])

    def test_invalid_dataset_version(self):
        for version in (None, "", " ", 123):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    self.select(
                        dataset_version=version
                    )

    def test_invalid_model(self):
        for model in (None, "", " ", 123):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    self.select(model=model)

    def test_invalid_collection_method(self):
        for method in ("", " ", 123):
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    self.select(
                        collection_method=method
                    )

    def test_invalid_execution_settings(self):
        for settings in ("invalid", [], 123):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    self.select(
                        execution_settings=settings
                    )

    @patch(
        "benchmark.evaluation_reporting."
        "aggregate_model_evaluations"
    )
    @patch(
        "benchmark.evaluation_reporting."
        "load_evaluation_records"
    )
    def test_generate_model_report(
        self,
        mock_load,
        mock_aggregate,
    ):
        dataset = {
            "version": "0.2.0",
            "scenarios": [
                {"id": "synthetic-scenario"},
            ],
        }

        mock_load.return_value = self.records

        expected_report = {
            "aggregation_level": "model",
            "weighted_score": 85.0,
        }

        mock_aggregate.return_value = expected_report

        result = generate_model_report(
            dataset=dataset,
            model="model-a",
            directory="synthetic-directory",
            collection_method="manual",
            execution_settings={
                "temperature": 0.0,
            },
        )

        mock_load.assert_called_once_with(
            directory="synthetic-directory"
        )

        mock_aggregate.assert_called_once_with(
            records=self.select(),
            scenarios=dataset["scenarios"],
            dataset_version="0.2.0",
        )

        self.assertEqual(result, expected_report)

    @patch(
        "benchmark.evaluation_reporting."
        "load_evaluation_records"
    )
    def test_invalid_dataset(self, mock_load):
        for dataset in (None, [], "invalid"):
            with self.subTest(dataset=dataset):
                with self.assertRaises(ValueError):
                    generate_model_report(
                        dataset=dataset,
                        model="model-a",
                    )

        mock_load.assert_not_called()

    @patch(
        "benchmark.evaluation_reporting."
        "load_evaluation_records"
    )
    def test_invalid_dataset_scenarios(
        self,
        mock_load,
    ):
        for scenarios in (None, [], {}, "invalid"):
            with self.subTest(scenarios=scenarios):
                with self.assertRaises(ValueError):
                    generate_model_report(
                        dataset={
                            "version": "0.2.0",
                            "scenarios": scenarios,
                        },
                        model="model-a",
                    )

        mock_load.assert_not_called()

    @patch(
        "benchmark.evaluation_reporting."
        "aggregate_model_evaluations"
    )
    @patch(
        "benchmark.evaluation_reporting."
        "load_evaluation_records"
    )
    def test_report_without_matching_evaluations(
        self,
        mock_load,
        mock_aggregate,
    ):
        mock_load.return_value = []

        with self.assertRaisesRegex(
            ValueError,
            "No evaluations match",
        ):
            generate_model_report(
                dataset={
                    "version": "0.2.0",
                    "scenarios": [
                        {"id": "synthetic-scenario"},
                    ],
                },
                model="model-a",
            )

        mock_aggregate.assert_not_called()

    @patch(
        "benchmark.evaluation_reporting."
        "aggregate_model_evaluations"
    )
    @patch(
        "benchmark.evaluation_reporting."
        "load_evaluation_records"
    )
    def test_storage_error_propagation(
        self,
        mock_load,
        mock_aggregate,
    ):
        mock_load.side_effect = ValueError(
            "Evaluation integrity check failed"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            generate_model_report(
                dataset={
                    "version": "0.2.0",
                    "scenarios": [
                        {"id": "synthetic-scenario"},
                    ],
                },
                model="model-a",
            )

        mock_aggregate.assert_not_called()

    @patch(
        "benchmark.evaluation_reporting."
        "aggregate_model_evaluations"
    )
    @patch(
        "benchmark.evaluation_reporting."
        "load_evaluation_records"
    )
    def test_aggregation_error_propagation(
        self,
        mock_load,
        mock_aggregate,
    ):
        mock_load.return_value = self.records

        mock_aggregate.side_effect = ValueError(
            "Invalid evaluation semantics"
        )

        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation semantics",
        ):
            generate_model_report(
                dataset={
                    "version": "0.2.0",
                    "scenarios": [
                        {"id": "synthetic-scenario"},
                    ],
                },
                model="model-a",
            )


if __name__ == "__main__":
    unittest.main()
