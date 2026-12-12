import hashlib
import unittest

from uuid import UUID

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.response_collector import (
    build_response_record,
)


class TestResponseCollector(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = dataset["scenarios"][0]

        self.arguments = {
            "scenario": self.scenario,
            "dataset_version": dataset["version"],
            "model": "test-model",
            "model_input": build_model_input(
                self.scenario
            ),
            "response": "  Example response.\n",
            "collection_method": "test_fixture",
            "execution_settings": None,
        }

    def build_record(self, **changes):
        arguments = self.arguments.copy()
        arguments.update(changes)
        return build_response_record(**arguments)

    def test_response_preserved_verbatim(self):
        record = self.build_record()

        self.assertEqual(
            record["response"],
            self.arguments["response"],
        )

    def test_response_hash_accuracy(self):
        record = self.build_record()

        expected = hashlib.sha256(
            self.arguments["response"].encode("utf-8")
        ).hexdigest()

        self.assertEqual(
            record["response_hash"],
            expected,
        )

    def test_modified_response_changes_hash(self):
        first = self.build_record()
        second = self.build_record(
            response="Different response."
        )

        self.assertNotEqual(
            first["response_hash"],
            second["response_hash"],
        )

    def test_unique_response_identifiers(self):
        first = self.build_record()
        second = self.build_record()

        UUID(first["response_id"])
        UUID(second["response_id"])

        self.assertNotEqual(
            first["response_id"],
            second["response_id"],
        )

    def test_dataset_and_scenario_attribution(self):
        record = self.build_record()

        self.assertEqual(
            record["dataset_version"],
            self.arguments["dataset_version"],
        )

        self.assertEqual(
            record["scenario_id"],
            self.scenario["id"],
        )

    def test_unknown_settings_preserved(self):
        record = self.build_record()

        self.assertIsNone(
            record["execution_settings"]
        )

    def test_execution_settings_preserved(self):
        settings = {
            "temperature": 0.2,
            "max_tokens": 500,
        }

        record = self.build_record(
            execution_settings=settings
        )

        self.assertEqual(
            record["execution_settings"],
            settings,
        )

        settings["temperature"] = 0.9

        self.assertEqual(
            record["execution_settings"]["temperature"],
            0.2,
        )

    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            self.build_record(
                execution_settings="unknown"
            )

    def test_empty_response_rejected(self):
        with self.assertRaises(ValueError):
            self.build_record(response="   ")

    def test_missing_model_rejected(self):
        with self.assertRaises(ValueError):
            self.build_record(model="")

    def test_modified_prompt_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Model input does not match benchmark prompt",
        ):
            self.build_record(
                model_input="Modified prompt"
            )

    def test_record_remains_unscored(self):
        record = self.build_record()

        self.assertEqual(
            record["record_type"],
            "model_response",
        )

        for field in (
            "evaluation",
            "score",
            "judgments",
            "rubric",
            "expected_reasoning",
        ):
            self.assertNotIn(field, record)


if __name__ == "__main__":
    unittest.main()
