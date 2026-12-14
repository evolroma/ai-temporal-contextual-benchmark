"""Integration tests for evaluation record persistence."""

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

from benchmark.evaluation_workflow import (
    evaluate_response_record,
)

from benchmark.evaluation_storage import (
    calculate_evaluation_hash,
    validate_evaluation_integrity,
    save_evaluation_record,
    load_evaluation_record,
    load_evaluation_records,
)

class TestEvaluationStorage(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.directory = (
            Path(self.temp.name) / "evaluations"
        )

        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = dataset["scenarios"][0]
        self.dataset_version = dataset["version"]

        self.record = self.build_record()

    def build_record(
        self,
        response="Synthetic model response.",
        rationale="Synthetic evaluator judgment.",
    ):
        response_record = build_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            model="test-model",
            model_input=build_model_input(
                self.scenario
            ),
            response=response,
            collection_method="test_fixture",
            execution_settings=None,
        )

        judgments = [
            {
                "criterion_index": index,
                "score": 1.0,
                "rationale": rationale,
            }
            for index in range(
                len(self.scenario["rubric"])
            )
        ]

        return evaluate_response_record(
            scenario=self.scenario,
            dataset_version=self.dataset_version,
            response_record=response_record,
            evaluator="test-evaluator",
            judgments=judgments,
        )

    def save(self, record=None):
        if record is None:
            record = self.record

        return save_evaluation_record(
            record,
            self.directory,
        )

    def load(self, evaluation_id=None):
        if evaluation_id is None:
            evaluation_id = self.record[
                "evaluation_id"
            ]

        return load_evaluation_record(
            evaluation_id,
            self.directory,
        )

    def modify_stored_record(self, modifier):
        path = self.save()

        stored = json.loads(
            path.read_text(encoding="utf-8")
        )

        modifier(stored)

        path.write_text(
            json.dumps(stored, ensure_ascii=False),
            encoding="utf-8",
        )

    def test_successful_save(self):
        path = self.save()

        self.assertTrue(path.is_file())

        self.assertEqual(
            path.name,
            f"{self.record['evaluation_id']}.json",
        )

        stored = json.loads(
            path.read_text(encoding="utf-8")
        )

        self.assertEqual(
            len(stored["evaluation_hash"]),
            64,
        )

        self.assertTrue(
            validate_evaluation_integrity(stored)
        )

    def test_successful_load(self):
        self.save()

        loaded = self.load()

        expected = copy.deepcopy(self.record)

        expected["evaluation_hash"] = (
            calculate_evaluation_hash(expected)
        )

        self.assertEqual(loaded, expected)

    def test_hash_determinism(self):
        original = calculate_evaluation_hash(
            self.record
        )

        reordered = dict(
            reversed(list(self.record.items()))
        )

        self.assertEqual(
            calculate_evaluation_hash(reordered),
            original,
        )

        reordered["evaluation_hash"] = original

        self.assertEqual(
            calculate_evaluation_hash(reordered),
            original,
        )

    def test_modified_score_rejected(self):
        def modify(record):
            record["evaluation"]["percentage"] = 50.0

        self.modify_stored_record(modify)

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            self.load()

    def test_modified_rationale_rejected(self):
        def modify(record):
            record["evaluation"]["criteria"][0][
                "rationale"
            ] = "Modified rationale."

        self.modify_stored_record(modify)

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            self.load()

    def test_modified_metadata_rejected(self):
        def modify(record):
            record["evaluator"] = "different-evaluator"

        self.modify_stored_record(modify)

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            self.load()

    def test_invalid_uuid_rejected(self):
        altered = copy.deepcopy(self.record)
        altered["evaluation_id"] = "invalid-uuid"

        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation ID",
        ):
            self.save(altered)

        self.assertFalse(self.directory.exists())

    def test_path_traversal_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation ID",
        ):
            self.load("../../unauthorized")

    def test_duplicate_evaluation_rejected(self):
        path = self.save()
        original = path.read_bytes()

        with self.assertRaises(FileExistsError):
            self.save()

        self.assertEqual(
            path.read_bytes(),
            original,
        )

    def test_response_hash_mismatch(self):
        def modify(record):
            record["response"] = "Modified response."

        self.modify_stored_record(modify)

        with self.assertRaisesRegex(
            ValueError,
            "Response integrity check failed",
        ):
            self.load()

    def test_simulation_rejected(self):
        altered = copy.deepcopy(self.record)
        altered["mode"] = "simulation"

        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation mode",
        ):
            self.save(altered)

    def test_original_record_preserved(self):
        original = copy.deepcopy(self.record)

        self.save()

        self.assertEqual(self.record, original)

        self.assertNotIn(
            "evaluation_hash",
            self.record,
        )

    def test_missing_evaluation(self):
        with self.assertRaises(FileNotFoundError):
            self.load(str(uuid4()))

    def test_multilingual_preservation(self):
        response = "  Español, English, 日本語.\r\n"
        rationale = "Evaluación: información válida."

        record = self.build_record(
            response=response,
            rationale=rationale,
        )

        self.save(record)

        loaded = self.load(
            record["evaluation_id"]
        )

        self.assertEqual(
            loaded["response"],
            response,
        )

        self.assertEqual(
            loaded["evaluation"]["criteria"][0][
                "rationale"
            ],
            rationale,
        )

    def test_identifier_mismatch(self):
        path = self.save()

        stored = json.loads(
            path.read_text(encoding="utf-8")
        )

        stored["evaluation_id"] = str(uuid4())

        stored["evaluation_hash"] = (
            calculate_evaluation_hash(stored)
        )

        path.write_text(
            json.dumps(stored),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation ID mismatch",
        ):
            self.load()

    def test_missing_integrity_hash(self):
        def modify(record):
            del record["evaluation_hash"]

        self.modify_stored_record(modify)

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            self.load()

    def test_incorrect_supplied_hash(self):
        altered = copy.deepcopy(self.record)
        altered["evaluation_hash"] = "0" * 64

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            self.save(altered)

        self.assertFalse(self.directory.exists())

    def test_nonfinite_values_rejected(self):
        altered = copy.deepcopy(self.record)

        altered["evaluation"]["percentage"] = (
            float("nan")
        )

        with self.assertRaises(ValueError):
            self.save(altered)

        self.assertFalse(self.directory.exists())


    def test_bulk_missing_directory(self):
        self.assertFalse(self.directory.exists())

        records = load_evaluation_records(
            self.directory
        )

        self.assertEqual(records, [])
        self.assertFalse(self.directory.exists())

    def test_bulk_empty_directory(self):
        self.directory.mkdir()

        records = load_evaluation_records(
            self.directory
        )

        self.assertEqual(records, [])

    def test_bulk_single_evaluation(self):
        self.save()

        records = load_evaluation_records(
            self.directory
        )

        self.assertEqual(
            records,
            [self.load()],
        )

    def test_bulk_multiple_evaluations(self):
        first = self.record
        second = self.build_record(
            response="Second synthetic response."
        )

        self.save(first)
        self.save(second)

        records = load_evaluation_records(
            self.directory
        )

        self.assertEqual(len(records), 2)

        self.assertEqual(
            {
                record["evaluation_id"]
                for record in records
            },
            {
                first["evaluation_id"],
                second["evaluation_id"],
            },
        )

    def test_bulk_deterministic_order(self):
        records = [
            self.build_record()
            for _ in range(3)
        ]

        ordered = sorted(
            records,
            key=lambda record: record["evaluation_id"],
        )

        for record in reversed(ordered):
            self.save(record)

        loaded = load_evaluation_records(
            self.directory
        )

        self.assertEqual(
            [
                record["evaluation_id"]
                for record in loaded
            ],
            [
                record["evaluation_id"]
                for record in ordered
            ],
        )

    def test_bulk_corrupted_evaluation_rejected(self):
        self.save(self.build_record())

        def modify(record):
            record["evaluation"]["percentage"] = 50.0

        self.modify_stored_record(modify)

        with self.assertRaisesRegex(
            ValueError,
            "Evaluation integrity check failed",
        ):
            load_evaluation_records(
                self.directory
            )

    def test_bulk_malformed_json_rejected(self):
        self.save()

        path = self.directory / f"{uuid4()}.json"

        path.write_text(
            "{invalid json",
            encoding="utf-8",
        )

        with self.assertRaises(json.JSONDecodeError):
            load_evaluation_records(
                self.directory
            )

    def test_bulk_invalid_filename_rejected(self):
        self.save()

        path = self.directory / "invalid-id.json"

        path.write_text(
            "{}",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation ID",
        ):
            load_evaluation_records(
                self.directory
            )

    def test_bulk_unrelated_file_ignored(self):
        self.save()

        path = self.directory / "notes.txt"

        path.write_text(
            "Research notes.",
            encoding="utf-8",
        )

        records = load_evaluation_records(
            self.directory
        )

        self.assertEqual(
            records,
            [self.load()],
        )

    def test_bulk_json_directory_rejected(self):
        self.save()

        path = self.directory / f"{uuid4()}.json"
        path.mkdir()

        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation file",
        ):
            load_evaluation_records(
                self.directory
            )

    def test_bulk_symbolic_link_rejected(self):
        original = self.save()

        link = self.directory / f"{uuid4()}.json"
        link.symlink_to(original)

        with self.assertRaisesRegex(
            ValueError,
            "Invalid evaluation file",
        ):
            load_evaluation_records(
                self.directory
            )

    def test_bulk_original_files_preserved(self):
        self.save()
        self.save(self.build_record())

        original = {
            path.name: path.read_bytes()
            for path in self.directory.iterdir()
        }

        load_evaluation_records(
            self.directory
        )

        current = {
            path.name: path.read_bytes()
            for path in self.directory.iterdir()
        }

        self.assertEqual(current, original)

if __name__ == "__main__":
    unittest.main()
