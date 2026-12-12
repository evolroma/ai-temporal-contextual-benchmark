import hashlib
import json
import tempfile
import unittest

from pathlib import Path
from uuid import uuid4

from benchmark.response_storage import (
    save_response_record,
    load_response_record,
    validate_response_integrity,
    validate_response_id,
)


class TestResponseStorage(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.directory = (
            Path(self.temp.name) / "responses"
        )

        response = "Example model response."

        self.record = {
            "benchmark": "ATCRB",
            "record_type": "model_response",
            "response_id": str(uuid4()),
            "response": response,
            "response_hash": hashlib.sha256(
                response.encode("utf-8")
            ).hexdigest(),
        }

    def test_save_valid_response(self):
        path = save_response_record(
            self.record, self.directory
        )

        self.assertTrue(path.is_file())

    def test_load_saved_response(self):
        save_response_record(
            self.record, self.directory
        )

        loaded = load_response_record(
            self.record["response_id"],
            self.directory,
        )

        self.assertEqual(loaded, self.record)

    def test_multilingual_response(self):
        response = "Español, English, 日本語."

        self.record["response"] = response
        self.record["response_hash"] = (
            hashlib.sha256(
                response.encode("utf-8")
            ).hexdigest()
        )

        save_response_record(
            self.record, self.directory
        )

        loaded = load_response_record(
            self.record["response_id"],
            self.directory,
        )

        self.assertEqual(
            loaded["response"], response
        )

    def test_directory_creation(self):
        self.assertFalse(self.directory.exists())

        save_response_record(
            self.record, self.directory
        )

        self.assertTrue(self.directory.is_dir())

    def test_overwrite_rejected(self):
        path = save_response_record(
            self.record, self.directory
        )

        original = path.read_bytes()

        with self.assertRaises(FileExistsError):
            save_response_record(
                self.record, self.directory
            )

        self.assertEqual(
            path.read_bytes(), original
        )

    def test_modified_response_rejected(self):
        path = save_response_record(
            self.record, self.directory
        )

        altered = dict(self.record)
        altered["response"] = "Modified response."

        path.write_text(
            json.dumps(altered),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            load_response_record(
                self.record["response_id"],
                self.directory,
            )

    def test_incorrect_hash_rejected(self):
        self.record["response_hash"] = "invalid"

        with self.assertRaises(ValueError):
            save_response_record(
                self.record, self.directory
            )

        self.assertFalse(self.directory.exists())

    def test_invalid_uuid_rejected(self):
        with self.assertRaises(ValueError):
            validate_response_id("invalid-id")

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            load_response_record(
                "../../outside",
                self.directory,
            )

    def test_mismatched_identifier_rejected(self):
        path = save_response_record(
            self.record, self.directory
        )

        altered = dict(self.record)
        altered["response_id"] = str(uuid4())

        path.write_text(
            json.dumps(altered),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            load_response_record(
                self.record["response_id"],
                self.directory,
            )

    def test_missing_record(self):
        with self.assertRaises(FileNotFoundError):
            load_response_record(
                str(uuid4()),
                self.directory,
            )

    def test_incorrect_record_type(self):
        self.record["record_type"] = "simulation"

        with self.assertRaises(ValueError):
            validate_response_integrity(
                self.record
            )


if __name__ == "__main__":
    unittest.main()
