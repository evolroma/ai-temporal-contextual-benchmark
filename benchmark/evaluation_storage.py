"""Integrity-checked storage for manual evaluations."""

import hashlib
import json

from pathlib import Path
from uuid import UUID

from benchmark.manual_evaluator import require_text

from benchmark.response_storage import (
    validate_response_id,
)


DEFAULT_EVALUATION_DIRECTORY = Path(
    "results/evaluations"
)


def validate_evaluation_id(evaluation_id):
    """Require a canonical evaluation UUID."""

    if not isinstance(evaluation_id, str):
        raise ValueError("Invalid evaluation ID")

    try:
        parsed = UUID(evaluation_id)
    except ValueError:
        raise ValueError(
            "Invalid evaluation ID"
        ) from None

    if str(parsed) != evaluation_id:
        raise ValueError("Invalid evaluation ID")

    return evaluation_id


def calculate_evaluation_hash(record):
    """Fingerprint the complete evaluation payload."""

    if not isinstance(record, dict):
        raise ValueError("Invalid evaluation record")

    payload = {
        key: value
        for key, value in record.items()
        if key != "evaluation_hash"
    }

    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def validate_evaluation_integrity(record):
    """Verify evaluation identity and content."""

    if not isinstance(record, dict):
        raise ValueError("Invalid evaluation record")

    if record.get("benchmark") != "ATCRB":
        raise ValueError(
            "Invalid benchmark attribution"
        )

    if record.get("mode") != "manual":
        raise ValueError("Invalid evaluation mode")

    validate_evaluation_id(
        record.get("evaluation_id")
    )

    validate_response_id(
        record.get("response_id")
    )

    for field in (
        "dataset_version",
        "scenario_id",
        "scenario_hash",
        "model",
        "evaluator",
        "timestamp",
        "model_input",
        "response",
        "collection_method",
    ):
        require_text(record.get(field), field)

    expected_response_hash = hashlib.sha256(
        record["response"].encode("utf-8")
    ).hexdigest()

    if record.get("response_hash") != expected_response_hash:
        raise ValueError(
            "Response integrity check failed"
        )

    if not isinstance(record.get("evaluation"), dict):
        raise ValueError("Invalid evaluation payload")

    expected_hash = calculate_evaluation_hash(
        record
    )

    if record.get("evaluation_hash") != expected_hash:
        raise ValueError(
            "Evaluation integrity check failed"
        )

    return True


def save_evaluation_record(
    record,
    directory=DEFAULT_EVALUATION_DIRECTORY,
):
    """Save an evaluation without overwriting records."""

    if not isinstance(record, dict):
        raise ValueError("Invalid evaluation record")

    stored = dict(record)

    if "evaluation_hash" not in stored:
        stored["evaluation_hash"] = (
            calculate_evaluation_hash(stored)
        )

    validate_evaluation_integrity(stored)

    serialized = json.dumps(
        stored,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    evaluation_id = stored["evaluation_id"]

    path = directory / f"{evaluation_id}.json"

    with path.open("x", encoding="utf-8") as file:
        file.write(serialized + "\n")

    return path


def load_evaluation_record(
    evaluation_id,
    directory=DEFAULT_EVALUATION_DIRECTORY,
):
    """Retrieve and verify a stored evaluation."""

    validate_evaluation_id(evaluation_id)

    path = Path(directory) / f"{evaluation_id}.json"

    with path.open(encoding="utf-8") as file:
        record = json.load(file)

    validate_evaluation_integrity(record)

    if record["evaluation_id"] != evaluation_id:
        raise ValueError("Evaluation ID mismatch")

    return record

def load_evaluation_records(
    directory=DEFAULT_EVALUATION_DIRECTORY,
):
    """Retrieve all stored evaluations in deterministic order."""

    directory = Path(directory)

    try:
        entries = list(directory.iterdir())
    except FileNotFoundError:
        return []

    records = []

    for path in sorted(
        entries,
        key=lambda entry: entry.name,
    ):
        if path.suffix != ".json":
            continue

        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"Invalid evaluation file: {path.name}"
            )

        record = load_evaluation_record(
            path.stem,
            directory=directory,
        )

        records.append(record)

    return records
