import hashlib
import json

from pathlib import Path
from uuid import UUID


DEFAULT_RESPONSE_DIRECTORY = Path(
    "results/responses"
)


def validate_response_id(response_id):
    """Require a canonical UUID identifier."""

    if not isinstance(response_id, str):
        raise ValueError("Invalid response ID")

    try:
        parsed = UUID(response_id)
    except ValueError:
        raise ValueError("Invalid response ID") from None

    if str(parsed) != response_id:
        raise ValueError("Invalid response ID")

    return response_id


def validate_response_integrity(record):
    """Verify the stored response content."""

    if not isinstance(record, dict):
        raise ValueError("Invalid response record")

    if record.get("benchmark") != "ATCRB":
        raise ValueError("Invalid benchmark attribution")

    if record.get("record_type") != "model_response":
        raise ValueError("Invalid record type")

    validate_response_id(record.get("response_id"))

    response = record.get("response")

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Invalid stored response")

    expected_hash = hashlib.sha256(
        response.encode("utf-8")
    ).hexdigest()

    if record.get("response_hash") != expected_hash:
        raise ValueError("Response integrity check failed")

    return True


def save_response_record(
    record,
    directory=DEFAULT_RESPONSE_DIRECTORY,
):
    """Save a response without overwriting an existing record."""

    validate_response_integrity(record)

    response_id = record["response_id"]

    serialized = json.dumps(
        record,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / f"{response_id}.json"

    with path.open("x", encoding="utf-8") as file:
        file.write(serialized + "\n")

    return path


def load_response_record(
    response_id,
    directory=DEFAULT_RESPONSE_DIRECTORY,
):
    """Retrieve and verify a previously stored response."""

    validate_response_id(response_id)

    path = Path(directory) / f"{response_id}.json"

    with path.open(encoding="utf-8") as file:
        record = json.load(file)

    validate_response_integrity(record)

    if record["response_id"] != response_id:
        raise ValueError("Response ID mismatch")

    return record
