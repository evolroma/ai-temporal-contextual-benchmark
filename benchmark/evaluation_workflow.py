"""Integrate stored responses with manual evaluations."""

import hashlib
import json

from benchmark.evaluator import validate_scenario
from benchmark.manual_evaluator import (
    build_evaluation_record,
    require_text,
)
from benchmark.response_storage import (
    load_response_record,
    validate_response_integrity,
)


def validate_response_context(
    scenario,
    dataset_version,
    response_record,
):
    """Validate response integrity and scenario attribution."""

    validate_scenario(scenario)
    validate_response_integrity(response_record)
    require_text(dataset_version, "dataset version")

    if response_record.get("dataset_version") != dataset_version:
        raise ValueError("Dataset version mismatch")

    if response_record.get("scenario_id") != scenario["id"]:
        raise ValueError("Scenario ID mismatch")

    canonical_scenario = json.dumps(
        scenario,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    expected_hash = hashlib.sha256(
        canonical_scenario.encode("utf-8")
    ).hexdigest()

    if response_record.get("scenario_hash") != expected_hash:
        raise ValueError("Scenario integrity check failed")

    require_text(
        response_record.get("collection_method"),
        "collection method",
    )

    return True


def evaluate_response_record(
    scenario,
    dataset_version,
    response_record,
    evaluator,
    judgments,
):
    """Evaluate a collected response with provenance checks."""

    validate_response_context(
        scenario=scenario,
        dataset_version=dataset_version,
        response_record=response_record,
    )

    evaluation = build_evaluation_record(
        scenario=scenario,
        dataset_version=dataset_version,
        model=response_record.get("model"),
        evaluator=evaluator,
        model_input=response_record.get("model_input"),
        response=response_record["response"],
        judgments=judgments,
    )

    evaluation["response_id"] = response_record["response_id"]
    evaluation["response_hash"] = response_record["response_hash"]
    evaluation["collection_method"] = response_record["collection_method"]
    evaluation["execution_settings"] = response_record.get(
        "execution_settings"
    )

    return evaluation


def evaluate_stored_response(
    scenario,
    dataset_version,
    response_id,
    evaluator,
    judgments,
    directory=None,
):
    """Load, verify and evaluate a stored model response."""

    if directory is None:
        response_record = load_response_record(response_id)
    else:
        response_record = load_response_record(
            response_id,
            directory=directory,
        )

    return evaluate_response_record(
        scenario=scenario,
        dataset_version=dataset_version,
        response_record=response_record,
        evaluator=evaluator,
        judgments=judgments,
    )
