
"""Semantic and contextual validation of evaluations."""

import hashlib
import json

from benchmark.evaluator import (
    validate_scenario,
    build_model_input,
)

from benchmark.evaluation_storage import (
    validate_evaluation_integrity,
)

from benchmark.manual_evaluator import (
    require_text,
    validate_judgments,
)


def validate_evaluation_context(
    record,
    scenario,
    dataset_version,
):
    """Verify evaluation attribution and context."""

    validate_evaluation_integrity(record)
    validate_scenario(scenario)
    require_text(dataset_version, "dataset version")

    if record["dataset_version"] != dataset_version:
        raise ValueError("Dataset version mismatch")

    if record["scenario_id"] != scenario["id"]:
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

    if record["scenario_hash"] != expected_hash:
        raise ValueError(
            "Scenario integrity check failed"
        )

    if record.get("category") != scenario["category"]:
        raise ValueError("Category mismatch")

    if record.get("difficulty") != scenario["difficulty"]:
        raise ValueError("Difficulty mismatch")

    if record["model_input"] != build_model_input(
        scenario
    ):
        raise ValueError(
            "Model input does not match benchmark prompt"
        )

    return True


def validate_evaluation_semantics(
    record,
    scenario,
    dataset_version,
):
    """Recalculate and verify stored rubric scores."""

    validate_evaluation_context(
        record,
        scenario,
        dataset_version,
    )

    evaluation = record["evaluation"]
    criteria = evaluation.get("criteria")

    if not isinstance(criteria, list):
        raise ValueError("Invalid evaluation criteria")

    judgments = []

    for criterion in criteria:
        if not isinstance(criterion, dict):
            raise ValueError("Invalid criterion object")

        judgments.append({
            "criterion_index": criterion.get(
                "criterion_index"
            ),
            "score": criterion.get("score"),
            "rationale": criterion.get("rationale"),
        })

    expected = validate_judgments(
        scenario["rubric"],
        judgments,
    )

    for field in (
        "earned_points",
        "possible_points",
        "percentage",
    ):
        actual = evaluation.get(field)

        if (
            type(actual) not in (int, float)
            or actual != expected[field]
        ):
            raise ValueError(
                f"Evaluation {field} mismatch"
            )

    if criteria != expected["criteria"]:
        raise ValueError(
            "Evaluation criteria mismatch"
        )

    return True
