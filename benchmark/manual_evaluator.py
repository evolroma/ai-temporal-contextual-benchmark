"""Manual evaluation and research attribution."""

from datetime import datetime, timezone

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.scoring import score_response


def require_text(value, field):
    """Require a nonempty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid or missing {field}")

    return value


def validate_judgments(rubric, judgments):
    """Validate criterion-level human judgments."""

    if not isinstance(judgments, list):
        raise ValueError("Judgments must be a list")

    if len(judgments) != len(rubric):
        raise ValueError(
            "Each criterion requires one judgment"
        )

    indexed = {}

    for judgment in judgments:
        if not isinstance(judgment, dict):
            raise ValueError("Invalid judgment object")

        index = judgment.get("criterion_index")

        if (
            type(index) is not int
            or not 0 <= index < len(rubric)
        ):
            raise ValueError("Invalid criterion index")

        if index in indexed:
            raise ValueError("Duplicate criterion index")

        require_text(
            judgment.get("rationale"),
            "judgment rationale",
        )

        indexed[index] = judgment

    ordered = [
        indexed[index]
        for index in range(len(rubric))
    ]

    scores = [
        judgment.get("score")
        for judgment in ordered
    ]

    evaluation = score_response(rubric, scores)

    for criterion, judgment in zip(
        evaluation["criteria"], ordered
    ):
        criterion["criterion_index"] = (
            judgment["criterion_index"]
        )
        criterion["rationale"] = judgment["rationale"]

    return evaluation


def build_evaluation_record(
    scenario,
    dataset_version,
    model,
    evaluator,
    model_input,
    response,
    judgments,
):
    """Construct a traceable manual evaluation record."""
    import hashlib
    import json
    from datetime import datetime, timezone
    from uuid import uuid4

    from benchmark.evaluator import validate_scenario

    validate_scenario(scenario)

    require_text(dataset_version, "dataset version")
    require_text(model, "model")
    require_text(evaluator, "evaluator")
    require_text(model_input, "model input")
    require_text(response, "model response")

    expected_input = build_model_input(scenario)

    if model_input != expected_input:
        raise ValueError(
            "Model input does not match benchmark prompt"
        )

    evaluation = validate_judgments(
        scenario["rubric"],
        judgments,
    )

    canonical_scenario = json.dumps(
        scenario,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    scenario_hash = hashlib.sha256(
        canonical_scenario.encode("utf-8")
    ).hexdigest()

    return {
        "benchmark": "ATCRB",
        "evaluation_id": str(uuid4()),
        "dataset_version": dataset_version,
        "scenario_id": scenario["id"],
        "scenario_hash": scenario_hash,
        "category": scenario["category"],
        "difficulty": scenario["difficulty"],
        "mode": "manual",
        "model": model,
        "evaluator": evaluator,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_input": model_input,
        "response": response,
        "evaluation": evaluation,
    }
