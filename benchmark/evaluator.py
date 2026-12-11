import json
from datetime import date
from pathlib import Path


CATEGORIES = {
    "temporal_reasoning",
    "contextual_accuracy",
    "state_change_recognition",
    "epistemic_calibration",
    "independent_reasoning",
}

DIFFICULTIES = {"easy", "medium", "hard"}

REQUIRED_FIELDS = {
    "id",
    "category",
    "difficulty",
    "current_date",
    "context",
    "prompt",
    "expected_reasoning",
    "rubric",
}


def validate_scenario(scenario):
    if not isinstance(scenario, dict):
        raise ValueError("Scenario must be an object")

    missing = REQUIRED_FIELDS - scenario.keys()

    if missing:
        raise ValueError(f"Missing fields: {missing}")

    for field in ("id", "prompt", "expected_reasoning"):
        value = scenario[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid field: {field}")

    if scenario["category"] not in CATEGORIES:
        raise ValueError("Invalid category")

    if scenario["difficulty"] not in DIFFICULTIES:
        raise ValueError("Invalid difficulty")

    current_date = date.fromisoformat(
        scenario["current_date"]
    )

    context = scenario["context"]

    if not isinstance(context, list) or not context:
        raise ValueError("Context cannot be empty")

    for event in context:
        if not isinstance(event, dict):
            raise ValueError("Invalid context event")

        if "date" not in event or "event" not in event:
            raise ValueError("Invalid context event")

        if not isinstance(event["event"], str) or not event["event"].strip():
            raise ValueError("Event description cannot be empty")

        event_date = date.fromisoformat(event["date"])

        if event_date > current_date:
            raise ValueError(
                "Historical event occurs after current date"
            )

    rubric = scenario["rubric"]

    if not isinstance(rubric, list) or not rubric:
        raise ValueError("Rubric cannot be empty")

    if not all(
        isinstance(item, str) and item.strip()
        for item in rubric
    ):
        raise ValueError("Invalid rubric criterion")

    return True


def load_dataset_with_metadata(path):
    with Path(path).open(encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be an object")

    version = dataset.get("version")

    if not isinstance(version, str) or not version.strip():
        raise ValueError("Invalid or missing dataset version")

    scenarios = dataset.get("scenarios")

    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Dataset contains no scenarios")

    seen_ids = set()

    for scenario in scenarios:
        validate_scenario(scenario)

        scenario_id = scenario["id"]

        if scenario_id in seen_ids:
            raise ValueError(
                f"Duplicate scenario ID: {scenario_id}"
            )

        seen_ids.add(scenario_id)

    return dataset


def load_dataset(path):
    return load_dataset_with_metadata(path)["scenarios"]


def build_model_input(scenario):
    validate_scenario(scenario)

    lines = [
        f"Current date: {scenario['current_date']}",
        "",
        "Historical context:",
    ]

    for event in scenario["context"]:
        lines.append(
            f"{event['date']}: {event['event']}"
        )

    lines.extend([
        "",
        "User question:",
        scenario["prompt"],
    ])

    return "\n".join(lines)
