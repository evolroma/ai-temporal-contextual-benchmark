
"""Generate reports from integrity-checked manual evaluations."""

from copy import deepcopy

from benchmark.evaluation_storage import (
    DEFAULT_EVALUATION_DIRECTORY,
    load_evaluation_records,
)

from benchmark.evaluation_aggregation import (
    aggregate_model_evaluations,
)

from benchmark.manual_evaluator import require_text


def select_evaluation_records(
    records,
    dataset_version,
    model,
    collection_method=None,
    execution_settings=None,
):
    """Select evaluations from one experimental configuration."""

    require_text(dataset_version, "dataset_version")
    require_text(model, "model")

    if not isinstance(records, list):
        raise ValueError("Evaluations must be a list")

    if collection_method is not None:
        require_text(
            collection_method,
            "collection_method",
        )

    if (
        execution_settings is not None
        and not isinstance(execution_settings, dict)
    ):
        raise ValueError(
            "Execution settings must be an object"
        )

    selected = []

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid evaluation record")

        if record.get("dataset_version") != dataset_version:
            continue

        if record.get("model") != model:
            continue

        if (
            collection_method is not None
            and record.get("collection_method")
            != collection_method
        ):
            continue

        if (
            execution_settings is not None
            and record.get("execution_settings")
            != execution_settings
        ):
            continue

        selected.append(record)

    if not selected:
        raise ValueError(
            "No evaluations match the requested configuration"
        )

    reference = selected[0]

    for record in selected[1:]:
        for field in (
            "collection_method",
            "execution_settings",
        ):
            if record.get(field) != reference.get(field):
                raise ValueError(
                    "Multiple experimental configurations "
                    f"match the request: {field}"
                )

    return deepcopy(
        sorted(
            selected,
            key=lambda record: record["evaluation_id"],
        )
    )


def generate_model_report(
    dataset,
    model,
    directory=DEFAULT_EVALUATION_DIRECTORY,
    collection_method=None,
    execution_settings=None,
):
    """Generate a model report from stored evaluations."""

    if not isinstance(dataset, dict):
        raise ValueError("Invalid dataset")

    dataset_version = dataset.get("version")
    scenarios = dataset.get("scenarios")

    require_text(dataset_version, "dataset_version")
    require_text(model, "model")

    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError(
            "Scenarios must be a nonempty list"
        )

    records = load_evaluation_records(
        directory=directory,
    )

    selected = select_evaluation_records(
        records=records,
        dataset_version=dataset_version,
        model=model,
        collection_method=collection_method,
        execution_settings=execution_settings,
    )

    return aggregate_model_evaluations(
        records=selected,
        scenarios=scenarios,
        dataset_version=dataset_version,
    )
