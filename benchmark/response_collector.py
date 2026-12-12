import hashlib
import json

from datetime import datetime, timezone
from uuid import uuid4

from benchmark.evaluator import (
    validate_scenario,
    build_model_input,
)

from benchmark.manual_evaluator import require_text


def build_response_record(
    scenario,
    dataset_version,
    model,
    model_input,
    response,
    collection_method,
    execution_settings=None,
):
    """Construct a traceable, unscored response record."""

    validate_scenario(scenario)

    require_text(dataset_version, "dataset version")
    require_text(model, "model")
    require_text(model_input, "model input")
    require_text(response, "model response")
    require_text(collection_method, "collection method")

    if model_input != build_model_input(scenario):
        raise ValueError(
            "Model input does not match benchmark prompt"
        )

    if execution_settings is not None:
        if not isinstance(execution_settings, dict):
            raise ValueError(
                "Execution settings must be an object"
            )

        execution_settings = json.loads(
            json.dumps(
                execution_settings,
                allow_nan=False,
            )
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

    response_hash = hashlib.sha256(
        response.encode("utf-8")
    ).hexdigest()

    return {
        "benchmark": "ATCRB",
        "record_type": "model_response",
        "response_id": str(uuid4()),
        "dataset_version": dataset_version,
        "scenario_id": scenario["id"],
        "scenario_hash": scenario_hash,
        "model": model,
        "collection_method": collection_method,
        "execution_settings": execution_settings,
        "record_created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_input": model_input,
        "response": response,
        "response_hash": response_hash,
    }
