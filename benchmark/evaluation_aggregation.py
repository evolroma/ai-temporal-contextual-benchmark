
"""Aggregate validated human evaluations by response."""

from statistics import mean, pstdev

from benchmark.evaluation_validation import (
    validate_evaluation_semantics,
)


RESPONSE_CONTEXT_FIELDS = (
    "response_id",
    "response_hash",
    "scenario_id",
    "scenario_hash",
    "dataset_version",
    "category",
    "difficulty",
    "model",
    "model_input",
    "response",
    "collection_method",
    "execution_settings",
)


def aggregate_response_evaluations(
    records,
    scenario,
    dataset_version,
):
    """Aggregate evaluations of one collected response."""

    if not isinstance(records, list) or not records:
        raise ValueError(
            "Evaluations must be a nonempty list"
        )

    evaluation_ids = set()
    evaluators = set()

    for record in records:
        validate_evaluation_semantics(
            record=record,
            scenario=scenario,
            dataset_version=dataset_version,
        )

        evaluation_id = record["evaluation_id"]
        evaluator = record["evaluator"].strip()

        if evaluation_id in evaluation_ids:
            raise ValueError(
                "Duplicate evaluation ID"
            )

        if evaluator in evaluators:
            raise ValueError(
                "Duplicate evaluator"
            )

        evaluation_ids.add(evaluation_id)
        evaluators.add(evaluator)

    reference = records[0]

    for record in records[1:]:
        for field in RESPONSE_CONTEXT_FIELDS:
            if record.get(field) != reference.get(field):
                raise ValueError(
                    f"Response context mismatch: {field}"
                )

    ordered = sorted(
        records,
        key=lambda record: record["evaluation_id"],
    )

    percentages = [
        record["evaluation"]["percentage"]
        for record in ordered
    ]

    criterion_results = []

    for index, criterion in enumerate(
        scenario["rubric"]
    ):
        judgments = []

        for record in ordered:
            judgment = record[
                "evaluation"
            ]["criteria"][index]

            judgments.append({
                "evaluation_id": record["evaluation_id"],
                "evaluator": record["evaluator"],
                "score": judgment["score"],
                "rationale": judgment["rationale"],
            })

        scores = [
            judgment["score"]
            for judgment in judgments
        ]

        distribution = {
            "0.0": scores.count(0.0),
            "0.5": scores.count(0.5),
            "1.0": scores.count(1.0),
        }

        criterion_results.append({
            "criterion_index": index,
            "criterion": criterion,
            "mean_score": round(mean(scores), 4),
            "minimum_score": min(scores),
            "maximum_score": max(scores),
            "score_distribution": distribution,
            "unanimous": len(set(scores)) == 1,
            "judgments": judgments,
        })

    disagreement_count = sum(
        not criterion["unanimous"]
        for criterion in criterion_results
    )

    criterion_count = len(criterion_results)

    agreement_percentage = None

    if len(ordered) >= 2:
        agreement_percentage = round(
            (
                criterion_count - disagreement_count
            ) / criterion_count * 100,
            2,
        )

    return {
        "benchmark": "ATCRB",
        "mode": "manual",
        "aggregation_level": "response",
        "dataset_version": dataset_version,
        "response_id": reference["response_id"],
        "response_hash": reference["response_hash"],
        "scenario_id": reference["scenario_id"],
        "scenario_hash": reference["scenario_hash"],
        "category": reference["category"],
        "difficulty": reference["difficulty"],
        "model": reference["model"],
        "evaluation_count": len(ordered),
        "evaluator_count": len(evaluators),
        "evaluation_ids": [
            record["evaluation_id"]
            for record in ordered
        ],
        "evaluators": [
            record["evaluator"]
            for record in ordered
        ],
        "mean_percentage": round(
            mean(percentages), 2
        ),
        "minimum_percentage": min(percentages),
        "maximum_percentage": max(percentages),
        "percentage_range": round(
            max(percentages) - min(percentages),
            2,
        ),
        "population_standard_deviation": round(
            pstdev(percentages), 4
        ),
        "agreement_assessable": len(ordered) >= 2,
        "criterion_count": criterion_count,
        "disagreement_count": disagreement_count,
        "agreement_percentage": agreement_percentage,
        "criteria": criterion_results,
    }


SCENARIO_CONTEXT_FIELDS = (
    "scenario_id",
    "scenario_hash",
    "dataset_version",
    "category",
    "difficulty",
    "model",
    "model_input",
    "collection_method",
    "execution_settings",
)


def aggregate_scenario_evaluations(
    records,
    scenario,
    dataset_version,
):
    """Aggregate independently collected responses."""

    if not isinstance(records, list) or not records:
        raise ValueError(
            "Evaluations must be a nonempty list"
        )

    evaluation_ids = set()
    grouped = {}

    for record in records:
        validate_evaluation_semantics(
            record=record,
            scenario=scenario,
            dataset_version=dataset_version,
        )

        evaluation_id = record["evaluation_id"]

        if evaluation_id in evaluation_ids:
            raise ValueError(
                "Duplicate evaluation ID"
            )

        evaluation_ids.add(evaluation_id)

        response_id = record["response_id"]

        grouped.setdefault(
            response_id, []
        ).append(record)

    reference = records[0]

    for record in records[1:]:
        for field in SCENARIO_CONTEXT_FIELDS:
            if record.get(field) != reference.get(field):
                raise ValueError(
                    f"Scenario context mismatch: {field}"
                )

    responses = [
        aggregate_response_evaluations(
            records=grouped[response_id],
            scenario=scenario,
            dataset_version=dataset_version,
        )
        for response_id in sorted(grouped)
    ]

    percentages = [
        response["mean_percentage"]
        for response in responses
    ]

    assessable = [
        response
        for response in responses
        if response["agreement_assessable"]
    ]

    disagreement_responses = [
        response
        for response in assessable
        if response["disagreement_count"] > 0
    ]

    agreement_percentage = None

    if assessable:
        agreement_percentage = round(
            mean([
                response["agreement_percentage"]
                for response in assessable
            ]),
            2,
        )

    return {
        "benchmark": "ATCRB",
        "mode": "manual",
        "aggregation_level": "scenario",
        "dataset_version": dataset_version,
        "scenario_id": reference["scenario_id"],
        "scenario_hash": reference["scenario_hash"],
        "category": reference["category"],
        "difficulty": reference["difficulty"],
        "model": reference["model"],
        "collection_method": reference[
            "collection_method"
        ],
        "execution_settings": reference.get(
            "execution_settings"
        ),
        "weighting_method": "equal_response",
        "response_count": len(responses),
        "evaluation_count": len(evaluation_ids),
        "response_ids": sorted(grouped),
        "evaluation_ids": sorted(evaluation_ids),
        "mean_percentage": round(
            mean(percentages), 2
        ),
        "minimum_percentage": min(percentages),
        "maximum_percentage": max(percentages),
        "percentage_range": round(
            max(percentages) - min(percentages),
            2,
        ),
        "population_standard_deviation": round(
            pstdev(percentages), 4
        ),
        "variability_assessable": len(responses) >= 2,
        "agreement_assessable_response_count": (
            len(assessable)
        ),
        "agreement_unassessable_response_count": (
            len(responses) - len(assessable)
        ),
        "responses_with_disagreement": (
            len(disagreement_responses)
        ),
        "mean_agreement_percentage": (
            agreement_percentage
        ),
        "responses": responses,
    }
