
"""Aggregate validated human evaluations by response."""

from copy import deepcopy
from statistics import mean, pstdev

from benchmark.evaluator import (
    CATEGORIES,
    validate_scenario,
)

from benchmark.manual_evaluator import require_text

from benchmark.evaluation_validation import (
    validate_evaluation_semantics,
)

from benchmark.scoring import (
    CATEGORY_WEIGHTS,
    calculate_weighted_score,
)

from benchmark.scoring import (
    CATEGORY_WEIGHTS,
    calculate_weighted_score,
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
def aggregate_category_evaluations(
    records,
    scenarios,
    dataset_version,
    category,
):
    """Aggregate evaluated scenarios within one category."""

    require_text(dataset_version, "dataset_version")

    if category not in CATEGORIES:
        raise ValueError("Invalid category")

    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Scenarios must be a nonempty list")

    if not isinstance(records, list):
        raise ValueError("Evaluations must be a list")

    scenario_map = {}
    seen_scenario_ids = set()

    for scenario in scenarios:
        validate_scenario(scenario)

        scenario_id = scenario["id"]

        if scenario_id in seen_scenario_ids:
            raise ValueError("Duplicate scenario ID")

        seen_scenario_ids.add(scenario_id)

        if scenario["category"] == category:
            scenario_map[scenario_id] = scenario

    if not scenario_map:
        raise ValueError("Category contains no scenarios")

    grouped = {}
    evaluation_ids = set()
    response_scenarios = {}
    reference = None

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid evaluation record")

        scenario_id = record.get("scenario_id")

        if scenario_id not in scenario_map:
            raise ValueError(
                "Evaluation does not belong to category"
            )

        validate_evaluation_semantics(
            record=record,
            scenario=scenario_map[scenario_id],
            dataset_version=dataset_version,
        )

        evaluation_id = record["evaluation_id"]
        response_id = record["response_id"]

        if evaluation_id in evaluation_ids:
            raise ValueError("Duplicate evaluation ID")

        evaluation_ids.add(evaluation_id)

        if response_id in response_scenarios:
            if response_scenarios[response_id] != scenario_id:
                raise ValueError(
                    "Response ID shared across scenarios"
                )

        response_scenarios[response_id] = scenario_id

        if reference is None:
            reference = record
        else:
            for field in (
                "model",
                "collection_method",
                "execution_settings",
            ):
                if record.get(field) != reference.get(field):
                    raise ValueError(
                        f"Category context mismatch: {field}"
                    )

        grouped.setdefault(scenario_id, []).append(record)

    scenario_results = [
        aggregate_scenario_evaluations(
            records=grouped[scenario_id],
            scenario=scenario_map[scenario_id],
            dataset_version=dataset_version,
        )
        for scenario_id in sorted(grouped)
    ]

    expected_ids = sorted(scenario_map)
    evaluated_ids = sorted(grouped)

    missing_ids = sorted(
        set(expected_ids) - set(evaluated_ids)
    )

    percentages = [
        result["mean_percentage"]
        for result in scenario_results
    ]

    expected_count = len(expected_ids)
    evaluated_count = len(evaluated_ids)

    return {
        "benchmark": "ATCRB",
        "mode": "manual",
        "aggregation_level": "category",
        "dataset_version": dataset_version,
        "category": category,
        "model": (
            reference["model"]
            if reference is not None else None
        ),
        "collection_method": (
            reference["collection_method"]
            if reference is not None else None
        ),
        "execution_settings": (
            deepcopy(reference.get("execution_settings"))
            if reference is not None else None
        ),
        "weighting_method": "equal_scenario",
        "expected_scenario_count": expected_count,
        "evaluated_scenario_count": evaluated_count,
        "missing_scenario_count": len(missing_ids),
        "expected_scenario_ids": expected_ids,
        "evaluated_scenario_ids": evaluated_ids,
        "missing_scenario_ids": missing_ids,
        "coverage_percentage": round(
            evaluated_count / expected_count * 100,
            2,
        ),
        "coverage_complete": not missing_ids,
        "response_count": sum(
            result["response_count"]
            for result in scenario_results
        ),
        "evaluation_count": len(evaluation_ids),
        "evaluation_ids": sorted(evaluation_ids),
        "mean_percentage": (
            round(mean(percentages), 2)
            if percentages else None
        ),
        "minimum_percentage": (
            min(percentages)
            if percentages else None
        ),
        "maximum_percentage": (
            max(percentages)
            if percentages else None
        ),
        "percentage_range": (
            round(max(percentages) - min(percentages), 2)
            if percentages else None
        ),
        "population_standard_deviation": (
            round(pstdev(percentages), 4)
            if percentages else None
        ),
        "variability_assessable": evaluated_count >= 2,
        "agreement_assessable_response_count": sum(
            result["agreement_assessable_response_count"]
            for result in scenario_results
        ),
        "agreement_unassessable_response_count": sum(
            result["agreement_unassessable_response_count"]
            for result in scenario_results
        ),
        "responses_with_disagreement": sum(
            result["responses_with_disagreement"]
            for result in scenario_results
        ),
        "scenarios": scenario_results,
    }

def aggregate_model_evaluations(
    records,
    scenarios,
    dataset_version,
):
    """Aggregate model performance across all categories."""

    require_text(dataset_version, "dataset_version")

    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError(
            "Scenarios must be a nonempty list"
        )

    if not isinstance(records, list) or not records:
        raise ValueError(
            "Evaluations must be a nonempty list"
        )

    scenario_map = {}

    for scenario in scenarios:
        validate_scenario(scenario)

        scenario_id = scenario["id"]

        if scenario_id in scenario_map:
            raise ValueError("Duplicate scenario ID")

        scenario_map[scenario_id] = scenario

    dataset_categories = {
        scenario["category"]
        for scenario in scenarios
    }

    if dataset_categories != set(CATEGORY_WEIGHTS):
        raise ValueError(
            "Dataset must represent all five categories"
        )

    grouped = {
        category: []
        for category in CATEGORY_WEIGHTS
    }

    evaluation_ids = set()
    response_scenarios = {}
    reference = None

    for record in records:
        if not isinstance(record, dict):
            raise ValueError(
                "Invalid evaluation record"
            )

        scenario_id = record.get("scenario_id")

        if (
            not isinstance(scenario_id, str)
            or scenario_id not in scenario_map
        ):
            raise ValueError(
                "Evaluation references unknown scenario"
            )

        scenario = scenario_map[scenario_id]

        validate_evaluation_semantics(
            record=record,
            scenario=scenario,
            dataset_version=dataset_version,
        )

        evaluation_id = record["evaluation_id"]
        response_id = record["response_id"]

        if evaluation_id in evaluation_ids:
            raise ValueError(
                "Duplicate evaluation ID"
            )

        evaluation_ids.add(evaluation_id)

        if response_id in response_scenarios:
            if (
                response_scenarios[response_id]
                != scenario_id
            ):
                raise ValueError(
                    "Response ID shared across scenarios"
                )

        response_scenarios[response_id] = scenario_id

        if reference is None:
            reference = record
        else:
            for field in (
                "model",
                "collection_method",
                "execution_settings",
            ):
                if (
                    record.get(field)
                    != reference.get(field)
                ):
                    raise ValueError(
                        f"Model context mismatch: {field}"
                    )

        grouped[scenario["category"]].append(record)

    category_results = [
        aggregate_category_evaluations(
            records=grouped[category],
            scenarios=scenarios,
            dataset_version=dataset_version,
            category=category,
        )
        for category in sorted(CATEGORY_WEIGHTS)
    ]

    expected_ids = sorted(scenario_map)

    evaluated_ids = sorted(
        set(response_scenarios.values())
    )

    missing_ids = sorted(
        set(expected_ids) - set(evaluated_ids)
    )

    expected_count = len(expected_ids)
    evaluated_count = len(evaluated_ids)

    coverage_complete = not missing_ids

    category_scores = {
        result["category"]: result["mean_percentage"]
        for result in category_results
    }

    represented_categories = sorted(
        result["category"]
        for result in category_results
        if result["evaluated_scenario_count"] > 0
    )

    complete_categories = sorted(
        result["category"]
        for result in category_results
        if result["coverage_complete"]
    )

    missing_categories = sorted(
        set(CATEGORY_WEIGHTS)
        - set(represented_categories)
    )

    incomplete_categories = sorted(
        set(CATEGORY_WEIGHTS)
        - set(complete_categories)
    )

    weighted_score = None

    if coverage_complete:
        weighted_score = calculate_weighted_score(
            category_scores
        )

    return {
        "benchmark": "ATCRB",
        "mode": "manual",
        "aggregation_level": "model",
        "dataset_version": dataset_version,
        "model": reference["model"],
        "collection_method": reference[
            "collection_method"
        ],
        "execution_settings": deepcopy(
            reference.get("execution_settings")
        ),
        "weighting_method": "weighted_category",
        "category_weights": dict(CATEGORY_WEIGHTS),
        "category_scores": category_scores,
        "weighted_score": weighted_score,
        "score_status": (
            "complete"
            if coverage_complete
            else "incomplete_coverage"
        ),
        "expected_category_count": len(
            CATEGORY_WEIGHTS
        ),
        "represented_category_count": len(
            represented_categories
        ),
        "complete_category_count": len(
            complete_categories
        ),
        "represented_categories": (
            represented_categories
        ),
        "complete_categories": complete_categories,
        "missing_categories": missing_categories,
        "incomplete_categories": (
            incomplete_categories
        ),
        "expected_scenario_count": expected_count,
        "evaluated_scenario_count": evaluated_count,
        "missing_scenario_count": len(missing_ids),
        "expected_scenario_ids": expected_ids,
        "evaluated_scenario_ids": evaluated_ids,
        "missing_scenario_ids": missing_ids,
        "coverage_percentage": round(
            evaluated_count / expected_count * 100,
            2,
        ),
        "coverage_complete": coverage_complete,
        "response_count": len(response_scenarios),
        "response_ids": sorted(response_scenarios),
        "evaluation_count": len(evaluation_ids),
        "evaluation_ids": sorted(evaluation_ids),
        "agreement_assessable_response_count": sum(
            result["agreement_assessable_response_count"]
            for result in category_results
        ),
        "agreement_unassessable_response_count": sum(
            result["agreement_unassessable_response_count"]
            for result in category_results
        ),
        "responses_with_disagreement": sum(
            result["responses_with_disagreement"]
            for result in category_results
        ),
        "categories": category_results,
    }
