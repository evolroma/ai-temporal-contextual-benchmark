CATEGORY_WEIGHTS = {
    "temporal_reasoning": 0.25,
    "contextual_accuracy": 0.25,
    "state_change_recognition": 0.20,
    "epistemic_calibration": 0.15,
    "independent_reasoning": 0.15,
}

VALID_SCORES = {0.0, 0.5, 1.0}


def score_response(rubric, judgments):
    if not rubric:
        raise ValueError("Rubric cannot be empty")

    if len(rubric) != len(judgments):
        raise ValueError(
            "Each rubric criterion requires one judgment"
        )

    for score in judgments:
        if (
            type(score) not in (int, float)
            or score not in VALID_SCORES
        ):
            raise ValueError(
                f"Invalid judgment: {score}"
            )

    earned = sum(judgments)
    possible = len(rubric)

    return {
        "earned_points": earned,
        "possible_points": possible,
        "percentage": round(
            earned / possible * 100, 2
        ),
        "criteria": [
            {
                "criterion": criterion,
                "score": score,
            }
            for criterion, score
            in zip(rubric, judgments)
        ],
    }


def calculate_weighted_score(category_scores):
    if set(category_scores) != set(CATEGORY_WEIGHTS):
        raise ValueError(
            "All five categories must be represented"
        )

    for score in category_scores.values():
        if (
            type(score) not in (int, float)
            or not 0 <= score <= 100
        ):
            raise ValueError("Invalid category score")

    return round(
        sum(
            category_scores[category] * weight
            for category, weight
            in CATEGORY_WEIGHTS.items()
        ),
        2,
    )
