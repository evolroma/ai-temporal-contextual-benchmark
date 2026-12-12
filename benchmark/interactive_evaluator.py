"""Interactive collection of human rubric judgments."""

from benchmark.evaluator import validate_scenario

from benchmark.scoring import VALID_SCORES

from benchmark.manual_evaluator import require_text


def read_score(input_fn, output_fn):
    """Request a valid rubric score."""

    while True:
        value = input_fn(
            "Enter score (0, 0.5, 1 or q to cancel): "
        ).strip()

        if value.lower() == "q":
            return None

        try:
            score = float(value)
        except ValueError:
            output_fn(
                "Invalid score. Enter 0, 0.5 or 1."
            )
            continue

        if score not in VALID_SCORES:
            output_fn(
                "Invalid score. Enter 0, 0.5 or 1."
            )
            continue

        return score


def read_rationale(input_fn, output_fn):
    """Request a nonempty written rationale."""

    while True:
        rationale = input_fn(
            "Enter rationale (or q to cancel): "
        ).strip()

        if rationale.lower() == "q":
            return None

        if not rationale:
            output_fn(
                "A written rationale is required."
            )
            continue

        return rationale


def confirm_evaluation(input_fn, output_fn):
    """Request explicit confirmation."""

    while True:
        answer = input_fn(
            "Confirm evaluation? (y/n): "
        ).strip().lower()

        if answer in ("y", "yes"):
            return True

        if answer in ("n", "no", "q"):
            return False

        output_fn("Please enter y or n.")


def display_text(value, output_fn):
    """Display text without executing terminal controls."""

    safe_text = "".join(
        character
        if character.isprintable()
        or character in ("\n", "\t")
        else repr(character)[1:-1]
        for character in value
    )

    output_fn(safe_text)


def collect_interactive_judgments(
    scenario,
    model_input,
    response,
    evaluator,
    input_fn=input,
    output_fn=print,
):
    """Collect confirmed judgments or return None."""

    validate_scenario(scenario)

    require_text(model_input, "model input")
    require_text(response, "response")
    require_text(evaluator, "evaluator")

    rubric = scenario["rubric"]

    judgments = []

    try:
        output_fn("")
        output_fn("ATCRB Interactive Evaluation")
        output_fn("=" * 50)

        display_text(
            f"Scenario: {scenario['id']}",
            output_fn,
        )

        display_text(
            f"Evaluator: {evaluator}",
            output_fn,
        )

        output_fn("")
        output_fn("Original model input:")
        display_text(model_input, output_fn)

        output_fn("")
        output_fn("Original model response:")
        display_text(response, output_fn)

        output_fn("")
        output_fn("Scoring guidance:")
        output_fn("0.0 - Not satisfied")
        output_fn("0.5 - Partially satisfied")
        output_fn("1.0 - Fully satisfied")

        for index, criterion in enumerate(rubric):
            output_fn("")
            output_fn("-" * 50)

            output_fn(
                f"Criterion {index + 1} of {len(rubric)}"
            )

            display_text(criterion, output_fn)

            score = read_score(
                input_fn,
                output_fn,
            )

            if score is None:
                output_fn("Evaluation cancelled.")
                return None

            rationale = read_rationale(
                input_fn,
                output_fn,
            )

            if rationale is None:
                output_fn("Evaluation cancelled.")
                return None

            judgments.append({
                "criterion_index": index,
                "score": score,
                "rationale": rationale,
            })

        output_fn("")
        output_fn("Judgment summary")
        output_fn("=" * 50)

        for judgment in judgments:
            index = judgment["criterion_index"]

            display_text(
                f"Criterion {index + 1}: {rubric[index]}",
                output_fn,
            )

            output_fn(
                f"Score: {judgment['score']}"
            )

            display_text(
                f"Rationale: {judgment['rationale']}",
                output_fn,
            )

            output_fn("")

        if not confirm_evaluation(
            input_fn,
            output_fn,
        ):
            output_fn("Evaluation cancelled.")
            return None

        output_fn("Judgments confirmed.")

        return judgments

    except (KeyboardInterrupt, EOFError):
        output_fn("")
        output_fn("Evaluation cancelled.")
        return None
