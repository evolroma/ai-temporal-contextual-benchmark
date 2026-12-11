import json
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.scoring import (
    score_response,
    calculate_weighted_score,
)


def run_simulation(scenarios, dataset_version):
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise ValueError("Invalid or missing dataset version")

    results = []
    category_totals = defaultdict(list)

    for scenario in scenarios:
        model_input = build_model_input(scenario)

        # Synthetic judgments for development only.
        judgments = [1.0] * len(scenario["rubric"])

        score = score_response(
            scenario["rubric"],
            judgments,
        )

        category = scenario["category"]

        category_totals[category].append(
            score["percentage"]
        )

        results.append({
            "scenario_id": scenario["id"],
            "category": category,
            "difficulty": scenario["difficulty"],
            "model_input": model_input,
            "evaluation": score,
        })

    category_scores = {
        category: round(
            sum(scores) / len(scores), 2
        )
        for category, scores
        in category_totals.items()
    }

    return {
        "benchmark": "ATCRB",
        "dataset_version": dataset_version,
        "mode": "simulation",
        "model": None,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_scenarios": len(scenarios),
        "category_scores": category_scores,
        "weighted_score": calculate_weighted_score(
            category_scores
        ),
        "results": results,
    }


def save_report(report, path):
    output = Path(path)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return output


def main():
    dataset = load_dataset_with_metadata(
        "datasets/scenarios.json"
    )

    scenarios = dataset["scenarios"]

    report = run_simulation(
        scenarios,
        dataset["version"],
    )

    print("ATCRB Evaluation Framework")
    print("-" * 40)
    print("Mode: SIMULATION")
    print(f"Scenarios: {len(scenarios)}")

    print("\nIndividual results:")

    for result in report["results"]:
        score = result["evaluation"]["percentage"]
        print(f"  {result['scenario_id']}: {score}%")

    print("\nCategory scores:")

    for category, score in report[
        "category_scores"
    ].items():
        print(f"  {category}: {score}%")

    print(
        f"\nWeighted score: "
        f"{report['weighted_score']}%"
    )

    path = save_report(
        report,
        "results/simulation_report.json",
    )

    print(f"\nReport saved to: {path}")
    print("Simulation completed successfully.")


if __name__ == "__main__":
    main()
