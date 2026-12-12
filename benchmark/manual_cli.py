import argparse

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)


def get_scenario(dataset, scenario_id):
    """Retrieve a scenario by its unique identifier."""
    for scenario in dataset["scenarios"]:
        if scenario["id"] == scenario_id:
            return scenario

    raise ValueError(
        f"Unknown scenario ID: {scenario_id}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="ATCRB manual evaluation interface"
    )

    parser.add_argument(
        "--dataset",
        default="datasets/scenarios.json",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    prompt_parser = commands.add_parser(
        "prompt",
        help="Display a model-ready benchmark prompt",
    )

    prompt_parser.add_argument("scenario_id")

    args = parser.parse_args()

    try:
        dataset = load_dataset_with_metadata(
            args.dataset
        )

        if args.command == "prompt":
            scenario = get_scenario(
                dataset,
                args.scenario_id,
            )

            print(build_model_input(scenario))

    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
