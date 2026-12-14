"""Command-line interface for manual benchmark operations."""

import argparse
import json
import sys

from pathlib import Path

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.response_collector import (
    build_response_record,
)

from benchmark.response_storage import (
    DEFAULT_RESPONSE_DIRECTORY,
    save_response_record,
    load_response_record,
)


from benchmark.evaluation_workflow import (
    evaluate_stored_response,
    evaluate_response_record,
    validate_response_context,
)

from benchmark.evaluation_storage import (
    DEFAULT_EVALUATION_DIRECTORY,
    save_evaluation_record,
)


from benchmark.interactive_evaluator import (
    collect_interactive_judgments,
)

from benchmark.manual_evaluator import require_text

from benchmark.evaluation_reporting import (
    generate_model_report,
)

def get_scenario(dataset, scenario_id):
    """Retrieve a scenario by its unique identifier."""

    for scenario in dataset["scenarios"]:
        if scenario["id"] == scenario_id:
            return scenario

    raise ValueError(
        f"Unknown scenario ID: {scenario_id}"
    )


def collect_response(args, dataset, scenario):
    """Collect and store an unscored model response."""

    response = Path(
        args.response_file
    ).read_bytes().decode("utf-8")

    execution_settings = None

    if args.execution_settings_file is not None:
        with Path(
            args.execution_settings_file
        ).open(encoding="utf-8") as file:
            execution_settings = json.load(file)

        if not isinstance(execution_settings, dict):
            raise ValueError(
                "Execution settings must be an object"
            )

    record = build_response_record(
        scenario=scenario,
        dataset_version=dataset["version"],
        model=args.model,
        model_input=build_model_input(scenario),
        response=response,
        collection_method=args.collection_method,
        execution_settings=execution_settings,
    )

    path = save_response_record(
        record,
        directory=args.response_directory,
    )

    return {
        "response_id": record["response_id"],
        "path": str(path),
    }


def evaluate_response(args, dataset, scenario):
    """Evaluate and preserve a collected model response."""

    with Path(
        args.judgments_file
    ).open(encoding="utf-8") as file:
        judgments = json.load(file)

    record = evaluate_stored_response(
        scenario=scenario,
        dataset_version=dataset["version"],
        response_id=args.response_id,
        evaluator=args.evaluator,
        judgments=judgments,
        directory=args.response_directory,
    )

    path = save_evaluation_record(
        record,
        directory=args.evaluation_directory,
    )

    return {
        "evaluation_id": record["evaluation_id"],
        "response_id": record["response_id"],
        "percentage": record["evaluation"]["percentage"],
        "path": str(path),
    }


def evaluate_interactively(args, dataset, scenario):
    """Collect human judgments and preserve an evaluation."""

    response_record = load_response_record(
        args.response_id,
        directory=args.response_directory,
    )

    validate_response_context(
        scenario=scenario,
        dataset_version=dataset["version"],
        response_record=response_record,
    )

    require_text(args.evaluator, "evaluator")
    require_text(response_record.get("model"), "model")

    if response_record.get("model_input") != build_model_input(
        scenario
    ):
        raise ValueError(
            "Model input does not match benchmark prompt"
        )

    def terminal_input(prompt):
        print(prompt, end="", file=sys.stderr, flush=True)
        return input()

    def terminal_output(message):
        print(message, file=sys.stderr)

    judgments = collect_interactive_judgments(
        scenario=scenario,
        model_input=response_record["model_input"],
        response=response_record["response"],
        evaluator=args.evaluator,
        input_fn=terminal_input,
        output_fn=terminal_output,
    )

    if judgments is None:
        return None

    record = evaluate_response_record(
        scenario=scenario,
        dataset_version=dataset["version"],
        response_record=response_record,
        evaluator=args.evaluator,
        judgments=judgments,
    )

    path = save_evaluation_record(
        record,
        directory=args.evaluation_directory,
    )

    return {
        "evaluation_id": record["evaluation_id"],
        "response_id": record["response_id"],
        "percentage": record["evaluation"]["percentage"],
        "path": str(path),
    }

def report_model(args, dataset):
    """Generate a report from stored model evaluations."""

    execution_settings = None

    if args.execution_settings_file is not None:
        with Path(
            args.execution_settings_file
        ).open(encoding="utf-8") as file:
            execution_settings = json.load(file)

        if not isinstance(execution_settings, dict):
            raise ValueError(
                "Execution settings must be an object"
            )

    return generate_model_report(
        dataset=dataset,
        model=args.model,
        directory=args.evaluation_directory,
        collection_method=args.collection_method,
        execution_settings=execution_settings,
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

    collect_parser = commands.add_parser(
        "collect",
        help="Collect and store a model response",
    )

    collect_parser.add_argument("scenario_id")

    collect_parser.add_argument(
        "--model",
        required=True,
    )

    collect_parser.add_argument(
        "--response-file",
        required=True,
    )

    collect_parser.add_argument(
        "--collection-method",
        required=True,
    )

    collect_parser.add_argument(
        "--response-directory",
        default=str(DEFAULT_RESPONSE_DIRECTORY),
    )

    collect_parser.add_argument(
        "--execution-settings-file",
        default=None,
    )

    evaluate_parser = commands.add_parser(
        "evaluate",
        help="Evaluate a stored model response",
    )

    evaluate_parser.add_argument("scenario_id")

    evaluate_parser.add_argument(
        "--response-id",
        required=True,
    )

    evaluate_parser.add_argument(
        "--evaluator",
        required=True,
    )

    evaluation_method = (
        evaluate_parser.add_mutually_exclusive_group(
            required=True
        )
    )

    evaluation_method.add_argument(
        "--judgments-file",
        help="Read judgments from a JSON file",
    )

    evaluation_method.add_argument(
        "--interactive",
        action="store_true",
        help="Collect judgments interactively",
    )

    evaluate_parser.add_argument(
        "--response-directory",
        default=str(DEFAULT_RESPONSE_DIRECTORY),
    )

    evaluate_parser.add_argument(
        "--evaluation-directory",
        default=str(DEFAULT_EVALUATION_DIRECTORY),
    )
    report_parser = commands.add_parser(
        "report",
        help="Generate a model performance report",
    )

    report_parser.add_argument(
        "--model",
        required=True,
    )

    report_parser.add_argument(
        "--evaluation-directory",
        default=str(DEFAULT_EVALUATION_DIRECTORY),
    )

    report_parser.add_argument(
        "--collection-method",
        default=None,
    )

    report_parser.add_argument(
        "--execution-settings-file",
        default=None,
    )

    args = parser.parse_args()

    try:
        dataset = load_dataset_with_metadata(
            args.dataset
        )

        if args.command == "report":
            result = report_model(args, dataset)

            print(
                json.dumps(
                    result,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            return

        scenario = get_scenario(
            dataset,
            args.scenario_id,
        )

        if args.command == "prompt":
            print(build_model_input(scenario))

        elif args.command == "collect":
            result = collect_response(
                args,
                dataset,
                scenario,
            )

            print(
                json.dumps(
                    result,
                    indent=2,
                    ensure_ascii=False,
                )
            )

        elif args.command == "evaluate":

            if args.interactive:
                result = evaluate_interactively(
                    args,
                    dataset,
                    scenario,
                )

                if result is None:
                    return

            else:
                result = evaluate_response(
                    args,
                    dataset,
                    scenario,
                )

            print(
                json.dumps(
                    result,
                    indent=2,
                    ensure_ascii=False,
                )
            )

    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
