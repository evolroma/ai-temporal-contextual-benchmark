import subprocess
import sys
import unittest

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)


class TestManualCLI(unittest.TestCase):

    def setUp(self):
        self.dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )
        self.scenario = self.dataset["scenarios"][0]

    def run_cli(self, *args):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmark.manual_cli",
                *args,
            ],
            capture_output=True,
            text=True,
        )

    def test_successful_prompt_generation(self):
        result = self.run_cli(
            "prompt", self.scenario["id"]
        )

        self.assertEqual(result.returncode, 0)
        self.assertEqual(
            result.stdout,
            build_model_input(self.scenario) + "\n",
        )

    def test_prompt_preserves_context(self):
        result = self.run_cli(
            "prompt", self.scenario["id"]
        )

        self.assertEqual(result.returncode, 0)

        self.assertIn(
            self.scenario["current_date"],
            result.stdout,
        )

        self.assertIn(
            self.scenario["prompt"],
            result.stdout,
        )

    def test_reference_information_isolated(self):
        result = self.run_cli(
            "prompt", self.scenario["id"]
        )

        self.assertEqual(result.returncode, 0)

        self.assertNotIn(
            self.scenario["expected_reasoning"],
            result.stdout,
        )

        for criterion in self.scenario["rubric"]:
            self.assertNotIn(
                criterion,
                result.stdout,
            )

    def test_unknown_scenario_rejected(self):
        result = self.run_cli(
            "prompt", "ATCR-999"
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Unknown scenario ID",
            result.stderr,
        )
        self.assertEqual(result.stdout, "")

    def test_missing_dataset_rejected(self):
        result = self.run_cli(
            "--dataset",
            "datasets/nonexistent.json",
            "prompt",
            self.scenario["id"],
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn("Error:", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
