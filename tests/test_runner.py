import json
import tempfile
import unittest
from pathlib import Path

from benchmark.evaluator import load_dataset_with_metadata
from benchmark.runner import (
    run_simulation,
    save_report,
)


class TestRunner(unittest.TestCase):

    def setUp(self):
        self.dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )
        self.scenarios = self.dataset["scenarios"]
        self.report = run_simulation(
            self.scenarios,
            self.dataset["version"],
        )

    def test_dataset_version_matches_source(self):
        self.assertEqual(
            self.report["dataset_version"],
            self.dataset["version"],
        )

    def test_custom_dataset_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.json"

            dataset = dict(self.dataset)
            dataset["version"] = "9.9.9"

            path.write_text(
                json.dumps(dataset),
                encoding="utf-8",
            )

            loaded = load_dataset_with_metadata(path)

            report = run_simulation(
                loaded["scenarios"],
                loaded["version"],
            )

            self.assertEqual(
                report["dataset_version"],
                "9.9.9",
            )

    def test_missing_dataset_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.json"

            dataset = dict(self.dataset)
            dataset.pop("version")

            path.write_text(
                json.dumps(dataset),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Invalid or missing dataset version",
            ):
                load_dataset_with_metadata(path)

    def test_scenario_count(self):
        self.assertEqual(
            self.report["total_scenarios"],
            len(self.scenarios),
        )

    def test_simulation_mode(self):
        self.assertEqual(
            self.report["mode"],
            "simulation",
        )

    def test_no_model_attribution(self):
        self.assertIsNone(
            self.report["model"]
        )

    def test_weighted_score(self):
        self.assertEqual(
            self.report["weighted_score"],
            100.0,
        )

    def test_all_categories_present(self):
        self.assertEqual(
            len(self.report["category_scores"]),
            5,
        )

    def test_individual_results(self):
        self.assertEqual(
            len(self.report["results"]),
            len(self.scenarios),
        )

    def test_report_serialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"

            save_report(self.report, path)

            with path.open(encoding="utf-8") as file:
                saved = json.load(file)

            self.assertEqual(saved, self.report)


if __name__ == "__main__":
    unittest.main()
