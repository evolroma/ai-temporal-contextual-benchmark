import json
import tempfile
import unittest
from pathlib import Path

from benchmark.evaluator import load_dataset
from benchmark.runner import (
    run_simulation,
    save_report,
)


class TestRunner(unittest.TestCase):

    def setUp(self):
        self.scenarios = load_dataset(
            "datasets/scenarios.json"
        )
        self.report = run_simulation(
            self.scenarios
        )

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
