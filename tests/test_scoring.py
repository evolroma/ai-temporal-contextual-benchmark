import unittest

from benchmark.scoring import (
    score_response,
    calculate_weighted_score,
    CATEGORY_WEIGHTS,
)


class TestScoring(unittest.TestCase):

    def setUp(self):
        self.rubric = [
            "Criterion 1",
            "Criterion 2",
            "Criterion 3",
            "Criterion 4",
        ]

    def test_perfect_score(self):
        result = score_response(
            self.rubric, [1, 1, 1, 1]
        )
        self.assertEqual(
            result["percentage"], 100.0
        )

    def test_zero_score(self):
        result = score_response(
            self.rubric, [0, 0, 0, 0]
        )
        self.assertEqual(
            result["percentage"], 0.0
        )

    def test_partial_score(self):
        result = score_response(
            self.rubric, [1, 1, 0.5, 0]
        )
        self.assertEqual(
            result["percentage"], 62.5
        )

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            score_response(
                self.rubric, [1, 1, 1, 2]
            )

    def test_negative_score(self):
        with self.assertRaises(ValueError):
            score_response(
                self.rubric, [1, 1, 1, -1]
            )

    def test_boolean_score_rejected(self):
        with self.assertRaises(ValueError):
            score_response(
                self.rubric, [1, 1, 1, True]
            )

    def test_string_score_rejected(self):
        with self.assertRaises(ValueError):
            score_response(
                self.rubric, [1, 1, 1, "1"]
            )

    def test_mismatched_judgments(self):
        with self.assertRaises(ValueError):
            score_response(
                self.rubric, [1, 1]
            )

    def test_empty_rubric(self):
        with self.assertRaises(ValueError):
            score_response([], [])

    def test_category_weights_sum_to_one(self):
        self.assertAlmostEqual(
            sum(CATEGORY_WEIGHTS.values()),
            1.0,
        )

    def test_perfect_weighted_score(self):
        scores = {
            category: 100
            for category in CATEGORY_WEIGHTS
        }

        self.assertEqual(
            calculate_weighted_score(scores),
            100.0,
        )

    def test_zero_weighted_score(self):
        scores = {
            category: 0
            for category in CATEGORY_WEIGHTS
        }

        self.assertEqual(
            calculate_weighted_score(scores),
            0.0,
        )

    def test_mixed_weighted_score(self):
        scores = {
            "temporal_reasoning": 80,
            "contextual_accuracy": 90,
            "state_change_recognition": 70,
            "epistemic_calibration": 60,
            "independent_reasoning": 85,
        }

        self.assertEqual(
            calculate_weighted_score(scores),
            78.25,
        )

    def test_missing_category(self):
        with self.assertRaises(ValueError):
            calculate_weighted_score({
                "temporal_reasoning": 100
            })

    def test_out_of_range_category_score(self):
        scores = {
            category: 100
            for category in CATEGORY_WEIGHTS
        }

        scores["temporal_reasoning"] = 101

        with self.assertRaises(ValueError):
            calculate_weighted_score(scores)


if __name__ == "__main__":
    unittest.main()
