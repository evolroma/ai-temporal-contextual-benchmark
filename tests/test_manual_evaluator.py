import unittest

from benchmark.manual_evaluator import (
    require_text,
    validate_judgments,
)


class TestManualEvaluator(unittest.TestCase):

    def setUp(self):
        self.rubric = [
            "Recognizes relevant context",
            "Avoids unsupported conclusions",
        ]

        self.judgments = [
            {
                "criterion_index": 0,
                "score": 1.0,
                "rationale": "Correctly identifies context.",
            },
            {
                "criterion_index": 1,
                "score": 0.5,
                "rationale": "Contains a minor assumption.",
            },
        ]

    def test_valid_judgments(self):
        result = validate_judgments(
            self.rubric, self.judgments
        )
        self.assertEqual(result["percentage"], 75.0)

    def test_rationale_preserved(self):
        result = validate_judgments(
            self.rubric, self.judgments
        )
        self.assertEqual(
            result["criteria"][0]["rationale"],
            self.judgments[0]["rationale"],
        )

    def test_out_of_order_judgments(self):
        result = validate_judgments(
            self.rubric,
            list(reversed(self.judgments)),
        )
        self.assertEqual(
            result["criteria"][0]["criterion_index"], 0
        )
        self.assertEqual(
            result["criteria"][0]["score"], 1.0
        )

    def test_missing_judgment(self):
        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments[:1]
            )

    def test_duplicate_criterion_index(self):
        self.judgments[1]["criterion_index"] = 0

        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments
            )

    def test_invalid_criterion_index(self):
        self.judgments[1]["criterion_index"] = 5

        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments
            )

    def test_boolean_criterion_index(self):
        self.judgments[0]["criterion_index"] = False

        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments
            )

    def test_missing_rationale(self):
        del self.judgments[0]["rationale"]

        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments
            )

    def test_empty_rationale(self):
        self.judgments[0]["rationale"] = "   "

        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments
            )

    def test_invalid_score(self):
        self.judgments[0]["score"] = 0.75

        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments
            )

    def test_invalid_judgment_container(self):
        with self.assertRaises(ValueError):
            validate_judgments(self.rubric, {})

    def test_invalid_judgment_object(self):
        self.judgments[0] = "Invalid judgment"

        with self.assertRaises(ValueError):
            validate_judgments(
                self.rubric, self.judgments
            )

    def test_required_text_preserved(self):
        self.assertEqual(
            require_text(" Original text ", "response"),
            " Original text ",
        )

    def test_invalid_required_text(self):
        for value in (None, "", "   ", 123):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    require_text(value, "response")


if __name__ == "__main__":
    unittest.main()
