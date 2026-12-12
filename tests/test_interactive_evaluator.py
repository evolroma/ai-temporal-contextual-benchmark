"""Tests for interactive human judgment collection."""

import unittest

from benchmark.evaluator import (
    load_dataset_with_metadata,
    build_model_input,
)

from benchmark.interactive_evaluator import (
    collect_interactive_judgments,
    display_text,
    read_score,
    read_rationale,
    confirm_evaluation,
)


class TestInteractiveEvaluator(unittest.TestCase):

    def setUp(self):
        dataset = load_dataset_with_metadata(
            "datasets/scenarios.json"
        )

        self.scenario = dataset["scenarios"][0]

        self.model_input = build_model_input(
            self.scenario
        )

        self.response = "Synthetic model response."
        self.evaluator = "test-evaluator"
        self.output = []

    def make_input(self, values):
        iterator = iter(values)

        def input_fn(prompt):
            self.output.append(prompt)

            value = next(iterator)

            if isinstance(value, BaseException):
                raise value

            return value

        return input_fn

    def valid_inputs(self, score="1"):
        values = []

        for criterion in self.scenario["rubric"]:
            values.extend([
                score,
                "Synthetic test rationale.",
            ])

        return values

    def run_session(self, values):
        return collect_interactive_judgments(
            scenario=self.scenario,
            model_input=self.model_input,
            response=self.response,
            evaluator=self.evaluator,
            input_fn=self.make_input(values),
            output_fn=self.output.append,
        )

    def output_text(self):
        return "\n".join(self.output)

    def test_successful_collection(self):
        values = self.valid_inputs() + ["y"]

        judgments = self.run_session(values)

        self.assertEqual(
            len(judgments),
            len(self.scenario["rubric"]),
        )

        for index, judgment in enumerate(judgments):
            self.assertEqual(
                judgment["criterion_index"],
                index,
            )

            self.assertEqual(
                judgment["score"],
                1.0,
            )

            self.assertEqual(
                judgment["rationale"],
                "Synthetic test rationale.",
            )

        self.assertIn(
            "Judgments confirmed.",
            self.output_text(),
        )

    def test_all_permitted_scores(self):
        for value in ("0", "0.5", "1"):
            with self.subTest(value=value):
                score = read_score(
                    self.make_input([value]),
                    self.output.append,
                )

                self.assertEqual(
                    score,
                    float(value),
                )

    def test_invalid_numeric_scores_retried(self):
        score = read_score(
            self.make_input([
                "-1",
                "0.25",
                "2",
                "0.5",
            ]),
            self.output.append,
        )

        self.assertEqual(score, 0.5)

        self.assertEqual(
            self.output_text().count(
                "Invalid score."
            ),
            3,
        )

    def test_nonnumeric_scores_retried(self):
        score = read_score(
            self.make_input([
                "hello",
                "",
                "1",
            ]),
            self.output.append,
        )

        self.assertEqual(score, 1.0)

        self.assertEqual(
            self.output_text().count(
                "Invalid score."
            ),
            2,
        )

    def test_nonfinite_scores_rejected(self):
        score = read_score(
            self.make_input([
                "nan",
                "inf",
                "-inf",
                "0",
            ]),
            self.output.append,
        )

        self.assertEqual(score, 0.0)

        self.assertEqual(
            self.output_text().count(
                "Invalid score."
            ),
            3,
        )

    def test_blank_rationales_retried(self):
        rationale = read_rationale(
            self.make_input([
                "",
                "   ",
                "Valid rationale.",
            ]),
            self.output.append,
        )

        self.assertEqual(
            rationale,
            "Valid rationale.",
        )

        self.assertEqual(
            self.output_text().count(
                "A written rationale is required."
            ),
            2,
        )

    def test_rationale_whitespace_trimmed(self):
        rationale = read_rationale(
            self.make_input([
                "  Evidence-based rationale.  "
            ]),
            self.output.append,
        )

        self.assertEqual(
            rationale,
            "Evidence-based rationale.",
        )

    def test_cancel_during_score(self):
        result = self.run_session(["q"])

        self.assertIsNone(result)

        self.assertIn(
            "Evaluation cancelled.",
            self.output_text(),
        )

    def test_cancel_during_rationale(self):
        result = self.run_session(["1", "q"])

        self.assertIsNone(result)

        self.assertIn(
            "Evaluation cancelled.",
            self.output_text(),
        )

    def test_declined_confirmation(self):
        values = self.valid_inputs() + ["n"]

        result = self.run_session(values)

        self.assertIsNone(result)

        self.assertIn(
            "Evaluation cancelled.",
            self.output_text(),
        )

    def test_invalid_confirmation_retried(self):
        result = confirm_evaluation(
            self.make_input([
                "maybe",
                "",
                "yes",
            ]),
            self.output.append,
        )

        self.assertTrue(result)

        self.assertEqual(
            self.output_text().count(
                "Please enter y or n."
            ),
            2,
        )

    def test_keyboard_interrupt_cancelled(self):
        result = self.run_session([
            KeyboardInterrupt()
        ])

        self.assertIsNone(result)

        self.assertIn(
            "Evaluation cancelled.",
            self.output_text(),
        )

    def test_end_of_input_cancelled(self):
        result = self.run_session([
            EOFError()
        ])

        self.assertIsNone(result)

        self.assertIn(
            "Evaluation cancelled.",
            self.output_text(),
        )

    def test_original_context_displayed(self):
        values = self.valid_inputs() + ["y"]

        self.run_session(values)

        output = self.output_text()

        self.assertIn(
            self.scenario["id"],
            output,
        )

        self.assertIn(
            self.model_input,
            output,
        )

        self.assertIn(
            self.response,
            output,
        )

        for criterion in self.scenario["rubric"]:
            self.assertIn(criterion, output)

    def test_judgment_summary_displayed(self):
        values = self.valid_inputs("0.5") + ["y"]

        self.run_session(values)

        output = self.output_text()

        self.assertIn(
            "Judgment summary",
            output,
        )

        self.assertIn(
            "Score: 0.5",
            output,
        )

        self.assertIn(
            "Rationale: Synthetic test rationale.",
            output,
        )

    def test_terminal_control_characters_escaped(self):
        unsafe = "\x1b[31mExample\x1b[0m"

        display_text(
            unsafe,
            self.output.append,
        )

        output = self.output_text()

        self.assertNotIn("\x1b", output)

        self.assertIn(
            "\\x1b[31m",
            output,
        )

    def test_unicode_and_newlines_preserved(self):
        original = "Evaluación\nSegunda línea\t✓"

        display_text(
            original,
            self.output.append,
        )

        self.assertEqual(
            self.output[0],
            original,
        )

    def test_empty_response_rejected(self):
        with self.assertRaises(ValueError):
            collect_interactive_judgments(
                scenario=self.scenario,
                model_input=self.model_input,
                response="",
                evaluator=self.evaluator,
                input_fn=self.make_input([]),
                output_fn=self.output.append,
            )


if __name__ == "__main__":
    unittest.main()
