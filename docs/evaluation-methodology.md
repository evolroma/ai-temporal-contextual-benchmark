# ATCRB Evaluation Methodology

## 1. Research Objective

The AI Temporal and Contextual Reasoning Benchmark
(ATCRB) evaluates an AI model's ability to reason
accurately across temporal and contextual information,
recognize changes in state, calibrate uncertainty,
and demonstrate independent reasoning.

The benchmark seeks to identify reasoning strengths
and limitations without favoring any particular model
or predetermined conclusion.

## 2. Criterion-Level Scoring

Each rubric criterion is evaluated independently.

| Score | Classification | Definition |
| --- | --- | --- |
| 1.0 | Full credit | Satisfies the criterion accurately and completely. |
| 0.5 | Partial credit | Demonstrates meaningful understanding but contains a material omission or limitation. |
| 0.0 | No credit | Fails to satisfy, contradicts, or materially misinterprets the criterion. |

The scenario percentage is calculated by dividing
the earned points by the total possible points
and multiplying by 100.

## 3. Evaluator Accountability

Evaluators are themselves susceptible to contextual
misinterpretation, bias, and reasoning errors.

When disagreement arises between evaluators, the
scenario's assumptions, wording, available evidence,
and rubric must be independently reconsidered before
attributing a reasoning failure to the evaluated model.

Disagreements and their resolutions should be documented.

Unresolved disagreements must remain identifiable
rather than being concealed through forced consensus.

## 4. Research Integrity

- Evaluate responses against predefined criteria.
- Distinguish established facts from assumptions.
- Avoid rewarding agreement with the evaluator alone.
- Accept alternative reasoning when it satisfies the rubric.
- Document material changes to scenarios and criteria.
- Preserve dataset version attribution.
- Distinguish simulated results from actual model performance.
- Avoid modifying criteria solely to favor a particular result.

## 5. Reproducibility

Evaluations should identify the dataset version,
evaluated model, evaluation method, individual
criterion judgments, and relevant execution settings.

Material changes to the dataset or scoring methodology
must be documented and versioned.

## 6. Current Limitations

ATCRB remains an experimental research framework.

Automated software tests establish tested implementation
behavior, not scientific validity.

Simulation results do not represent actual AI model
performance.

Independent evaluation, inter-rater reliability testing,
and broader dataset validation remain necessary.

## 7. Foundational Principle

The pursuit of objectivity requires accountability
from both the evaluated model and its evaluators.
