# AI Temporal and Contextual Reasoning Benchmark

**ATCRB | Version 0.2.0 | Development Preview**

## Overview

ATCRB is an independent AI evaluation framework
designed to measure the ability of language models
to interpret historical context, recognize changing
circumstances, reason chronologically, and distinguish
verified information from unsupported assumptions.

The project investigates a fundamental limitation
of AI systems: accurate information retrieval does
not necessarily guarantee accurate contextual
interpretation.

## Evaluation Categories

| Category | Weight |
|---|---:|
| Temporal Reasoning | 25% |
| Contextual Accuracy | 25% |
| State Change Recognition | 20% |
| Epistemic Calibration | 15% |
| Independent Reasoning | 15% |

Category weights are provisional research choices.

## Architecture

- Structured JSON evaluation datasets
- Scenario and chronological validation
- Reference-answer isolation
- Criterion-based scoring
- Weighted category aggregation
- Structured JSON reporting
- Dynamic dataset version attribution
- Automated unit and integration testing

## Current Development Status

- 8 evaluation scenarios
- 34 individual scoring criteria
- 41 passing automated tests
- 5 reasoning categories
- No external Python dependencies
- Simulated evaluation pipeline operational
- Formal evaluation methodology documented
- Evaluator accountability principles established

## Getting Started

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Execute the simulated benchmark:

```bash
python -m benchmark.runner
```

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

## Scoring Methodology

Each rubric criterion receives one of three scores:

- 1.0: Fully satisfied
- 0.5: Partially satisfied
- 0.0: Not satisfied

Scenario scores are normalized to percentages.
Category scores are calculated from the mean
scenario score within each category.

The overall benchmark score is calculated using
the defined category weights.

## Research Integrity

Reference answers and scoring rubrics are excluded
from the prompts presented to evaluated models.

The current dataset consists of synthetic scenarios.
No private conversation records are required.

## Research Documentation

- [Evaluation Methodology](docs/evaluation-methodology.md)
- [ATCR-008 Research Notes](docs/ATCR-008-research-notes.md)

## Limitations

The current implementation is a development
prototype, not a scientifically validated benchmark.

Simulation results do not represent actual AI
model performance. Scoring judgments are currently
provided synthetically rather than generated
through independent response evaluation.

Passing software tests does not establish
scientific validity or complete code coverage.

## Roadmap

- Expand the dataset to 50 scenarios
- Introduce adversarial reasoning scenarios
- Develop independent evaluation procedures
- Integrate multiple language model providers
- Measure evaluator agreement
- Establish reproducible evaluation protocols
- Publish comparative benchmark results

## Author

Luis Hernandez

Independent software developer and AI evaluation
research project creator.
