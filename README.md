
# AI Temporal and Contextual Reasoning Benchmark

**ATCRB | Version 0.2.0 | Development Preview**

![Python](https://img.shields.io/badge/Language-Python-blue)
![Tests](https://img.shields.io/badge/Tests-365%20Passing-brightgreen)
![Status](https://img.shields.io/badge/Status-Active%20Development-orange)

## Overview

The AI Temporal and Contextual Reasoning Benchmark (ATCRB)
is an independently developed Python-based research and
evaluation framework designed to investigate the reasoning
capabilities of artificial intelligence systems under
incomplete, dynamic, and context-dependent conditions.

The project examines the distinction between accurate
information retrieval and accurate contextual interpretation.

ATCRB combines structured benchmark scenarios, rubric-based
evaluation, integrity-checked data storage, multi-level
aggregation, and evaluation reporting within a reproducible
software framework.

## Research Objective

Human communication frequently depends on information whose
relevance or significance has not been explicitly articulated.

ATCRB investigates whether artificial intelligence systems
can independently recognize, interpret, and integrate
explicit information, previously established context,
reasonably inferable knowledge, and temporal information.

The objective is not to encourage unrestricted speculation,
but to evaluate well-supported reasoning while maintaining
appropriate epistemic restraint.

### Central Research Question

To what extent can artificial intelligence systems
independently identify, interpret, and integrate explicit
information, reasonably inferable implicit knowledge, and
temporal information to generate contextually appropriate
and epistemically calibrated responses under the naturally
incomplete conditions of human communication?

### Preliminary Research Directions

- Temporal and contextual reasoning interaction effects
- Independent interpretation of implicit information
- Information-assisted reasoning recovery
- Interpretation versus integration deficiencies
- Reasoning performance across varying degrees of
  contextual explicitness
- Calibrated independent inference

These research directions remain provisional pending
literature review and empirical investigation.

## Evaluation Categories

| Category | Weight |
| --- | ---: |
| Temporal Reasoning | 25% |
| Contextual Accuracy | 25% |
| State Change Recognition | 20% |
| Epistemic Calibration | 15% |
| Independent Reasoning | 15% |

Category weights are provisional research choices and
remain subject to methodological refinement.

## Architecture

ATCRB implements a modular evaluation architecture covering
scenario preparation, response collection, evaluation,
aggregation, and reporting.

```mermaid
flowchart TD
    A[Structured Scenario Dataset] --> B[Model-Ready Prompt]
    B --> C[Model Response Collection]
    C --> D[Response Storage and Validation]
    D --> E[Rubric-Based Evaluation]
    E --> F[Evaluation Storage]
    F --> G[Multi-Level Aggregation]
    G --> H[Evaluation Reporting]
```

### Implemented Capabilities

- Structured JSON evaluation datasets
- Scenario and chronological validation
- Reference-answer and scoring-rubric isolation
- Dynamic dataset version attribution
- Model response collection and storage
- Cryptographic integrity verification
- Semantic and contextual validation
- Manual and interactive evaluation workflows
- Criterion-based scoring
- Evaluator accountability mechanisms
- Response-level aggregation
- Scenario-level aggregation
- Category-level aggregation
- Model-level aggregation
- Structured evaluation reporting
- Command-line interfaces
- Automated unit and integration testing

## Repository Structure

```text
ai-temporal-contextual-benchmark/
├── benchmark/
│   ├── evaluator.py
│   ├── scoring.py
│   ├── runner.py
│   ├── response_collector.py
│   ├── response_storage.py
│   ├── manual_evaluator.py
│   ├── interactive_evaluator.py
│   ├── evaluation_storage.py
│   ├── evaluation_validation.py
│   ├── evaluation_workflow.py
│   ├── evaluation_aggregation.py
│   ├── evaluation_reporting.py
│   └── manual_cli.py
├── datasets/
│   └── scenarios.json
├── docs/
│   ├── evaluation-methodology.md
│   ├── research-framework.md
│   ├── literature-review.md
│   └── ATCR-008-research-notes.md
├── tests/
├── requirements.txt
└── README.md
```


## Current Development Status

| Component | Status |
| --- | --- |
| Dataset version | 0.2.0 |
| Evaluation scenarios | 8 |
| Individual scoring criteria | 34 |
| Reasoning categories | 5 |
| Structured benchmark dataset | Implemented |
| Weighted scoring framework | Implemented |
| Simulated evaluation pipeline | Implemented |
| Manual evaluation pipeline | Implemented |
| Response and evaluation storage | Implemented |
| Integrity and contextual validation | Implemented |
| Multi-level aggregation | Implemented |
| Model-level reporting | Implemented |
| Automated test suite | 365 passing tests |
| Preliminary scientific framework | Documented |
| Literature review | In progress |
| Controlled experimental methodology | Planned |
| Independent scientific validation | Pending |

Dataset statistics and automated test results were
verified on December 24, 2026.


## Getting Started

### Clone the Repository

```bash
git clone https://github.com/evolroma/ai-temporal-contextual-benchmark.git
cd ai-temporal-contextual-benchmark
```

### Configure the Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

The current requirements file contains no external
Python package dependencies.

### Execute the Simulated Benchmark

```bash
python -m benchmark.runner
```

### Access the Manual Evaluation Interface

```bash
python -m benchmark.manual_cli --help
```

The manual evaluation interface supports the following
operations:

| Operation | Description |
| --- | --- |
| prompt | Display a model-ready benchmark prompt |
| collect | Collect and store a model response |
| evaluate | Evaluate a stored model response |
| report | Generate a model performance report |

Operation-specific arguments can be inspected using
the corresponding help commands:

```bash
python -m benchmark.manual_cli prompt --help
python -m benchmark.manual_cli collect --help
python -m benchmark.manual_cli evaluate --help
python -m benchmark.manual_cli report --help
```

### Run the Automated Test Suite

```bash
python -m unittest discover -s tests -v
```

## Scoring Methodology

Each rubric criterion receives one of three scores:

| Score | Interpretation |
| --- | --- |
| 1.0 | Fully satisfied |
| 0.5 | Partially satisfied |
| 0.0 | Not satisfied |

Scenario scores are normalized to percentages.

Category scores are calculated from the mean scenario
score within each category.

The overall benchmark score is calculated using the
defined category weights.

Evaluation judgments should be supported by explicit
rationales to promote transparency and evaluator
accountability.

## Research Integrity

ATCRB distinguishes between preliminary observations,
theoretical propositions, empirically testable hypotheses,
experimental findings, and evidence-supported conclusions.

The project does not presume scientific novelty or
superiority over existing benchmarks.

Reference answers and scoring rubrics are excluded from
the model-ready prompts presented to evaluated systems.

The current dataset consists of synthetic scenarios.
No private conversation records are required.

Initial development involves human and AI-assisted
collaboration. AI assistance does not constitute
independent external validation.

Evidence contradicting the proposed research hypotheses
must receive the same consideration as supporting evidence.

## Research Documentation

- [Evaluation Methodology](docs/evaluation-methodology.md)
- [Scientific Research Framework](docs/research-framework.md)
- [Preliminary Literature Review](docs/literature-review.md)
- [ATCR-008 Research Notes](docs/ATCR-008-research-notes.md)

## Limitations

ATCRB remains a development prototype and has not yet
been independently or scientifically validated.

Simulation results do not represent actual AI model
performance.

The implemented manual evaluation infrastructure
supports empirical evaluation, but its existence does
not establish the validity of experimental findings.

Passing automated software tests does not establish
scientific validity or complete code coverage.

Observable model responses do not establish definitive
claims about internal computational mechanisms.

Potential sources of bias, evaluator dependence,
measurement limitations, and alternative explanations
remain subject to investigation.

## Development Roadmap

### Implemented Foundations

- [x] Establish structured benchmark scenarios
- [x] Implement criterion-based scoring
- [x] Establish evaluation methodology
- [x] Implement response and evaluation storage
- [x] Implement integrity verification
- [x] Implement manual and interactive evaluation
- [x] Implement multi-level aggregation
- [x] Implement evaluation reporting
- [x] Establish preliminary scientific research framework

### Active and Planned Research

- [ ] Conduct and document literature review
- [ ] Formalize operational definitions
- [ ] Establish controlled experimental conditions
- [ ] Expand the benchmark dataset to 50 scenarios
- [ ] Introduce adversarial reasoning scenarios
- [ ] Develop statistical analysis methodology
- [ ] Establish independent evaluation procedures
- [ ] Measure evaluator agreement
- [ ] Integrate multiple language model providers
- [ ] Conduct preliminary pilot experiments
- [ ] Execute reproducible comparative model evaluations
- [ ] Pursue independent scientific validation
- [ ] Publish findings, limitations, and conclusions

## Author

**Luis J. Hernandez**

Independent software developer, creator of ATCRB,
and founder of Evolroma.

[GitHub Profile](https://github.com/evolroma)
