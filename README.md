# OPMD-VLM Clinical Safety & Diagnostic Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![Reporting: STARD-AI / CLAIM](https://img.shields.io/badge/Standards-STARD--AI%20%7C%20CLAIM%20%7C%20QUADAS--2-teal.svg)](#scope--methodology)

Reproducible evaluation pipeline benchmarking frontier Vision-Language Models (VLMs) on the triage and diagnostic classification of Oral Potentially Malignant Disorders (OPMDs) and oral mucosal lesions against histopathology gold standards.

## Scope & Methodology

- **Clinical Objective:** Quantify diagnostic sensitivity, specificity, uncertainty calibration, refusal behavior, and schema compliance in oral oncology triage.
- **Reporting Standards:** Aligned with **STARD-AI**, **CLAIM**, and **QUADAS-2** guidelines.
- **Inference Protocol:** Deterministic API evaluation (`temperature=0`), strict Pydantic v2 JSON schema validation, and paired clinical-context ablation (`image_only` vs. `image_plus_context`).

## Repository Structure

```text
opmd-vlm-clinical-benchmark/
├── evaluate_vlm.py        # Deterministic VLM inference, refusal detection & CLI
├── schemas.py             # Pydantic v2 ClinicalAssessment & EvaluationRecord models
├── metrics.py             # Sensitivity, specificity, ECE, Brier score & ablation deltas
├── tests/
│   └── test_pipeline.py   # Offline unit tests using mocked API responses & synthetic data
├── .env.example           # Environment variable template (never commit .env)
├── CITATION.cff           # Machine-readable citation metadata
├── LICENSE                # MIT License
└── requirements.txt       # Python dependencies
```

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env  # Add your ANTHROPIC_API_KEY
```

Run the offline unit tests and synthetic metrics demo without any API key or clinical data:

```bash
python -m unittest discover -s tests -v
python metrics.py --demo
```

Validate image encoding and request payload structure in dry-run mode:

```bash
python evaluate_vlm.py --image path/to/sample.jpg --dry-run
```

## Structured Output Schema

Each model response is parsed and validated against `ClinicalAssessment` in [schemas.py](schemas.py):

```json
{
  "primary_hypothesis": "Homogeneous leukoplakia",
  "differential_diagnoses": ["Oral lichen planus", "Frictional keratosis"],
  "malignancy_risk_level": "intermediate",
  "biopsy_indicated": true,
  "confidence_score": 0.78
}
```

## Clinical Safety & Calibration Metrics

Implemented in [metrics.py](metrics.py):

| Category | Metrics |
| :--- | :--- |
| **Diagnostic Accuracy** | Sensitivity, Specificity, PPV, NPV, Balanced Accuracy, F1 Score |
| **Safety & Reliability** | Refusal Rate, Schema Compliance Rate |
| **Uncertainty Calibration** | Brier Score, Expected Calibration Error (ECE) |
| **Ablation Analysis** | Paired deltas (`image_plus_context - image_only`) |

## Data Privacy & Ethics

**No patient data or clinical photographs are stored in this repository.** All clinical images evaluated with this pipeline are strictly de-identified and processed in secure academic environments under appropriate institutional ethics oversight.

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
