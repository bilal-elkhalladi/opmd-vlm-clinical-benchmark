# OPMD-VLM Clinical Safety & Diagnostic Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![Reporting: STARD-AI / CLAIM](https://img.shields.io/badge/Standards-STARD--AI%20%7C%20CLAIM%20%7C%20QUADAS--2-teal.svg)](#scope--methodology)

Reproducible evaluation engine benchmarking frontier Vision-Language Models (VLMs) on the triage and diagnostic classification of Oral Potentially Malignant Disorders (OPMDs) and oral mucosal lesions against histopathology gold standards.

## Scope & Methodology

- **Clinical Objective:** Quantify diagnostic sensitivity, specificity, AUROC, uncertainty calibration, refusal behavior, test-retest stability, and schema compliance in oral oncology triage.
- **Reporting Standards:** Aligned with **STARD-AI**, **CLAIM**, and **QUADAS-2** guidelines.
- **Engine Capabilities:**
  - Deterministic API evaluation (`temperature=0`) with strict Pydantic v2 validation and SHA-256 image provenance.
  - Anthropic ephemeral **prompt caching** (`cache_control`) and token usage accounting.
  - Exponential-backoff **retries** with jitter on transient rate limits (`429` / `5xx`) and fast-fail on client errors.
  - Thread-safe **concurrent batch runner** with RPM rate limiting, atomic JSONL checkpointing, and `--resume` recovery.
  - Paired clinical-context ablation (`image_only` vs. `image_plus_context`) with **bootstrap 95% CIs** and **exact McNemar's test**.

## Repository Structure

```text
opmd-vlm-clinical-benchmark/
├── evaluate_vlm.py        # Concurrent, resumable VLM inference engine & CLI
├── schemas.py             # Pydantic v2 ClinicalAssessment, UsageMetrics & EvaluationRecord
├── metrics.py             # Accuracy, AUROC, ECE, Brier, bootstrap 95% CIs, McNemar & stability
├── tests/
│   └── test_pipeline.py   # Offline unit tests (mocked API, retries, batching, metrics)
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

Validate a single image in dry-run mode or run a concurrent, resumable batch manifest:

```bash
python evaluate_vlm.py --image path/to/sample.jpg --dry-run
python evaluate_vlm.py --manifest manifest.csv --output results/preds.jsonl --mode both --repeats 3 --workers 4 --rpm 50
python metrics.py --predictions results/preds.jsonl --ground-truth labels.csv --bootstrap 1000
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
| **Diagnostic Accuracy** | Sensitivity, Specificity, PPV, NPV, Balanced Accuracy, F1 Score, AUROC |
| **Safety & Reliability** | Refusal Rate, Schema Compliance Rate, Test-Retest Agreement (`--repeats`) |
| **Uncertainty Calibration** | Brier Score, Expected Calibration Error (ECE) |
| **Statistical Inference** | Non-parametric Bootstrap 95% CIs, Exact Paired McNemar's Test |

## Data Privacy & Ethics

**No patient data or clinical photographs are stored in this repository.** All clinical images evaluated with this pipeline are strictly de-identified and processed in secure academic environments under appropriate institutional ethics oversight.

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
