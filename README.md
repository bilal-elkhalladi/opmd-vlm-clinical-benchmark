# OPMD-VLM Clinical Safety & Diagnostic Benchmark

Reproducible evaluation pipeline benchmarking frontier Vision-Language Models (VLMs) on the triage and diagnostic classification of Oral Potentially Malignant Disorders (OPMDs) and oral mucosal lesions against histopathology gold standards.

## Scope & Methodology
- **Clinical Objective:** Quantify diagnostic sensitivity, specificity, calibration, refusal behavior, and visual hallucination rates in oral oncology triage.
- **Reporting Standards:** Aligned with **STARD-AI**, **CLAIM**, and **QUADAS-2** guidelines.
- **Inference Protocol:** Deterministic API evaluation (`temperature=0`), structured JSON output parsing, and paired clinical-context ablation (image-only vs. image + structured anamnesis).

## Data Privacy & Ethics
**No patient data or clinical photographs are stored in this repository.** All intraoral images used in the study are strictly de-identified and processed on secure institutional servers under ethics oversight at **CHU de Clermont-Ferrand** and **Université Clermont Auvergne**.
