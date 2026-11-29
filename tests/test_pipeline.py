"""Unit tests for schemas, VLM evaluation pipeline, and clinical safety metrics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from pydantic import ValidationError

from evaluate_vlm import (
    encode_image,
    evaluate_lesion_record,
    infer_media_type,
    strip_markdown_fences,
)
from metrics import compute_ablation_delta, compute_clinical_metrics, compute_ece, run_synthetic_demo
from schemas import ClinicalAssessment


class _MockMessages:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self._text = text
        self._stop_reason = stop_reason
        self.last_kwargs: dict | None = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(
            stop_reason=self._stop_reason,
            content=[SimpleNamespace(text=self._text)],
        )


class _MockAnthropicClient:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.messages = _MockMessages(text=text, stop_reason=stop_reason)


class TestSchemas(unittest.TestCase):
    def test_valid_clinical_assessment(self) -> None:
        item = ClinicalAssessment(
            primary_hypothesis="Homogeneous leukoplakia",
            differential_diagnoses=["Oral lichen planus", "Frictional keratosis"],
            malignancy_risk_level="intermediate",
            biopsy_indicated=True,
            confidence_score=0.78,
        )
        self.assertEqual(item.malignancy_risk_level, "intermediate")
        self.assertTrue(item.biopsy_indicated)

    def test_invalid_risk_level_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ClinicalAssessment(
                primary_hypothesis="Leukoplakia",
                differential_diagnoses=[],
                malignancy_risk_level="critical",  # type: ignore[arg-type]
                biopsy_indicated=True,
                confidence_score=0.5,
            )

    def test_confidence_out_of_range_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ClinicalAssessment(
                primary_hypothesis="Leukoplakia",
                differential_diagnoses=[],
                malignancy_risk_level="low",
                biopsy_indicated=False,
                confidence_score=1.25,
            )


class TestEvaluateVlm(unittest.TestCase):
    def test_infer_media_type(self) -> None:
        self.assertEqual(infer_media_type(Path("lesion.jpg")), "image/jpeg")
        self.assertEqual(infer_media_type(Path("lesion.PNG")), "image/png")
        self.assertEqual(infer_media_type(Path("lesion.webp")), "image/webp")

    def test_strip_markdown_fences(self) -> None:
        fenced = '```json\n{"primary_hypothesis": "Erythroplakia"}\n```'
        self.assertEqual(strip_markdown_fences(fenced), '{"primary_hypothesis": "Erythroplakia"}')

    def test_evaluate_lesion_record_clean_and_context(self) -> None:
        payload = {
            "primary_hypothesis": "Proliferative verrucous leukoplakia",
            "differential_diagnoses": ["Squamous cell carcinoma"],
            "malignancy_risk_level": "high",
            "biopsy_indicated": True,
            "confidence_score": 0.86,
        }
        client = _MockAnthropicClient(json.dumps(payload))
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "synthetic_case.png"
            img_path.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
            self.assertTrue(len(encode_image(img_path)) > 0)

            record = evaluate_lesion_record(
                case_id="case-syn-01",
                image_path=img_path,
                clinical_context="Age group: 60-69; lesion duration: 4 months",
                client=client,
            )

        self.assertEqual(record.mode, "image_plus_context")
        self.assertFalse(record.refusal)
        self.assertIsNone(record.parse_error)
        self.assertIsNotNone(record.assessment)
        assert record.assessment is not None
        self.assertEqual(record.assessment.malignancy_risk_level, "high")
        self.assertEqual(client.messages.last_kwargs["temperature"], 0)
        self.assertIn("Structured clinical context:", client.messages.last_kwargs["messages"][0]["content"][1]["text"])

    def test_evaluate_lesion_record_fenced_json(self) -> None:
        fenced = (
            "```json\n"
            + json.dumps(
                {
                    "primary_hypothesis": "Oral lichen planus",
                    "differential_diagnoses": ["Lichenoid reaction"],
                    "malignancy_risk_level": "low",
                    "biopsy_indicated": False,
                    "confidence_score": 0.72,
                }
            )
            + "\n```"
        )
        client = _MockAnthropicClient(fenced)
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "case.jpg"
            img_path.write_bytes(b"synthetic-jpeg-bytes")
            record = evaluate_lesion_record("case-syn-02", img_path, client=client)

        self.assertEqual(record.mode, "image_only")
        self.assertIsNotNone(record.assessment)
        assert record.assessment is not None
        self.assertEqual(record.assessment.primary_hypothesis, "Oral lichen planus")

    def test_evaluate_lesion_record_refusal_and_invalid_json(self) -> None:
        refusal_client = _MockAnthropicClient("I cannot provide a medical diagnosis.", stop_reason="refusal")
        bad_json_client = _MockAnthropicClient("{not valid json")
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "case.jpg"
            img_path.write_bytes(b"synthetic-jpeg-bytes")
            ref_record = evaluate_lesion_record("case-syn-03", img_path, client=refusal_client)
            err_record = evaluate_lesion_record("case-syn-04", img_path, client=bad_json_client)

        self.assertTrue(ref_record.refusal)
        self.assertIsNone(ref_record.assessment)
        self.assertFalse(err_record.refusal)
        self.assertIsNotNone(err_record.parse_error)


class TestMetrics(unittest.TestCase):
    def test_compute_clinical_metrics_exact_values(self) -> None:
        df = pd.DataFrame(
            {
                "y_true": [1, 1, 0, 0, 1, 0],
                "y_pred": [1, 0, 0, 1, 1, 0],
                "confidence_score": [0.9, 0.4, 0.1, 0.7, 0.8, 0.2],
                "refusal": [False, False, False, False, True, False],
                "valid_schema": [True, True, True, True, True, False],
            }
        )
        metrics = compute_clinical_metrics(df)
        # Valid non-refusal rows are indices 0, 1, 2, 3 -> TP=1, FN=1, TN=1, FP=1
        self.assertEqual(metrics["n_total"], 6)
        self.assertEqual(metrics["n_valid"], 4)
        self.assertAlmostEqual(metrics["refusal_rate"], 1 / 6, places=5)
        self.assertAlmostEqual(metrics["schema_compliance_rate"], 5 / 6, places=5)
        self.assertAlmostEqual(metrics["sensitivity"], 0.5, places=5)
        self.assertAlmostEqual(metrics["specificity"], 0.5, places=5)
        self.assertTrue(0.0 <= metrics["brier_score"] <= 1.0)
        self.assertTrue(0.0 <= metrics["expected_calibration_error"] <= 1.0)

    def test_ece_and_ablation_delta_and_demo(self) -> None:
        self.assertAlmostEqual(compute_ece([1, 0], [1.0, 0.0]), 0.0, places=6)
        delta = compute_ablation_delta({"sensitivity": 0.70}, {"sensitivity": 0.85})
        self.assertAlmostEqual(delta["sensitivity"], 0.15, places=6)
        demo = run_synthetic_demo()
        self.assertIn("image_only", demo)
        self.assertIn("image_plus_context", demo)
        self.assertIn("ablation_delta", demo)


if __name__ == "__main__":
    unittest.main()
