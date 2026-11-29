"""Unit tests for schemas, VLM batch engine, retries, caching, and clinical metrics."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from pydantic import ValidationError

from evaluate_vlm import (
    ManifestCase,
    RetryConfig,
    encode_image,
    evaluate_lesion_record,
    infer_media_type,
    load_manifest,
    run_batch_evaluation,
    strip_markdown_fences,
)
from metrics import (
    bootstrap_confidence_intervals,
    compute_ablation_delta,
    compute_clinical_metrics,
    compute_ece,
    compute_mcnemar_test,
    compute_stability_metrics,
    load_records_jsonl,
    run_synthetic_demo,
)
from schemas import ClinicalAssessment


class RateLimitError(Exception):
    status_code = 429


class BadRequestError(Exception):
    status_code = 400


class _MockMessages:
    def __init__(self, text: str, stop_reason: str = "end_turn", fail_times: int = 0, exc: Exception | None = None) -> None:
        self._text = text
        self._stop_reason = stop_reason
        self._fail_times = fail_times
        self._exc = exc or RateLimitError("rate limited")
        self._lock = threading.Lock()
        self.call_count = 0
        self.last_kwargs: dict | None = None

    def create(self, **kwargs):
        with self._lock:
            self.call_count += 1
            current = self.call_count
            self.last_kwargs = kwargs
        if current <= self._fail_times:
            raise self._exc
        return SimpleNamespace(
            stop_reason=self._stop_reason,
            content=[SimpleNamespace(text=self._text)],
            usage=SimpleNamespace(
                input_tokens=120,
                output_tokens=45,
                cache_creation_input_tokens=80,
                cache_read_input_tokens=40,
            ),
        )


class _MockAnthropicClient:
    def __init__(self, text: str, stop_reason: str = "end_turn", fail_times: int = 0, exc: Exception | None = None) -> None:
        self.messages = _MockMessages(text=text, stop_reason=stop_reason, fail_times=fail_times, exc=exc)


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

    def test_prompt_cache_usage_and_context(self) -> None:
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
                use_prompt_cache=True,
            )

        self.assertEqual(record.mode, "image_plus_context")
        self.assertIsNotNone(record.image_sha256)
        self.assertIsNotNone(record.usage)
        assert record.usage is not None
        self.assertEqual(record.usage.cache_read_input_tokens, 40)
        system_arg = client.messages.last_kwargs["system"]
        self.assertIsInstance(system_arg, list)
        self.assertEqual(system_arg[0]["cache_control"], {"type": "ephemeral"})

    def test_retry_on_rate_limit_and_fast_fail_on_400(self) -> None:
        payload = {
            "primary_hypothesis": "Oral lichen planus",
            "differential_diagnoses": [],
            "malignancy_risk_level": "low",
            "biopsy_indicated": False,
            "confidence_score": 0.72,
        }
        retry_client = _MockAnthropicClient(json.dumps(payload), fail_times=1, exc=RateLimitError("429"))
        bad_client = _MockAnthropicClient(json.dumps(payload), fail_times=1, exc=BadRequestError("400"))
        fast_retry = RetryConfig(max_retries=2, base_delay_s=0.001, max_delay_s=0.005, jitter_s=0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "case.jpg"
            img_path.write_bytes(b"synthetic-jpeg-bytes")
            rec = evaluate_lesion_record("case-retry", img_path, client=retry_client, retry_config=fast_retry)
            self.assertEqual(rec.attempts, 2)
            self.assertIsNotNone(rec.assessment)

            with self.assertRaises(BadRequestError):
                evaluate_lesion_record("case-bad", img_path, client=bad_client, retry_config=fast_retry)
            self.assertEqual(bad_client.messages.call_count, 1)

    def test_refusal_and_invalid_json(self) -> None:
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

    def test_concurrent_batch_and_resume(self) -> None:
        payload = {
            "primary_hypothesis": "Homogeneous leukoplakia",
            "differential_diagnoses": ["Frictional keratosis"],
            "malignancy_risk_level": "intermediate",
            "biopsy_indicated": True,
            "confidence_score": 0.81,
        }
        client = _MockAnthropicClient(json.dumps(payload))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img1 = tmp / "c1.jpg"
            img2 = tmp / "c2.png"
            img1.write_bytes(b"img-1")
            img2.write_bytes(b"img-2")

            manifest = tmp / "manifest.csv"
            manifest.write_text(
                f"case_id,image_path,clinical_context\nc1,{img1},Duration 3 months\nc2,{img2},Duration 1 month\n",
                encoding="utf-8",
            )
            cases = load_manifest(manifest)
            self.assertEqual(len(cases), 2)

            out_jsonl = tmp / "preds.jsonl"
            first_run = run_batch_evaluation(
                cases=cases,
                output_jsonl=out_jsonl,
                mode="both",
                repeats=2,
                max_workers=2,
                resume=True,
                client=client,
            )
            # 2 cases * 2 modes * 2 repeats = 8 records
            self.assertEqual(len(first_run), 8)
            self.assertEqual(client.messages.call_count, 8)

            # Resuming should perform 0 additional API calls
            second_run = run_batch_evaluation(
                cases=cases,
                output_jsonl=out_jsonl,
                mode="both",
                repeats=2,
                max_workers=2,
                resume=True,
                client=client,
            )
            self.assertEqual(len(second_run), 0)
            self.assertEqual(client.messages.call_count, 8)

            df = load_records_jsonl(out_jsonl)
            self.assertEqual(len(df), 8)


class TestMetrics(unittest.TestCase):
    def test_compute_clinical_metrics_and_bootstrap(self) -> None:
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
        self.assertEqual(metrics["n_total"], 6)
        self.assertEqual(metrics["n_valid"], 4)
        self.assertAlmostEqual(metrics["sensitivity"], 0.5, places=5)
        self.assertAlmostEqual(metrics["specificity"], 0.5, places=5)
        self.assertIsNotNone(metrics["auroc"])

        cis = bootstrap_confidence_intervals(df, n_bootstrap=50, seed=42)
        self.assertIn("sensitivity", cis)
        self.assertLessEqual(cis["sensitivity"]["low"], cis["sensitivity"]["high"])

    def test_mcnemar_and_stability_and_demo(self) -> None:
        yt = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
        pa = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        pb = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
        res_diff = compute_mcnemar_test(yt, pa, pb)
        self.assertEqual(res_diff["b_only_correct"], 6)
        self.assertLess(res_diff["p_value_exact"], 0.05)

        res_same = compute_mcnemar_test(yt, pb, pb)
        self.assertEqual(res_same["p_value_exact"], 1.0)

        stab_df = pd.DataFrame(
            {
                "case_id": ["c1", "c1", "c2", "c2"],
                "primary_hypothesis": ["Leukoplakia", "Leukoplakia", "LP", "Keratosis"],
                "biopsy_indicated": [True, True, False, False],
                "malignancy_risk_level": ["intermediate", "intermediate", "low", "low"],
                "confidence_score": [0.8, 0.8, 0.6, 0.7],
            }
        )
        stab = compute_stability_metrics(stab_df)
        self.assertEqual(stab["n_cases_repeated"], 2)
        self.assertAlmostEqual(stab["primary_hypothesis_exact_agreement"], 0.5, places=5)
        self.assertAlmostEqual(stab["biopsy_indicated_agreement"], 1.0, places=5)

        self.assertAlmostEqual(compute_ece([1, 0], [1.0, 0.0]), 0.0, places=6)
        delta = compute_ablation_delta({"sensitivity": 0.70}, {"sensitivity": 0.85})
        self.assertAlmostEqual(delta["sensitivity"], 0.15, places=6)

        demo = run_synthetic_demo()
        self.assertIn("mcnemar_ablation_test", demo)
        self.assertIn("stability", demo)


if __name__ == "__main__":
    unittest.main()
