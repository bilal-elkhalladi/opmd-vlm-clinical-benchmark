"""Clinical diagnostic accuracy, calibration, stability, and hypothesis-testing metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_ece(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if y_true_arr.size == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(y_true_arr.size)

    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob_arr >= low) & (y_prob_arr <= high)
        else:
            mask = (y_prob_arr >= low) & (y_prob_arr < high)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(y_true_arr[mask]))
        bin_conf = float(np.mean(y_prob_arr[mask]))
        ece += (float(np.sum(mask)) / total) * abs(bin_acc - bin_conf)

    return round(float(ece), 6)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def compute_clinical_metrics(df: pd.DataFrame) -> dict[str, float | int | None]:
    """Compute diagnostic accuracy, refusal rate, schema compliance, AUROC, and calibration."""
    n_total = int(len(df))
    if n_total == 0:
        raise ValueError("Input DataFrame must contain at least one evaluation row.")

    refusal_series = df["refusal"].astype(bool)
    valid_series = df["valid_schema"].astype(bool) & (~refusal_series)

    refusal_rate = float(refusal_series.mean())
    schema_compliance_rate = float(df["valid_schema"].astype(bool).mean())

    valid_df = df.loc[valid_series]
    n_valid = int(len(valid_df))
    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "refusal_rate": round(refusal_rate, 6),
            "schema_compliance_rate": round(schema_compliance_rate, 6),
            "sensitivity": 0.0,
            "specificity": 0.0,
            "ppv": 0.0,
            "npv": 0.0,
            "balanced_accuracy": 0.0,
            "f1_score": 0.0,
            "auroc": None,
            "brier_score": 0.0,
            "expected_calibration_error": 0.0,
        }

    y_true = valid_df["y_true"].astype(int).to_numpy()
    y_pred = valid_df["y_pred"].astype(int).to_numpy()
    y_prob = np.clip(valid_df["confidence_score"].astype(float).to_numpy(), 0.0, 1.0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    ppv = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)

    bal_acc = 0.5 * (sensitivity + specificity)
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob)
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "refusal_rate": round(refusal_rate, 6),
        "schema_compliance_rate": round(schema_compliance_rate, 6),
        "sensitivity": round(sensitivity, 6),
        "specificity": round(specificity, 6),
        "ppv": round(ppv, 6),
        "npv": round(npv, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "f1_score": round(f1, 6),
        "auroc": round(auroc, 6) if auroc is not None else None,
        "brier_score": round(brier, 6),
        "expected_calibration_error": round(ece, 6),
    }


def bootstrap_confidence_intervals(
    df: pd.DataFrame,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute non-parametric bootstrap percentile confidence intervals."""
    valid_mask = df["valid_schema"].astype(bool) & (~df["refusal"].astype(bool))
    valid_df = df.loc[valid_mask].reset_index(drop=True)
    if len(valid_df) == 0:
        return {}

    metric_keys = (
        "sensitivity",
        "specificity",
        "balanced_accuracy",
        "f1_score",
        "brier_score",
        "expected_calibration_error",
    )
    samples: dict[str, list[float]] = {k: [] for k in metric_keys}
    rng = np.random.default_rng(seed)
    n = len(valid_df)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_df = valid_df.iloc[idx]
        m = compute_clinical_metrics(boot_df)
        for k in metric_keys:
            val = m.get(k)
            if isinstance(val, (int, float)):
                samples[k].append(float(val))

    alpha = (1.0 - ci) / 2.0
    lower_q = alpha * 100.0
    upper_q = (1.0 - alpha) * 100.0
    return {
        k: {
            "low": round(float(np.percentile(vals, lower_q)), 6),
            "high": round(float(np.percentile(vals, upper_q)), 6),
        }
        for k, vals in samples.items()
        if vals
    }


def compute_mcnemar_test(
    y_true: np.ndarray | list[int],
    y_pred_a: np.ndarray | list[int],
    y_pred_b: np.ndarray | list[int],
) -> dict[str, float | int]:
    """Compute exact two-sided McNemar's test comparing two paired classifiers."""
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(y_pred_a, dtype=int)
    pb = np.asarray(y_pred_b, dtype=int)
    if not (yt.shape == pa.shape == pb.shape):
        raise ValueError("y_true, y_pred_a, and y_pred_b must have identical shapes.")

    correct_a = pa == yt
    correct_b = pb == yt
    both_correct = int(np.sum(correct_a & correct_b))
    a_only = int(np.sum(correct_a & (~correct_b)))
    b_only = int(np.sum((~correct_a) & correct_b))
    both_wrong = int(np.sum((~correct_a) & (~correct_b)))

    n_disc = a_only + b_only
    if n_disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n_disc, i) * (0.5**n_disc) for i in range(0, k + 1))
        p_exact = min(1.0, 2.0 * tail)
        chi2_cc = ((abs(a_only - b_only) - 1.0) ** 2) / float(n_disc) if abs(a_only - b_only) >= 1 else 0.0

    return {
        "n_pairs": int(yt.size),
        "both_correct": both_correct,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": both_wrong,
        "chi2_cc": round(float(chi2_cc), 6),
        "p_value_exact": round(float(p_exact), 6),
    }


def compute_stability_metrics(records_df: pd.DataFrame) -> dict[str, float | int]:
    """Compute test-retest agreement across repeated runs per ``case_id``."""
    grouped = records_df.groupby("case_id", sort=False)
    repeated_groups = [grp for _, grp in grouped if len(grp) > 1]
    if not repeated_groups:
        return {
            "n_cases_repeated": 0,
            "primary_hypothesis_exact_agreement": 0.0,
            "biopsy_indicated_agreement": 0.0,
            "risk_level_agreement": 0.0,
            "mean_confidence_std": 0.0,
        }

    hyp_agree: list[float] = []
    biopsy_agree: list[float] = []
    risk_agree: list[float] = []
    conf_stds: list[float] = []

    for grp in repeated_groups:
        hyp_agree.append(1.0 if grp["primary_hypothesis"].nunique(dropna=False) == 1 else 0.0)
        biopsy_agree.append(1.0 if grp["biopsy_indicated"].nunique(dropna=False) == 1 else 0.0)
        risk_agree.append(1.0 if grp["malignancy_risk_level"].nunique(dropna=False) == 1 else 0.0)
        conf_stds.append(float(grp["confidence_score"].astype(float).std(ddof=0)))

    return {
        "n_cases_repeated": len(repeated_groups),
        "primary_hypothesis_exact_agreement": round(float(np.mean(hyp_agree)), 6),
        "biopsy_indicated_agreement": round(float(np.mean(biopsy_agree)), 6),
        "risk_level_agreement": round(float(np.mean(risk_agree)), 6),
        "mean_confidence_std": round(float(np.mean(conf_stds)), 6),
    }


def compute_ablation_delta(
    image_only_metrics: dict[str, Any],
    context_metrics: dict[str, Any],
) -> dict[str, float]:
    """Compute paired deltas (image_plus_context - image_only) for numeric metrics."""
    keys = (
        "refusal_rate",
        "schema_compliance_rate",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "balanced_accuracy",
        "f1_score",
        "auroc",
        "brier_score",
        "expected_calibration_error",
    )
    return {
        key: round(float(context_metrics[key]) - float(image_only_metrics[key]), 6)
        for key in keys
        if image_only_metrics.get(key) is not None and context_metrics.get(key) is not None
    }


def load_records_jsonl(jsonl_path: Path) -> pd.DataFrame:
    """Flatten an EvaluationRecord JSONL file into a tabular DataFrame."""
    rows: list[dict[str, Any]] = []
    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        assessment = rec.get("assessment") or {}
        usage = rec.get("usage") or {}
        valid_schema = bool(rec.get("assessment") is not None and not rec.get("refusal", False))
        rows.append(
            {
                "case_id": rec["case_id"],
                "model": rec["model"],
                "mode": rec["mode"],
                "run_index": int(rec.get("run_index", 0)),
                "refusal": bool(rec.get("refusal", False)),
                "valid_schema": valid_schema,
                "primary_hypothesis": assessment.get("primary_hypothesis"),
                "malignancy_risk_level": assessment.get("malignancy_risk_level"),
                "biopsy_indicated": assessment.get("biopsy_indicated"),
                "y_pred": int(bool(assessment.get("biopsy_indicated", False))) if valid_schema else 0,
                "confidence_score": float(assessment.get("confidence_score", 0.0)) if valid_schema else 0.0,
                "latency_ms": rec.get("latency_ms"),
                "input_tokens": int(usage.get("input_tokens", 0)),
                "output_tokens": int(usage.get("output_tokens", 0)),
                "cache_read_input_tokens": int(usage.get("cache_read_input_tokens", 0)),
            }
        )
    return pd.DataFrame(rows)


def run_synthetic_demo() -> dict[str, Any]:
    """Run metrics computation on a purely synthetic toy dataset."""
    rng = np.random.default_rng(42)
    n_samples = 40
    y_true = rng.integers(0, 2, size=n_samples)
    noise = rng.random(size=n_samples)
    y_pred = np.where(noise > 0.18, y_true, 1 - y_true)
    y_pred_ctx = np.where(noise > 0.10, y_true, 1 - y_true)
    confidence = np.where(y_pred == 1, rng.uniform(0.65, 0.95, n_samples), rng.uniform(0.05, 0.35, n_samples))

    df_image_only = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "confidence_score": confidence,
            "refusal": [i in (3, 17) for i in range(n_samples)],
            "valid_schema": [i != 29 for i in range(n_samples)],
        }
    )
    df_with_context = df_image_only.copy()
    df_with_context["y_pred"] = y_pred_ctx
    df_with_context["refusal"] = False
    df_with_context["valid_schema"] = True

    m_img = compute_clinical_metrics(df_image_only)
    m_ctx = compute_clinical_metrics(df_with_context)
    stability_df = pd.DataFrame(
        {
            "case_id": ["syn-1", "syn-1", "syn-2", "syn-2"],
            "primary_hypothesis": ["Leukoplakia", "Leukoplakia", "Lichen planus", "Lichen planus"],
            "biopsy_indicated": [True, True, False, False],
            "malignancy_risk_level": ["intermediate", "intermediate", "low", "low"],
            "confidence_score": [0.80, 0.82, 0.74, 0.75],
        }
    )

    return {
        "note": "Purely synthetic demonstration output (no clinical or patient data).",
        "image_only": m_img,
        "image_only_bootstrap_95_ci": bootstrap_confidence_intervals(df_image_only, n_bootstrap=200),
        "image_plus_context": m_ctx,
        "ablation_delta": compute_ablation_delta(m_img, m_ctx),
        "mcnemar_ablation_test": compute_mcnemar_test(y_true, y_pred, y_pred_ctx),
        "stability": compute_stability_metrics(stability_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinical AI safety & diagnostic metrics.")
    parser.add_argument("--demo", action="store_true", help="Run on a synthetic toy dataset.")
    parser.add_argument("--predictions", type=Path, default=None, help="JSONL file produced by evaluate_vlm.py.")
    parser.add_argument("--ground-truth", type=Path, default=None, help="CSV with columns case_id,y_true.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for 95%% CI.")
    args = parser.parse_args()

    if args.demo:
        print(json.dumps(run_synthetic_demo(), indent=2))
        return

    if args.predictions is not None and args.ground_truth is not None:
        pred_df = load_records_jsonl(args.predictions)
        gt_df = pd.read_csv(args.ground_truth)
        merged = pred_df.merge(gt_df[["case_id", "y_true"]], on="case_id", how="inner")
        summary: dict[str, Any] = {}
        for mode_name, grp in merged.groupby("mode"):
            summary[str(mode_name)] = {
                "metrics": compute_clinical_metrics(grp),
                "bootstrap_95_ci": bootstrap_confidence_intervals(grp, n_bootstrap=args.bootstrap),
                "stability": compute_stability_metrics(grp),
            }
        print(json.dumps(summary, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
