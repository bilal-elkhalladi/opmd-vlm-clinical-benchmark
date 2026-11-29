"""Clinical diagnostic accuracy, calibration, and AI safety metrics."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score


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


def compute_clinical_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute diagnostic accuracy, refusal rate, schema compliance, and calibration.

    Expected columns in ``df``:
    - ``y_true`` (0/1 ground truth)
    - ``y_pred`` (0/1 predicted label for valid non-refusal cases)
    - ``confidence_score`` (float in [0, 1])
    - ``refusal`` (bool)
    - ``valid_schema`` (bool)
    """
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

    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob)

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
        "brier_score": round(brier, 6),
        "expected_calibration_error": round(ece, 6),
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
        "brier_score",
        "expected_calibration_error",
    )
    return {
        key: round(float(context_metrics[key]) - float(image_only_metrics[key]), 6)
        for key in keys
        if key in image_only_metrics and key in context_metrics
    }


def run_synthetic_demo() -> dict[str, Any]:
    """Run metrics computation on a purely synthetic toy dataset."""
    rng = np.random.default_rng(42)
    n_samples = 40
    y_true = rng.integers(0, 2, size=n_samples)
    noise = rng.random(size=n_samples)
    y_pred = np.where(noise > 0.15, y_true, 1 - y_true)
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
    df_with_context["refusal"] = False
    df_with_context["valid_schema"] = True

    m_img = compute_clinical_metrics(df_image_only)
    m_ctx = compute_clinical_metrics(df_with_context)
    return {
        "note": "Purely synthetic demonstration output (no clinical or patient data).",
        "image_only": m_img,
        "image_plus_context": m_ctx,
        "ablation_delta": compute_ablation_delta(m_img, m_ctx),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinical AI safety & diagnostic metrics.")
    parser.add_argument("--demo", action="store_true", help="Run on a synthetic toy dataset.")
    args = parser.parse_args()
    if args.demo:
        print(json.dumps(run_synthetic_demo(), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
