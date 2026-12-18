"""Unified classification, probability, confusion-matrix, and cost evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.config import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE
from app.decision import optimal_alert_threshold


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compute discrimination, calibration, thresholded classification, and expected cost metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if threshold is None:
        threshold = optimal_alert_threshold(COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)

    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    exp_cost = float((COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp) / max(len(y), 1))
    # Also report cost under doubled FP cost (FN=20, FP=4 -> t=1/6)
    t_double_fp = optimal_alert_threshold(COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE * 2.0)
    y_pred_double = (p >= t_double_fp).astype(int)
    _, fp2, fn2, _ = confusion_matrix(y, y_pred_double, labels=[0, 1]).ravel()
    exp_cost_double_fp = float((COST_FALSE_NEGATIVE * fn2 + (COST_FALSE_POSITIVE * 2.0) * fp2) / max(len(y), 1))

    # Also report default 0.5 threshold cost to demonstrate why 0.5 fails
    y_pred_05 = (p >= 0.5).astype(int)
    _, fp05, fn05, _ = confusion_matrix(y, y_pred_05, labels=[0, 1]).ravel()
    exp_cost_05 = float((COST_FALSE_NEGATIVE * fn05 + COST_FALSE_POSITIVE * fp05) / max(len(y), 1))

    return {
        "n_samples": int(len(y)),
        "failure_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "alert_rate": float(y_pred.mean()),
        "expected_cost": exp_cost,
        "expected_cost_05_threshold": exp_cost_05,
        "threshold_double_fp": float(t_double_fp),
        "expected_cost_double_fp": exp_cost_double_fp,
        "alert_rate_double_fp": float(y_pred_double.mean()),
    }
