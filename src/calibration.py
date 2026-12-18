"""Probability calibration (Platt scaling, Isotonic regression) and reliability analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def _to_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(probs, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class IdentityCalibrator:
    """No-op calibrator for uniform comparison."""

    name = "uncalibrated"

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "IdentityCalibrator":
        return self

    def predict_proba_1d(self, probs: np.ndarray) -> np.ndarray:
        return np.asarray(probs, dtype=float)


class PlattCalibrator:
    """Sigmoid / Platt scaling fitted on log-odds of a held-out calibration split."""

    name = "platt_sigmoid"

    def __init__(self) -> None:
        self._lr = LogisticRegression(alpha=1e-6, max_iter=1000)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        logits = _to_logit(probs).reshape(-1, 1)
        self._lr.fit(logits, y)
        return self

    def predict_proba_1d(self, probs: np.ndarray) -> np.ndarray:
        logits = _to_logit(probs).reshape(-1, 1)
        return self._lr.predict_proba(logits)[:, 1]


class IsotonicCalibrator:
    """Non-parametric isotonic regression fitted on a held-out calibration split."""

    name = "isotonic"

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(np.asarray(probs, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict_proba_1d(self, probs: np.ndarray) -> np.ndarray:
        return np.asarray(self._iso.predict(np.asarray(probs, dtype=float)), dtype=float)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-width Expected Calibration Error (ECE) over [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def compute_quantile_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-count (quantile) ECE, informative when probabilities concentrate in [0.08, 0.55]."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    ece = 0.0
    n = len(y)
    for idx in bins:
        if len(idx) > 0:
            ece += (len(idx) / n) * abs(float(y[idx].mean()) - float(p[idx].mean()))
    return float(ece)


def evaluate_calibration(
    y_true: np.ndarray,
    probs_by_method: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute Brier, uniform ECE, and quantile ECE for each calibration variant."""
    summary: dict[str, dict[str, float]] = {}
    for method, p in probs_by_method.items():
        summary[method] = {
            "brier_score": float(brier_score_loss(y_true, p)),
            "ece_uniform_10": compute_ece(y_true, p, n_bins=10),
            "ece_quantile_10": compute_quantile_ece(y_true, p, n_bins=10),
            "mean_predicted_prob": float(np.mean(p)),
            "observed_failure_rate": float(np.mean(y_true)),
        }
    return summary


def save_reliability_plot(
    y_true: np.ndarray,
    probs_by_method: dict[str, np.ndarray],
    out_path: Path,
    title: str = "Calibration Reliability Diagram (Untouched June 2026 Eval)",
) -> None:
    """Generate and save a two-panel reliability diagram and probability histogram."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True
    )

    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfectly calibrated")
    colors = {
        "uncalibrated": "#1f77b4",
        "platt_sigmoid": "#d62728",
        "isotonic": "#2ca02c",
    }
    labels = {
        "uncalibrated": "Uncalibrated",
        "platt_sigmoid": "Platt / Sigmoid",
        "isotonic": "Isotonic",
    }

    for method, probs in probs_by_method.items():
        brier = brier_score_loss(y_true, probs)
        ece = compute_ece(y_true, probs, n_bins=10)
        prob_true, prob_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        color = colors.get(method, None)
        lbl = f"{labels.get(method, method)} (Brier={brier:.4f}, ECE={ece:.4f})"
        ax1.plot(prob_pred, prob_true, marker="o", linewidth=1.8, color=color, label=lbl)
        ax2.hist(
            probs,
            bins=25,
            range=(0.0, 0.7),
            alpha=0.35,
            color=color,
            label=labels.get(method, method),
            density=True,
        )

    ax1.set_ylabel("Observed failure frequency")
    ax1.set_xlim(0.0, 0.65)
    ax1.set_ylim(0.0, 0.65)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title(title, fontsize=11, fontweight="bold")

    ax2.set_xlabel("Predicted failure probability")
    ax2.set_ylabel("Density")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
