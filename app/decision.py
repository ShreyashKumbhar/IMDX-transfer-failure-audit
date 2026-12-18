"""Cost-sensitive decision rule and out-of-distribution (OOD) abstention policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    COST_REVIEW,
    UNCERTAIN_HIGH_PROB,
    UNCERTAIN_LOW_PROB,
    UNSEEN_TENANT_POLICY,
    VALID_CHUNK_SIZES,
)

DECISION_ALERT = 1
DECISION_OK = 0
DECISION_REVIEW = -1


def optimal_alert_threshold(
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> float:
    """
    Bayes-optimal threshold minimizing expected cost without abstention:
        E[cost(OK)]    = cost_fn * p
        E[cost(ALERT)] = cost_fp * (1 - p)
    Alert when cost_fp * (1 - p) <= cost_fn * p  <=>  p >= cost_fp / (cost_fn + cost_fp).
    """
    return float(cost_fp / (cost_fn + cost_fp))


@dataclass
class OODDetector:
    """Detects unseen categories, unseen tenants, univariate range violations, and multivariate novelty."""

    known_tenants: set[str]
    known_categories: dict[str, set[str]]
    valid_chunk_sizes: set[int]
    numeric_bounds: dict[str, tuple[float, float]]
    mv_features: list[str]
    mv_mean: np.ndarray
    mv_inv_cov: np.ndarray
    mv_dist_threshold: float

    @classmethod
    def from_reference_stats(
        cls,
        reference_stats: dict[str, Any],
        train_df: pd.DataFrame | None = None,
        mv_quantile: float = 0.995,
    ) -> "OODDetector":
        known_tenants = set(reference_stats["categorical"]["tenant_id"]["known_values"])
        known_categories = {
            col: set(reference_stats["categorical"][col]["known_values"])
            for col in ("file_type", "protocol", "source", "region")
        }
        valid_chunk_sizes = {int(x) for x in reference_stats.get("valid_chunk_sizes", VALID_CHUNK_SIZES)}

        # Use strict training min/max for hard range checks; the Mahalanobis distance captures
        # tail and joint novelty inside that bounding box.
        num_stats = reference_stats["numeric"]
        numeric_bounds = {
            "size_mb": (float(num_stats["size_mb"]["min"]), float(num_stats["size_mb"]["max"])),
            "dest_latency_ms": (float(num_stats["dest_latency_ms"]["min"]), float(num_stats["dest_latency_ms"]["max"])),
            "concurrent_jobs": (float(num_stats["concurrent_jobs"]["min"]), float(num_stats["concurrent_jobs"]["max"])),
            "queue_depth": (float(num_stats["queue_depth"]["min"]), float(num_stats["queue_depth"]["max"])),
            "hour_of_day": (0.0, 23.0),
            "day_of_week": (0.0, 6.0),
        }

        mv_features = ["log_size_mb", "log_latency_ms", "concurrent_jobs", "queue_depth", "log_n_chunks"]
        if train_df is not None:
            mat = cls._extract_mv_matrix(train_df)
            mv_mean = np.mean(mat, axis=0)
            cov = np.cov(mat, rowvar=False) + np.eye(mat.shape[1]) * 1e-6
            mv_inv_cov = np.linalg.inv(cov)
            dists = cls._mahalanobis(mat, mv_mean, mv_inv_cov)
            mv_dist_threshold = float(np.quantile(dists, mv_quantile))
        else:
            mv_info = reference_stats["multivariate_ood"]
            mv_mean = np.array(mv_info["mean"], dtype=float)
            mv_inv_cov = np.array(mv_info["inv_cov"], dtype=float)
            mv_dist_threshold = float(mv_info["threshold"])

        return cls(
            known_tenants=known_tenants,
            known_categories=known_categories,
            valid_chunk_sizes=valid_chunk_sizes,
            numeric_bounds=numeric_bounds,
            mv_features=mv_features,
            mv_mean=mv_mean,
            mv_inv_cov=mv_inv_cov,
            mv_dist_threshold=mv_dist_threshold,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mv_mean.tolist(),
            "inv_cov": self.mv_inv_cov.tolist(),
            "threshold": self.mv_dist_threshold,
            "features": self.mv_features,
        }

    @staticmethod
    def _extract_mv_matrix(df: pd.DataFrame) -> np.ndarray:
        size_mb = pd.to_numeric(df["size_mb"], errors="coerce").to_numpy(dtype=float)
        latency = pd.to_numeric(df["dest_latency_ms"], errors="coerce").to_numpy(dtype=float)
        conc = pd.to_numeric(df["concurrent_jobs"], errors="coerce").to_numpy(dtype=float)
        qdepth = pd.to_numeric(df["queue_depth"], errors="coerce").to_numpy(dtype=float)
        chunk = pd.to_numeric(df["chunk_size_mb"], errors="coerce").to_numpy(dtype=float)

        log_size = np.log1p(np.clip(size_mb, 0.0, None))
        log_lat = np.log1p(np.clip(latency, 0.0, None))
        log_chunks = np.log1p(np.clip(size_mb / np.clip(chunk, 1.0, None), 0.0, None))
        return np.column_stack([log_size, log_lat, conc, qdepth, log_chunks])

    @staticmethod
    def _mahalanobis(mat: np.ndarray, mean: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
        diff = mat - mean
        left = diff @ inv_cov
        sq = np.sum(left * diff, axis=1)
        return np.sqrt(np.clip(sq, 0.0, None))

    def detect_batch(
        self,
        df: pd.DataFrame,
        probs: np.ndarray,
        unseen_tenant_policy: str = UNSEEN_TENANT_POLICY,
        uncertain_low: float = UNCERTAIN_LOW_PROB,
        uncertain_high: float = UNCERTAIN_HIGH_PROB,
    ) -> tuple[np.ndarray, list[list[str]]]:
        """
        Return boolean mask of rows that should abstain to REVIEW, plus per-row OOD flags.
        """
        n = len(df)
        ood_mask = np.zeros(n, dtype=bool)
        flags_per_row: list[list[str]] = [[] for _ in range(n)]

        # 1. Unseen non-tenant categorical values -> always REVIEW
        for col, known in self.known_categories.items():
            vals = df[col].astype(str)
            unseen = ~vals.isin(known)
            if unseen.any():
                ood_mask |= unseen.to_numpy()
                for idx in np.where(unseen.to_numpy())[0]:
                    flags_per_row[idx].append(f"unseen_{col}")

        # Chunk size outside configured choices -> always REVIEW
        chunk_vals = pd.to_numeric(df["chunk_size_mb"], errors="coerce")
        bad_chunk = (~chunk_vals.isin(self.valid_chunk_sizes)).to_numpy()
        if bad_chunk.any():
            ood_mask |= bad_chunk
            for idx in np.where(bad_chunk)[0]:
                flags_per_row[idx].append("unseen_chunk_size_mb")

        # 2. Univariate out-of-range numerical features -> always REVIEW
        for col, (lo, hi) in self.numeric_bounds.items():
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            oor = np.isnan(vals) | (vals < lo) | (vals > hi)
            if oor.any():
                ood_mask |= oor
                for idx in np.where(oor)[0]:
                    flags_per_row[idx].append(f"out_of_range_{col}")

        # 3. Multivariate Mahalanobis novelty -> REVIEW for extreme combinations inside hyperrectangle
        mat = self._extract_mv_matrix(df)
        dists = self._mahalanobis(mat, self.mv_mean, self.mv_inv_cov)
        mv_ood = np.isnan(dists) | (dists > self.mv_dist_threshold)
        if mv_ood.any():
            ood_mask |= mv_ood
            for idx in np.where(mv_ood)[0]:
                flags_per_row[idx].append("multivariate_novelty")

        # 4. Unseen tenant policy: unconditionally route unseen tenants to REVIEW by default
        unseen_tenant = (~df["tenant_id"].astype(str).isin(self.known_tenants)).to_numpy()
        if unseen_tenant.any():
            if unseen_tenant_policy == "uncertain":
                tenant_review = unseen_tenant & (probs >= uncertain_low) & (probs <= uncertain_high)
            else:
                tenant_review = unseen_tenant
            ood_mask |= tenant_review
            for idx in np.where(unseen_tenant)[0]:
                flags_per_row[idx].append(
                    "unseen_tenant" if tenant_review[idx] else "unseen_tenant_high_confidence"
                )

        return ood_mask, flags_per_row


def apply_decision_policy(
    df: pd.DataFrame,
    probs: np.ndarray,
    ood_detector: OODDetector | None = None,
    threshold: float | None = None,
    enable_abstention: bool = True,
    unseen_tenant_policy: str = UNSEEN_TENANT_POLICY,
) -> tuple[np.ndarray, list[list[str]]]:
    """
    Apply cost-sensitive threshold + OOD abstention policy.
    Returns decisions in {1 (ALERT), 0 (OK), -1 (REVIEW)} and per-row OOD flags.
    """
    if threshold is None:
        threshold = optimal_alert_threshold()

    decisions = np.where(probs >= threshold, DECISION_ALERT, DECISION_OK).astype(int)
    flags_per_row: list[list[str]] = [[] for _ in range(len(df))]

    if enable_abstention and ood_detector is not None:
        ood_mask, flags_per_row = ood_detector.detect_batch(
            df,
            probs,
            unseen_tenant_policy=unseen_tenant_policy,
        )
        decisions[ood_mask] = DECISION_REVIEW

    return decisions, flags_per_row


def evaluate_decision_cost(
    y_true: np.ndarray,
    decisions: np.ndarray,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
    cost_review: float = COST_REVIEW,
) -> dict[str, Any]:
    """Calculate detailed cost and confusion breakdown for decisions in {1, 0, -1}."""
    y = np.asarray(y_true, dtype=int)
    d = np.asarray(decisions, dtype=int)

    n = len(y)
    review_mask = d == DECISION_REVIEW
    alert_mask = d == DECISION_ALERT
    ok_mask = d == DECISION_OK

    fn = int(((y == 1) & ok_mask).sum())
    fp = int(((y == 0) & alert_mask).sum())
    tp = int(((y == 1) & alert_mask).sum())
    tn = int(((y == 0) & ok_mask).sum())
    n_review = int(review_mask.sum())

    total_cost = cost_fn * fn + cost_fp * fp + cost_review * n_review
    review_fail_rate = float(y[review_mask].mean()) if n_review > 0 else 0.0

    return {
        "n_total": int(n),
        "n_alert": int(alert_mask.sum()),
        "n_ok": int(ok_mask.sum()),
        "n_review": n_review,
        "review_rate": float(n_review / max(n, 1)),
        "review_failure_rate": review_fail_rate,
        "alert_rate": float(alert_mask.sum() / max(n, 1)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total_cost": float(total_cost),
        "expected_cost_per_job": float(total_cost / max(n, 1)),
    }
