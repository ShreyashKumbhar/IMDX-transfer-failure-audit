"""Feature engineering, leakage-safe preprocessing, and training reference statistics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import (
    CATEGORICAL_FEATURES,
    KNOWN_AT_START_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERICAL_FEATURES,
    TIMESTAMP_COL,
    VALID_CHUNK_SIZES,
)

ENGINEERED_NUMERICAL_FEATURES: list[str] = [
    "size_mb",
    "log_size_mb",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "log_latency_ms",
    "chunk_size_mb",
    "quota_warning",
    "n_chunks",
    "log_n_chunks",
    "hour_sin",
    "hour_cos",
    "is_night_maint",
    "is_archive",
    "is_sftp",
    "load_pressure",
    "high_concurrency",
    "high_queue",
    "high_latency",
    "large_file",
]

MODEL_CATEGORICAL_FEATURES: list[str] = list(CATEGORICAL_FEATURES)


def strip_non_prediction_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only known-at-start columns and verify no leakage columns enter features."""
    present_known = [c for c in KNOWN_AT_START_COLUMNS if c in df.columns]
    missing = [c for c in KNOWN_AT_START_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required known-at-start columns: {missing}")
    clean = df[present_known].copy()
    for leak_col in LEAKAGE_COLUMNS:
        if leak_col in clean.columns:
            clean = clean.drop(columns=[leak_col])
    return clean


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, leakage-free domain features from known-at-start inputs."""
    work = strip_non_prediction_columns(df)

    # Parse timestamp strictly to validate/fill hour & day_of_week if needed, never as trend feature
    ts = pd.to_datetime(work[TIMESTAMP_COL], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("Invalid job_start_ts timestamp encountered during preprocessing.")

    size_mb = pd.to_numeric(work["size_mb"], errors="coerce").astype(float)
    dest_latency_ms = pd.to_numeric(work["dest_latency_ms"], errors="coerce").astype(float)
    chunk_size_mb = pd.to_numeric(work["chunk_size_mb"], errors="coerce").astype(float)
    concurrent_jobs = pd.to_numeric(work["concurrent_jobs"], errors="coerce").astype(float)
    queue_depth = pd.to_numeric(work["queue_depth"], errors="coerce").astype(float)
    hour_of_day = pd.to_numeric(work["hour_of_day"], errors="coerce").astype(int)
    day_of_week = pd.to_numeric(work["day_of_week"], errors="coerce").astype(int)
    quota_warning = pd.to_numeric(work["quota_warning"], errors="coerce").astype(int)

    out = pd.DataFrame(index=work.index)
    out["size_mb"] = size_mb
    out["log_size_mb"] = np.log1p(np.clip(size_mb, 0.0, None))
    out["hour_of_day"] = hour_of_day
    out["day_of_week"] = day_of_week
    out["concurrent_jobs"] = concurrent_jobs
    out["queue_depth"] = queue_depth
    out["dest_latency_ms"] = dest_latency_ms
    out["log_latency_ms"] = np.log1p(np.clip(dest_latency_ms, 0.0, None))
    out["chunk_size_mb"] = chunk_size_mb
    out["quota_warning"] = quota_warning

    n_chunks = size_mb / np.clip(chunk_size_mb, 1.0, None)
    out["n_chunks"] = n_chunks
    out["log_n_chunks"] = np.log1p(np.clip(n_chunks, 0.0, None))
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_of_day / 24.0)
    out["is_night_maint"] = hour_of_day.isin([2, 3, 4]).astype(int)
    out["is_archive"] = work["file_type"].astype(str).isin(["zip", "tar.gz"]).astype(int)
    out["is_sftp"] = (work["protocol"].astype(str) == "sftp").astype(int)
    out["load_pressure"] = concurrent_jobs * queue_depth
    out["high_concurrency"] = (concurrent_jobs >= 16).astype(int)
    out["high_queue"] = (queue_depth >= 100).astype(int)
    out["high_latency"] = (dest_latency_ms >= 500).astype(int)
    out["large_file"] = (size_mb >= 1000.0).astype(int)

    for cat in MODEL_CATEGORICAL_FEATURES:
        out[cat] = work[cat].astype(str)

    return out


def build_preprocessor(include_tenant: bool = True) -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for numerical scaling + OHE categoricals."""
    cats = (
        list(MODEL_CATEGORICAL_FEATURES)
        if include_tenant
        else [c for c in MODEL_CATEGORICAL_FEATURES if c != "tenant_id"]
    )
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(ENGINEERED_NUMERICAL_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cats,
            ),
        ],
        remainder="drop",
    )


def map_transformed_feature_to_base(feature_name: str) -> str:
    """Map ColumnTransformer output feature name back to its canonical domain feature."""
    domain_groups = {
        "size_mb": "size_mb",
        "log_size_mb": "size_mb",
        "large_file": "size_mb",
        "dest_latency_ms": "dest_latency_ms",
        "log_latency_ms": "dest_latency_ms",
        "high_latency": "dest_latency_ms",
        "hour_of_day": "hour_of_day",
        "hour_sin": "hour_of_day",
        "hour_cos": "hour_of_day",
        "is_night_maint": "hour_of_day",
        "concurrent_jobs": "concurrent_jobs",
        "high_concurrency": "concurrent_jobs",
        "queue_depth": "queue_depth",
        "high_queue": "queue_depth",
        "chunk_size_mb": "chunk_size_mb",
        "n_chunks": "n_chunks",
        "log_n_chunks": "n_chunks",
        "is_sftp": "protocol",
        "is_archive": "file_type",
    }
    if feature_name.startswith("num__"):
        raw = feature_name[5:]
        return domain_groups.get(raw, raw)
    if feature_name.startswith("cat__"):
        raw = feature_name[5:]
        for cat in sorted(MODEL_CATEGORICAL_FEATURES, key=len, reverse=True):
            prefix = f"{cat}_"
            if raw.startswith(prefix):
                return cat
        return raw
    return feature_name


def compute_reference_stats(train_df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute training-only reference statistics for OOD abstention and drift monitoring.
    Never uses validation or evaluation labels/features.
    """
    clean = strip_non_prediction_columns(train_df)
    numeric_stats: dict[str, Any] = {}
    for col in NUMERICAL_FEATURES:
        vals = pd.to_numeric(clean[col], errors="dropna" if False else "coerce").dropna().to_numpy(dtype=float)
        # Compute 10 quantile bin edges for PSI
        quantiles = np.linspace(0.0, 1.0, 11)
        raw_edges = np.quantile(vals, quantiles)
        # Ensure strictly increasing interior edges or deduplicate safely
        edges = np.unique(raw_edges)
        if len(edges) < 3:
            mid = float(np.mean([vals.min(), vals.max()]))
            edges = np.array([-np.inf, mid, np.inf])
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
        ref_counts, _ = np.histogram(vals, bins=edges)
        ref_props = (ref_counts / max(len(vals), 1)).tolist()

        numeric_stats[col] = {
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "p001": float(np.quantile(vals, 0.001)),
            "p005": float(np.quantile(vals, 0.005)),
            "p01": float(np.quantile(vals, 0.01)),
            "p50": float(np.quantile(vals, 0.50)),
            "p99": float(np.quantile(vals, 0.99)),
            "p995": float(np.quantile(vals, 0.995)),
            "p999": float(np.quantile(vals, 0.999)),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "psi_bin_edges": [float(x) if np.isfinite(x) else ("-inf" if x < 0 else "inf") for x in edges],
            "psi_ref_props": ref_props,
            "missing_rate": float(clean[col].isna().mean()),
            "sample_values": np.random.default_rng(42).choice(
                vals, size=min(5000, len(vals)), replace=False
            ).tolist(),
        }

    categorical_stats: dict[str, Any] = {}
    for col in CATEGORICAL_FEATURES + ["chunk_size_mb"]:
        series = clean[col].astype(str)
        vc = series.value_counts(normalize=True)
        categorical_stats[col] = {
            "known_values": sorted(series.unique().tolist()),
            "proportions": {str(k): float(v) for k, v in vc.items()},
            "missing_rate": float(clean[col].isna().mean()),
        }

    return {
        "n_reference_rows": int(len(clean)),
        "timestamp_min": str(pd.to_datetime(clean[TIMESTAMP_COL]).min()),
        "timestamp_max": str(pd.to_datetime(clean[TIMESTAMP_COL]).max()),
        "valid_chunk_sizes": sorted(VALID_CHUNK_SIZES),
        "numeric": numeric_stats,
        "categorical": categorical_stats,
    }
