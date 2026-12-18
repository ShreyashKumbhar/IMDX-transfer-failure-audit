"""Latency benchmark for POST /predict/batch with 1,000 representative records."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.config import DATA_PATH, KNOWN_AT_START_COLUMNS, RANDOM_SEED, REPORTS_DIR
from app.main import app


def build_sample_payload(n_rows: int = 1000) -> dict[str, Any]:
    """Load 1,000 representative rows from train.csv (or generate synthetic if missing)."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)[KNOWN_AT_START_COLUMNS]
        sample = df.sample(n=min(n_rows, len(df)), random_state=RANDOM_SEED)
        if len(sample) < n_rows:
            sample = df.sample(n=n_rows, replace=True, random_state=RANDOM_SEED)
    else:
        rng = np.random.default_rng(RANDOM_SEED)
        sample = pd.DataFrame(
            {
                "job_id": [f"bench_{i:05d}" for i in range(n_rows)],
                "tenant_id": [f"tenant_{rng.integers(1, 61):03d}" for _ in range(n_rows)],
                "file_type": rng.choice(["csv", "parquet", "json", "zip"], size=n_rows),
                "size_mb": np.round(rng.lognormal(mean=3.5, sigma=1.5, size=n_rows), 2),
                "protocol": rng.choice(["https", "sftp", "s3", "gcs", "azure-blob"], size=n_rows),
                "source": rng.choice(["api", "upload", "scheduled", "partner-push"], size=n_rows),
                "region": rng.choice(["eu-west-1", "us-east-1", "ap-southeast-1"], size=n_rows),
                "job_start_ts": ["2026-07-05 14:30:00"] * n_rows,
                "hour_of_day": rng.integers(0, 24, size=n_rows),
                "day_of_week": rng.integers(0, 7, size=n_rows),
                "concurrent_jobs": rng.integers(0, 21, size=n_rows),
                "queue_depth": rng.integers(0, 151, size=n_rows),
                "dest_latency_ms": rng.integers(5, 500, size=n_rows),
                "chunk_size_mb": rng.choice([4, 8, 16, 32, 64], size=n_rows),
                "quota_warning": rng.choice([0, 1], p=[0.92, 0.08], size=n_rows),
            }
        )
    return {"jobs": sample.to_dict(orient="records")}


def run_benchmark(n_runs: int = 5, batch_size: int = 1000) -> dict[str, Any]:
    payload = build_sample_payload(batch_size)
    latencies_ms: list[float] = []

    with TestClient(app) as client:
        # Warmup request
        warm = client.post("/predict/batch", json=payload)
        warm.raise_for_status()

        for _ in range(n_runs):
            t0 = time.perf_counter()
            resp = client.post("/predict/batch", json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            data = resp.json()
            assert data["count"] == batch_size
            latencies_ms.append(elapsed_ms)

    result = {
        "endpoint": "POST /predict/batch",
        "batch_size": batch_size,
        "includes_top3_explanations": True,
        "n_runs": n_runs,
        "latencies_ms": [round(x, 2) for x in latencies_ms],
        "mean_ms": round(float(np.mean(latencies_ms)), 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "max_ms": round(float(np.max(latencies_ms)), 2),
        "target_under_2000ms": bool(np.max(latencies_ms) < 2000.0),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "transport": "FastAPI TestClient (in-process ASGI, includes JSON serialization/validation + top-3 explanations)",
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "benchmark.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_benchmark()
