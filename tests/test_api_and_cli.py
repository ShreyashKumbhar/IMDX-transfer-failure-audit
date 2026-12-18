"""Integration tests for FastAPI endpoints and `scripts.predict` future CSV CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from scripts.predict import predict_csv


def _valid_payload(**overrides) -> dict:
    payload = {
        "job_id": "job_api_001",
        "tenant_id": "tenant_012",
        "file_type": "parquet",
        "size_mb": 128.5,
        "protocol": "s3",
        "source": "api",
        "region": "eu-west-1",
        "job_start_ts": "2026-07-15 03:20:00",
        "hour_of_day": 3,
        "day_of_week": 2,
        "concurrent_jobs": 8,
        "queue_depth": 65,
        "dest_latency_ms": 48,
        "chunk_size_mb": 16,
        "quota_warning": 0,
    }
    payload.update(overrides)
    return payload


def test_health_and_single_predict() -> None:
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        r = client.post("/predict", json=_valid_payload())
        assert r.status_code == 200
        body = r.json()
        assert set(["p_fail", "decision", "reasons", "model_version"]).issubset(body.keys())
        assert 0.0 <= body["p_fail"] <= 1.0
        assert body["decision"] in {-1, 0, 1}
        assert len(body["reasons"]) == 3


def test_unseen_inputs_route_to_review_not_422() -> None:
    with TestClient(app) as client:
        for override in (
            {"tenant_id": "tenant_unseen_xyz", "size_mb": 20.0, "protocol": "https"},
            {"tenant_id": "tenant_unseen_high_risk", "quota_warning": 1, "concurrent_jobs": 20, "protocol": "sftp", "size_mb": 5000.0},
            {"protocol": "ftp"},
            {"file_type": "avro"},
            {"size_mb": 120000.0},
        ):
            r = client.post("/predict", json=_valid_payload(**override))
            assert r.status_code == 200
            assert r.json()["decision"] == -1


def test_invalid_inputs_and_leakage_return_422() -> None:
    with TestClient(app) as client:
        # Negative file size
        assert client.post("/predict", json=_valid_payload(size_mb=-5.0)).status_code == 422
        # Hour out of range
        assert client.post("/predict", json=_valid_payload(hour_of_day=24)).status_code == 422
        # Quota warning invalid
        assert client.post("/predict", json=_valid_payload(quota_warning=2)).status_code == 422
        # Missing required field
        bad = _valid_payload()
        del bad["protocol"]
        assert client.post("/predict", json=bad).status_code == 422
        # Leakage column rejected
        assert client.post("/predict", json=_valid_payload(error_code="TIMEOUT")).status_code == 422
        assert client.post("/predict", json=_valid_payload(retry_count=2)).status_code == 422


def test_batch_predict_and_limit() -> None:
    with TestClient(app) as client:
        jobs = [_valid_payload(job_id=f"batch_{i}") for i in range(10)]
        r = client.post("/predict/batch", json={"jobs": jobs})
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 10
        assert [p["job_id"] for p in body["predictions"]] == [f"batch_{i}" for i in range(10)]

        # >1000 jobs must fail validation with 422
        too_many = [_valid_payload(job_id=f"b_{i}") for i in range(1001)]
        assert client.post("/predict/batch", json={"jobs": too_many}).status_code == 422


def test_future_cli_predict_consistency_and_edge_cases(tmp_path: Path) -> None:
    rows = [
        _valid_payload(job_id="f_normal", job_start_ts="2026-07-02 10:00:00", hour_of_day=10, day_of_week=3),
        _valid_payload(job_id="f_unseen_tenant", tenant_id="tenant_future_999", job_start_ts="2026-08-01 11:00:00"),
        _valid_payload(job_id="f_unseen_cat", protocol="rsync", file_type="orc", job_start_ts="2026-09-10 15:00:00"),
        _valid_payload(job_id="f_oor_num", size_mb=85000.0, dest_latency_ms=12000, job_start_ts="2026-10-01 02:00:00"),
    ]
    in_csv = tmp_path / "future.csv"
    out_csv = tmp_path / "pred.csv"
    pd.DataFrame(rows).to_csv(in_csv, index=False)

    out_df = predict_csv(in_csv, out_csv)
    assert list(out_df.columns) == ["job_id", "p_fail", "decision"]
    assert out_df["job_id"].tolist() == ["f_normal", "f_unseen_tenant", "f_unseen_cat", "f_oor_num"]
    assert set(out_df["decision"].unique()).issubset({-1, 0, 1})
    assert out_df.loc[out_df["job_id"] == "f_unseen_tenant", "decision"].iloc[0] == -1
    assert out_df.loc[out_df["job_id"] == "f_unseen_cat", "decision"].iloc[0] == -1
    assert out_df.loc[out_df["job_id"] == "f_oor_num", "decision"].iloc[0] == -1

    # Verify CLI and API match identically
    with TestClient(app) as client:
        api_resp = client.post("/predict/batch", json={"jobs": rows}).json()["predictions"]
    for i, pred in enumerate(api_resp):
        assert pred["job_id"] == out_df.iloc[i]["job_id"]
        assert pred["p_fail"] == out_df.iloc[i]["p_fail"]
        assert pred["decision"] == int(out_df.iloc[i]["decision"])
