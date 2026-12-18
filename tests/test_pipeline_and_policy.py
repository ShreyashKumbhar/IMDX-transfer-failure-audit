"""Unit tests for preprocessing, decision policy, OOD detection, explainability, and drift."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.config import ARTIFACTS_DIR, KNOWN_AT_START_COLUMNS, LEAKAGE_COLUMNS
from app.decision import (
    DECISION_ALERT,
    DECISION_OK,
    DECISION_REVIEW,
    OODDetector,
    apply_decision_policy,
    evaluate_decision_cost,
    optimal_alert_threshold,
)
from app.inference import ModelPredictor
from src.drift_report import analyze_batch_drift
from src.preprocessing import engineer_features, strip_non_prediction_columns


def _base_row(**overrides) -> dict:
    row = {
        "job_id": "job_test_001",
        "tenant_id": "tenant_001",
        "file_type": "csv",
        "size_mb": 42.5,
        "protocol": "https",
        "source": "api",
        "region": "us-east-1",
        "job_start_ts": "2026-07-10 14:20:00",
        "hour_of_day": 14,
        "day_of_week": 4,
        "concurrent_jobs": 5,
        "queue_depth": 40,
        "dest_latency_ms": 45,
        "chunk_size_mb": 16,
        "quota_warning": 0,
    }
    row.update(overrides)
    return row


def test_optimal_threshold_math() -> None:
    assert optimal_alert_threshold(20.0, 2.0) == pytest.approx(1.0 / 11.0, rel=1e-6)
    assert optimal_alert_threshold(20.0, 4.0) == pytest.approx(1.0 / 6.0, rel=1e-6)


def test_strip_leakage_columns() -> None:
    row = _base_row()
    for leak in LEAKAGE_COLUMNS:
        row[leak] = 999
    row["failed"] = 1
    df = pd.DataFrame([row])
    clean = strip_non_prediction_columns(df)
    assert list(clean.columns) == KNOWN_AT_START_COLUMNS
    for leak in LEAKAGE_COLUMNS + ["failed"]:
        assert leak not in clean.columns
    feats = engineer_features(df)
    assert "log_size_mb" in feats.columns
    assert "is_night_maint" in feats.columns


def test_ood_detector_and_abstention_policy() -> None:
    ref_stats = json.loads((ARTIFACTS_DIR / "reference_stats.json").read_text(encoding="utf-8"))
    ood = OODDetector.from_reference_stats(ref_stats, train_df=None)

    df = pd.DataFrame(
        [
            _base_row(job_id="in_dist"),
            _base_row(job_id="unseen_proto", protocol="ftp"),
            _base_row(job_id="unseen_chunk", chunk_size_mb=128),
            _base_row(job_id="oor_size", size_mb=95000.0),
            _base_row(job_id="unseen_tenant_borderline", tenant_id="tenant_new_999"),
            _base_row(job_id="unseen_tenant_high_risk", tenant_id="tenant_new_888", quota_warning=1),
        ]
    )
    probs = np.array([0.14, 0.14, 0.14, 0.30, 0.16, 0.42])

    decisions, flags = apply_decision_policy(
        df, probs, ood_detector=ood, threshold=optimal_alert_threshold(), enable_abstention=True
    )
    assert decisions[0] == DECISION_ALERT
    assert decisions[1] == DECISION_REVIEW and "unseen_protocol" in flags[1]
    assert decisions[2] == DECISION_REVIEW and "unseen_chunk_size_mb" in flags[2]
    assert decisions[3] == DECISION_REVIEW and "out_of_range_size_mb" in flags[3]
    assert decisions[4] == DECISION_REVIEW and "unseen_tenant" in flags[4]
    # Unseen tenants unconditionally receive REVIEW even when predicted risk is high
    assert decisions[5] == DECISION_REVIEW and "unseen_tenant" in flags[5]

    # Verify cost accounting
    y_true = np.array([0, 1, 0, 1, 0, 1])
    cost_summary = evaluate_decision_cost(y_true, decisions)
    assert cost_summary["n_review"] == 5
    assert cost_summary["n_alert"] == 1
    assert cost_summary["total_cost"] == pytest.approx(5 * 4.0 + 1 * 2.0)


def test_explanations_are_deterministic_and_real() -> None:
    predictor = ModelPredictor()
    df = pd.DataFrame(
        [
            _base_row(job_id="safe", quota_warning=0, concurrent_jobs=2, queue_depth=10),
            _base_row(job_id="risky", quota_warning=1, concurrent_jobs=19, queue_depth=140, protocol="sftp", file_type="zip"),
        ]
    )
    out1 = predictor.predict_df(df, include_reasons=True)
    out2 = predictor.predict_df(df, include_reasons=True)
    assert out1 == out2
    for item in out1:
        assert len(item["reasons"]) == 3
        feats = [r["feature"] for r in item["reasons"]]
        assert len(set(feats)) == 3
        for r in item["reasons"]:
            assert r["direction"] in {"increases_risk", "decreases_risk"}
            assert isinstance(r["contribution"], float)

    assert out1[1]["p_fail"] > out1[0]["p_fail"]


def test_drift_report_detects_unseen_and_shift() -> None:
    ref_stats = json.loads((ARTIFACTS_DIR / "reference_stats.json").read_text(encoding="utf-8"))
    # Create shifted batch without labels or leakage columns
    rows = [
        _base_row(
            job_id=f"d_{i}",
            tenant_id="tenant_future_001" if i % 5 == 0 else "tenant_001",
            protocol="quic" if i % 4 == 0 else "sftp",
            size_mb=15000.0 + i * 10.0,
            dest_latency_ms=1200 + i,
        )
        for i in range(100)
    ]
    batch_df = pd.DataFrame(rows)
    rep = analyze_batch_drift(batch_df, ref_stats, batch_name="synthetic_shifted")
    assert rep["overall_status"] == "CRITICAL"
    assert "size_mb" in rep["flagged_features"]
    assert "protocol" in rep["flagged_features"]
    assert rep["categorical_drift"]["protocol"]["unseen_count"] == 1
    assert rep["categorical_drift"]["tenant_id"]["unseen_count"] == 1
