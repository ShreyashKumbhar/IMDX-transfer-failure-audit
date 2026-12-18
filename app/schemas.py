"""Pydantic request/response schemas enforcing prediction-time feature validation."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import MAX_BATCH_SIZE


class JobPredictRequest(BaseModel):
    """Prediction-time schema containing ONLY the 15 known-at-start columns."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    file_type: str = Field(..., min_length=1, max_length=64)
    size_mb: float = Field(..., gt=0.0, description="File size in MB (> 0).")
    protocol: str = Field(..., min_length=1, max_length=64)
    source: str = Field(..., min_length=1, max_length=64)
    region: str = Field(..., min_length=1, max_length=64)
    job_start_ts: str = Field(..., min_length=10, description="UTC timestamp YYYY-MM-DD HH:MM:SS or ISO-8601.")
    hour_of_day: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    concurrent_jobs: int = Field(..., ge=0)
    queue_depth: int = Field(..., ge=0)
    dest_latency_ms: int = Field(..., ge=0)
    chunk_size_mb: int = Field(..., gt=0)
    quota_warning: int = Field(..., ge=0, le=1)

    @field_validator("job_id", "tenant_id", "file_type", "protocol", "source", "region")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must be a non-empty string.")
        return s

    @field_validator("job_start_ts")
    @classmethod
    def _validate_timestamp(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(
                f"Invalid job_start_ts '{v}'. Expected YYYY-MM-DD HH:MM:SS or ISO-8601 datetime."
            ) from exc
        return v


class ReasonItem(BaseModel):
    feature: str
    contribution: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictResponse(BaseModel):
    job_id: str
    p_fail: float
    decision: int = Field(..., description="1 = ALERT, 0 = OK, -1 = REVIEW")
    decision_label: Literal["ALERT", "OK", "REVIEW"]
    reasons: list[ReasonItem]
    ood_flags: list[str] = Field(default_factory=list)
    model_version: str


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobs: list[JobPredictRequest] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_name: str
    calibrator_name: str
