"""Central configuration and domain constants for IMDX failure prediction."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
MODEL_VERSION: str = os.getenv("MODEL_VERSION", "1.0.0")

DATA_PATH: Path = Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "train.csv")))
if not DATA_PATH.is_absolute():
    DATA_PATH = PROJECT_ROOT / DATA_PATH

ARTIFACTS_DIR: Path = Path(os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")))
if not ARTIFACTS_DIR.is_absolute():
    ARTIFACTS_DIR = PROJECT_ROOT / ARTIFACTS_DIR

REPORTS_DIR: Path = Path(os.getenv("REPORTS_DIR", str(PROJECT_ROOT / "reports")))
if not REPORTS_DIR.is_absolute():
    REPORTS_DIR = PROJECT_ROOT / REPORTS_DIR

FIGURES_DIR: Path = REPORTS_DIR / "figures"
DRIFT_REPORTS_DIR: Path = REPORTS_DIR / "drift"

# Cost matrix
COST_FALSE_NEGATIVE: float = float(os.getenv("COST_FALSE_NEGATIVE", "20.0"))
COST_FALSE_POSITIVE: float = float(os.getenv("COST_FALSE_POSITIVE", "2.0"))
COST_REVIEW: float = float(os.getenv("COST_REVIEW", "4.0"))

# OOD / Abstention configuration
UNSEEN_TENANT_POLICY: str = os.getenv("UNSEEN_TENANT_POLICY", "always")
UNCERTAIN_LOW_PROB: float = float(os.getenv("UNCERTAIN_LOW_PROB", "0.05"))
UNCERTAIN_HIGH_PROB: float = float(os.getenv("UNCERTAIN_HIGH_PROB", "0.22"))

# Drift thresholds
DRIFT_PSI_WARN: float = float(os.getenv("DRIFT_PSI_WARN", "0.10"))
DRIFT_PSI_CRIT: float = float(os.getenv("DRIFT_PSI_CRIT", "0.25"))
DRIFT_KS_ALPHA: float = float(os.getenv("DRIFT_KS_ALPHA", "0.01"))

MAX_BATCH_SIZE: int = int(os.getenv("MAX_BATCH_SIZE", "1000"))

# Feature schema definitions
ID_COL = "job_id"
TIMESTAMP_COL = "job_start_ts"
TARGET_COL = "failed"

LEAKAGE_COLUMNS: list[str] = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code",
]

LEAKAGE_JUSTIFICATIONS: dict[str, str] = {
    "actual_duration_s": (
        "Measures total elapsed transfer time after the job finishes or fails; "
        "unknown when the job starts."
    ),
    "retry_count": (
        "Counts transfer retries executed during job execution (0 for all succeeded "
        "jobs, 1-5 for all failed jobs); unavailable at job start."
    ),
    "partial_bytes_transferred": (
        "Records bytes transferred before failure or completion (~100% of size_mb on "
        "success vs <90% on failure); only observed post-execution."
    ),
    "error_code": (
        "Populated only when a transfer terminates in failure (empty/NaN for all "
        "succeeded jobs); directly encodes the target outcome."
    ),
}

KNOWN_AT_START_COLUMNS: list[str] = [
    "job_id",
    "tenant_id",
    "file_type",
    "size_mb",
    "protocol",
    "source",
    "region",
    "job_start_ts",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
]

CATEGORICAL_FEATURES: list[str] = [
    "tenant_id",
    "file_type",
    "protocol",
    "source",
    "region",
]

NUMERICAL_FEATURES: list[str] = [
    "size_mb",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
]

VALID_CHUNK_SIZES: set[int] = {4, 8, 16, 32, 64}
