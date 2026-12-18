"""Realistic validation splits: random baseline, time-based, tenant-grouped, and strict future-like."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from app.config import RANDOM_SEED, TARGET_COL, TIMESTAMP_COL


@dataclass(frozen=True)
class SplitBundle:
    """Container for a train / calibration / evaluation split."""

    name: str
    description: str
    train_df: pd.DataFrame
    cal_df: pd.DataFrame | None
    eval_df: pd.DataFrame

    def metadata(self) -> dict[str, Any]:
        def _span(frame: pd.DataFrame | None) -> dict[str, Any] | None:
            if frame is None:
                return None
            ts = pd.to_datetime(frame[TIMESTAMP_COL])
            return {
                "n_rows": int(len(frame)),
                "n_tenants": int(frame["tenant_id"].nunique()),
                "failure_rate": float(frame[TARGET_COL].mean()),
                "start_ts": str(ts.min()),
                "end_ts": str(ts.max()),
            }

        return {
            "name": self.name,
            "description": self.description,
            "train": _span(self.train_df),
            "calibration": _span(self.cal_df),
            "evaluation": _span(self.eval_df),
        }


def get_random_split(df: pd.DataFrame, seed: int = RANDOM_SEED) -> SplitBundle:
    """Stratified 80/20 random split (baseline showing optimistic leakage across time & tenants)."""
    tr, ev = train_test_split(
        df,
        test_size=0.20,
        stratify=df[TARGET_COL],
        random_state=seed,
    )
    return SplitBundle(
        name="random_80_20",
        description="Stratified 80/20 random split (temporal and tenant overlap present).",
        train_df=tr.reset_index(drop=True),
        cal_df=None,
        eval_df=ev.reset_index(drop=True),
    )


def get_time_split(df: pd.DataFrame) -> SplitBundle:
    """
    Chronological split:
      - Train:       2026-01-01 to 2026-04-30 (4 months)
      - Calibration: 2026-05-01 to 2026-05-31 (1 month)
      - Evaluation:  2026-06-01 to 2026-06-30 (1 month, strictly untouched during tuning/calibration)
    """
    ts = pd.to_datetime(df[TIMESTAMP_COL])
    tr = df[ts < "2026-05-01"].sort_values(TIMESTAMP_COL).reset_index(drop=True)
    cal = df[(ts >= "2026-05-01") & (ts < "2026-06-01")].sort_values(TIMESTAMP_COL).reset_index(drop=True)
    ev = df[ts >= "2026-06-01"].sort_values(TIMESTAMP_COL).reset_index(drop=True)
    return SplitBundle(
        name="time_chronological",
        description="Train Jan-Apr 2026, Calibrate May 2026, Evaluate June 2026.",
        train_df=tr,
        cal_df=cal,
        eval_df=ev,
    )


def get_tenant_grouped_folds(
    df: pd.DataFrame, n_splits: int = 5
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """5-fold StratifiedGroupKFold grouped by tenant_id (zero tenant overlap per fold)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for tr_idx, ev_idx in sgkf.split(df, df[TARGET_COL], df["tenant_id"]):
        folds.append(
            (
                df.iloc[tr_idx].reset_index(drop=True),
                df.iloc[ev_idx].reset_index(drop=True),
            )
        )
    return folds


def get_future_like_split(
    df: pd.DataFrame, unseen_tenant_fraction: float = 0.20, seed: int = RANDOM_SEED
) -> SplitBundle:
    """
    Strict combined chronological + unseen-tenant evaluation:
      - Train:       Jan-Apr 2026 on 48 seen tenants
      - Calibration: May 2026 on the same 48 seen tenants
      - Evaluation:  June 2026 on 12 completely unseen tenants
    """
    tenants = np.array(sorted(df["tenant_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(tenants)
    n_unseen = max(1, int(round(len(tenants) * unseen_tenant_fraction)))
    unseen_tenants = set(tenants[:n_unseen].tolist())
    seen_tenants = set(tenants[n_unseen:].tolist())

    ts = pd.to_datetime(df[TIMESTAMP_COL])
    tr = df[(ts < "2026-05-01") & (df["tenant_id"].isin(seen_tenants))].sort_values(TIMESTAMP_COL).reset_index(drop=True)
    cal = df[(ts >= "2026-05-01") & (ts < "2026-06-01") & (df["tenant_id"].isin(seen_tenants))].sort_values(TIMESTAMP_COL).reset_index(drop=True)
    ev = df[(ts >= "2026-06-01") & (df["tenant_id"].isin(unseen_tenants))].sort_values(TIMESTAMP_COL).reset_index(drop=True)

    return SplitBundle(
        name="future_like_time_and_tenant",
        description=(
            f"Train Jan-Apr on {len(seen_tenants)} tenants, Calibrate May on seen tenants, "
            f"Evaluate June on {len(unseen_tenants)} unseen tenants."
        ),
        train_df=tr,
        cal_df=cal,
        eval_df=ev,
    )
