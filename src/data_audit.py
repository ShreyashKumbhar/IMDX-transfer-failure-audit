"""Data audit, leakage analysis, and isolated leakage experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import (
    CATEGORICAL_FEATURES,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DATA_PATH,
    ID_COL,
    LEAKAGE_COLUMNS,
    LEAKAGE_JUSTIFICATIONS,
    NUMERICAL_FEATURES,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET_COL,
    TIMESTAMP_COL,
)


def compute_expected_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = COST_FALSE_POSITIVE / (COST_FALSE_NEGATIVE + COST_FALSE_POSITIVE),
) -> float:
    """Compute average per-job cost under the 20:2 FN/FP matrix without abstention."""
    decisions = (y_prob >= threshold).astype(int)
    fn = int(((y_true == 1) & (decisions == 0)).sum())
    fp = int(((y_true == 0) & (decisions == 1)).sum())
    return float((COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp) / len(y_true))


def audit_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Run comprehensive structural, leakage, and temporal audit on train.csv."""
    ts = pd.to_datetime(df[TIMESTAMP_COL])
    job_num = df[ID_COL].str.replace("job_", "", regex=False).astype(int)

    hour_matches = bool((df["hour_of_day"] == ts.dt.hour).all())
    dow_matches = bool((df["day_of_week"] == ts.dt.day_of_week).all())

    expected_bytes = df["size_mb"] * 1024.0 * 1024.0
    byte_ratio = df["partial_bytes_transferred"] / expected_bytes.replace(0, np.nan)
    ok_mask = df[TARGET_COL] == 0
    fail_mask = df[TARGET_COL] == 1

    leakage_diagnostics = {
        "excluded_columns": LEAKAGE_COLUMNS,
        "justifications": LEAKAGE_JUSTIFICATIONS,
        "empirical_signals": {
            "error_code_missing_when_ok_rate": float(df.loc[ok_mask, "error_code"].isna().mean()),
            "error_code_present_when_failed_rate": float(df.loc[fail_mask, "error_code"].notna().mean()),
            "retry_count_zero_when_ok_rate": float((df.loc[ok_mask, "retry_count"] == 0).mean()),
            "retry_count_positive_when_failed_rate": float((df.loc[fail_mask, "retry_count"] > 0).mean()),
            "partial_bytes_ratio_ok_min": float(byte_ratio[ok_mask].min()),
            "partial_bytes_ratio_ok_max": float(byte_ratio[ok_mask].max()),
            "partial_bytes_ratio_failed_max": float(byte_ratio[fail_mask].max()),
            "actual_duration_s_failed_max": int(df.loc[fail_mask, "actual_duration_s"].max()),
            "actual_duration_s_ok_median": float(df.loc[ok_mask, "actual_duration_s"].median()),
            "actual_duration_s_failed_median": float(df.loc[fail_mask, "actual_duration_s"].median()),
        },
        "indirect_leakage_checks": {
            "job_id_corr_with_timestamp": float(job_num.corr(ts.astype("int64") / 1e9)),
            "job_id_corr_with_target": float(job_num.corr(df[TARGET_COL])),
            "is_timestamp_sorted": bool(ts.is_monotonic_increasing),
            "hour_of_day_matches_ts": hour_matches,
            "day_of_week_matches_ts": dow_matches,
        },
    }

    missing = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    numeric_summary = {}
    for col in NUMERICAL_FEATURES:
        s = df[col]
        numeric_summary[col] = {
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "p50": float(s.median()),
            "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std()),
        }

    categorical_summary = {}
    for col in CATEGORICAL_FEATURES:
        vc = df[col].value_counts()
        rates = df.groupby(col)[TARGET_COL].mean()
        categorical_summary[col] = {
            "nunique": int(df[col].nunique()),
            "min_count": int(vc.min()),
            "max_count": int(vc.max()),
            "min_fail_rate": float(rates.min()),
            "max_fail_rate": float(rates.max()),
        }

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "duplicate_job_ids": int(df[ID_COL].duplicated().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "target_positive_count": int(df[TARGET_COL].sum()),
        "target_failure_rate": float(df[TARGET_COL].mean()),
        "timestamp_min": str(ts.min()),
        "timestamp_max": str(ts.max()),
        "missing_values": missing,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "leakage_diagnostics": leakage_diagnostics,
    }


def run_leakage_experiment(df: pd.DataFrame) -> dict[str, Any]:
    """
    Intentionally invalid experiment demonstrating the effect of post-completion
    leakage features on a chronological split (train Jan-Apr, eval Jun).
    Results are strictly isolated from production artifacts.
    """
    ts = pd.to_datetime(df[TIMESTAMP_COL])
    train_df = df[ts < "2026-05-01"].copy()
    eval_df = df[ts >= "2026-06-01"].copy()

    y_train = train_df[TARGET_COL].values
    y_eval = eval_df[TARGET_COL].values

    safe_num = list(NUMERICAL_FEATURES)
    safe_cat = list(CATEGORICAL_FEATURES)

    # 1. Legitimate known-at-start model
    safe_pre = ColumnTransformer(
        [
            ("num", StandardScaler(), safe_num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), safe_cat),
        ]
    )
    X_tr_safe = safe_pre.fit_transform(train_df[safe_num + safe_cat])
    X_ev_safe = safe_pre.transform(eval_df[safe_num + safe_cat])
    clf_safe = HistGradientBoostingClassifier(
        max_iter=150, max_depth=5, min_samples_leaf=50, random_state=RANDOM_SEED
    )
    clf_safe.fit(X_tr_safe, y_train)
    p_safe = clf_safe.predict_proba(X_ev_safe)[:, 1]

    # 2. Subtle-only leaky model (actual_duration_s + partial_bytes_transferred, no error_code/retry_count)
    subtle_df_tr = train_df.copy()
    subtle_df_ev = eval_df.copy()
    for part in (subtle_df_tr, subtle_df_ev):
        part["bytes_completion_ratio"] = part["partial_bytes_transferred"] / (
            part["size_mb"].clip(lower=1e-6) * 1024.0 * 1024.0
        )
    subtle_num = safe_num + ["actual_duration_s", "partial_bytes_transferred", "bytes_completion_ratio"]
    subtle_pre = ColumnTransformer(
        [
            ("num", StandardScaler(), subtle_num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), safe_cat),
        ]
    )
    X_tr_sub = subtle_pre.fit_transform(subtle_df_tr[subtle_num + safe_cat])
    X_ev_sub = subtle_pre.transform(subtle_df_ev[subtle_num + safe_cat])
    clf_sub = HistGradientBoostingClassifier(
        max_iter=150, max_depth=5, min_samples_leaf=50, random_state=RANDOM_SEED
    )
    clf_sub.fit(X_tr_sub, y_train)
    p_sub = clf_sub.predict_proba(X_ev_sub)[:, 1]

    # 3. Full leaky model (all 4 post-completion columns)
    full_df_tr = subtle_df_tr.copy()
    full_df_ev = subtle_df_ev.copy()
    full_df_tr["error_code"] = full_df_tr["error_code"].fillna("NONE")
    full_df_ev["error_code"] = full_df_ev["error_code"].fillna("NONE")
    full_num = subtle_num + ["retry_count"]
    full_cat = safe_cat + ["error_code"]
    full_pre = ColumnTransformer(
        [
            ("num", StandardScaler(), full_num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), full_cat),
        ]
    )
    X_tr_full = full_pre.fit_transform(full_df_tr[full_num + full_cat])
    X_ev_full = full_pre.transform(full_df_ev[full_num + full_cat])
    clf_full = HistGradientBoostingClassifier(
        max_iter=150, max_depth=5, min_samples_leaf=50, random_state=RANDOM_SEED
    )
    clf_full.fit(X_tr_full, y_train)
    p_full = clf_full.predict_proba(X_ev_full)[:, 1]

    def _metrics(probs: np.ndarray) -> dict[str, float]:
        return {
            "roc_auc": float(roc_auc_score(y_eval, probs)),
            "pr_auc": float(average_precision_score(y_eval, probs)),
            "brier": float(brier_score_loss(y_eval, probs)),
            "expected_cost_opt_threshold": compute_expected_cost(y_eval, probs),
        }

    return {
        "experiment_status": "INVALID_LEAKY_EXPERIMENT_ISOLATED_FROM_PRODUCTION",
        "evaluation_split": "Time-based June 2026 (n=6743)",
        "legitimate_known_at_start": _metrics(p_safe),
        "leaky_subtle_duration_and_bytes": _metrics(p_sub),
        "leaky_all_four_columns": _metrics(p_full),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    audit = audit_dataset(df)
    leakage_exp = run_leakage_experiment(df)
    report = {"audit": audit, "leakage_experiment": leakage_exp}

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "data_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved data audit report to {out_path}")
    print(json.dumps(leakage_exp, indent=2))


if __name__ == "__main__":
    main()
