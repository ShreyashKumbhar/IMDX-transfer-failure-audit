"""Standalone unlabeled drift monitoring report comparing batches to training reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from app.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DRIFT_KS_ALPHA,
    DRIFT_PSI_CRIT,
    DRIFT_PSI_WARN,
    DRIFT_REPORTS_DIR,
    NUMERICAL_FEATURES,
    TIMESTAMP_COL,
)


def _decode_edges(raw_edges: list[Any]) -> np.ndarray:
    decoded = []
    for val in raw_edges:
        if val == "-inf":
            decoded.append(-np.inf)
        elif val == "inf":
            decoded.append(np.inf)
        else:
            decoded.append(float(val))
    return np.array(decoded, dtype=float)


def compute_psi(ref_props: np.ndarray, cur_props: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Population Stability Index between two aligned probability histograms."""
    ref = np.clip(ref_props, eps, None)
    cur = np.clip(cur_props, eps, None)
    ref = ref / ref.sum()
    cur = cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def analyze_batch_drift(
    batch_df: pd.DataFrame,
    reference_stats: dict[str, Any],
    batch_name: str = "batch",
    psi_warn: float = DRIFT_PSI_WARN,
    psi_crit: float = DRIFT_PSI_CRIT,
    ks_alpha: float = DRIFT_KS_ALPHA,
) -> dict[str, Any]:
    """Compare an unlabeled batch against training reference distributions."""
    n_rows = int(len(batch_df))
    if n_rows == 0:
        raise ValueError("Cannot compute drift on an empty batch.")

    numeric_results: dict[str, Any] = {}
    categorical_results: dict[str, Any] = {}
    flagged_features: list[str] = []
    overall_status = "OK"

    def _escalate(status: str) -> None:
        nonlocal overall_status
        order = {"OK": 0, "WARNING": 1, "CRITICAL": 2}
        if order[status] > order[overall_status]:
            overall_status = status

    # 1. Numerical features: PSI, KS test, mean/quantile shifts, missing delta
    for col in NUMERICAL_FEATURES:
        ref = reference_stats["numeric"][col]
        if col not in batch_df.columns:
            numeric_results[col] = {"status": "CRITICAL", "error": "missing_column"}
            flagged_features.append(col)
            _escalate("CRITICAL")
            continue

        raw_series = pd.to_numeric(batch_df[col], errors="coerce")
        missing_rate = float(raw_series.isna().mean())
        missing_delta = float(missing_rate - ref["missing_rate"])
        vals = raw_series.dropna().to_numpy(dtype=float)

        if len(vals) == 0:
            numeric_results[col] = {
                "status": "CRITICAL",
                "missing_rate": missing_rate,
                "missing_delta": missing_delta,
            }
            flagged_features.append(col)
            _escalate("CRITICAL")
            continue

        edges = _decode_edges(ref["psi_bin_edges"])
        ref_props = np.array(ref["psi_ref_props"], dtype=float)
        cur_counts, _ = np.histogram(vals, bins=edges)
        cur_props = cur_counts / max(len(vals), 1)
        psi = compute_psi(ref_props, cur_props)

        ks_res = ks_2samp(np.array(ref["sample_values"], dtype=float), vals)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        below_min_rate = float((vals < ref["min"]).mean())
        above_max_rate = float((vals > ref["max"]).mean())

        status = "OK"
        if psi >= psi_crit or abs(missing_delta) >= 0.05 or (below_min_rate + above_max_rate) >= 0.05:
            status = "CRITICAL"
        elif psi >= psi_warn or (ks_pval < ks_alpha and ks_stat >= 0.05) or abs(missing_delta) >= 0.01:
            status = "WARNING"

        if status != "OK":
            flagged_features.append(col)
            _escalate(status)

        numeric_results[col] = {
            "status": status,
            "psi": round(psi, 5),
            "ks_statistic": round(ks_stat, 5),
            "ks_pvalue": float(ks_pval),
            "ref_mean": round(ref["mean"], 4),
            "batch_mean": round(float(np.mean(vals)), 4),
            "ref_median": round(ref["p50"], 4),
            "batch_median": round(float(np.median(vals)), 4),
            "below_train_min_rate": round(below_min_rate, 5),
            "above_train_max_rate": round(above_max_rate, 5),
            "missing_rate": round(missing_rate, 5),
            "missing_delta": round(missing_delta, 5),
        }

    # 2. Categorical features: share shifts, PSI, unseen values, missing delta
    for col in CATEGORICAL_FEATURES + ["chunk_size_mb"]:
        ref = reference_stats["categorical"][col]
        if col not in batch_df.columns:
            categorical_results[col] = {"status": "CRITICAL", "error": "missing_column"}
            flagged_features.append(col)
            _escalate("CRITICAL")
            continue

        raw_col = batch_df[col]
        missing_rate = float(raw_col.isna().mean())
        missing_delta = float(missing_rate - ref["missing_rate"])

        vals = raw_col.dropna().astype(str)
        known_set = set(ref["known_values"])
        unseen_mask = ~vals.isin(known_set)
        unseen_values = sorted(vals[unseen_mask].unique().tolist())
        unseen_rate = float(unseen_mask.mean()) if len(vals) > 0 else 0.0

        vc = vals.value_counts(normalize=True)
        all_cats = sorted(known_set | set(vc.index.tolist()))
        ref_p = np.array([ref["proportions"].get(c, 0.0) for c in all_cats], dtype=float)
        cur_p = np.array([float(vc.get(c, 0.0)) for c in all_cats], dtype=float)
        psi = compute_psi(ref_p, cur_p)
        tv_distance = float(0.5 * np.sum(np.abs(cur_p - ref_p)))
        max_share_shift = float(np.max(np.abs(cur_p - ref_p))) if len(all_cats) > 0 else 0.0

        status = "OK"
        is_non_tenant_cat = col != "tenant_id"
        if psi >= psi_crit or (is_non_tenant_cat and unseen_rate >= 0.01) or unseen_rate >= 0.10 or abs(missing_delta) >= 0.05:
            status = "CRITICAL"
        elif psi >= psi_warn or unseen_rate > 0.0 or tv_distance >= 0.15 or abs(missing_delta) >= 0.01:
            status = "WARNING"

        if status != "OK":
            flagged_features.append(col)
            _escalate(status)

        categorical_results[col] = {
            "status": status,
            "psi": round(psi, 5),
            "tv_distance": round(tv_distance, 5),
            "max_share_shift": round(max_share_shift, 5),
            "unseen_count": len(unseen_values),
            "unseen_rate": round(unseen_rate, 5),
            "unseen_values_sample": unseen_values[:10],
            "missing_rate": round(missing_rate, 5),
            "missing_delta": round(missing_delta, 5),
        }

    return {
        "batch_name": batch_name,
        "n_rows": n_rows,
        "overall_status": overall_status,
        "thresholds": {
            "psi_warn": psi_warn,
            "psi_crit": psi_crit,
            "ks_alpha": ks_alpha,
        },
        "flagged_features": flagged_features,
        "numeric_drift": numeric_results,
        "categorical_drift": categorical_results,
    }


def render_drift_markdown(reports: list[dict[str, Any]]) -> str:
    """Render human-readable Markdown summary for one or more drift reports."""
    lines = [
        "# IMDX Feature Drift Monitoring Report",
        "",
        "Compares unlabeled production/validation batches against the Jan-Apr 2026 training reference distribution.",
        "Note: Covariate (feature) drift indicates input shifts or OOD traffic; without post-completion labels, "
        "concept drift (`P(failed | X)`) cannot be confirmed directly.",
        "",
    ]
    for rep in reports:
        lines.append(f"## Batch: `{rep['batch_name']}` (n={rep['n_rows']}, status=**{rep['overall_status']}**)")
        lines.append("")
        lines.append(f"Flagged features: {', '.join(rep['flagged_features']) if rep['flagged_features'] else 'None'}")
        lines.append("")
        lines.append("| Feature | Type | Status | PSI | KS Stat / TV Dist | Unseen / OOR | Notes |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for col, d in rep["numeric_drift"].items():
            if "error" in d:
                lines.append(f"| `{col}` | numeric | {d['status']} | - | - | - | missing column |")
                continue
            oor = d["below_train_min_rate"] + d["above_train_max_rate"]
            lines.append(
                f"| `{col}` | numeric | {d['status']} | {d['psi']:.4f} | "
                f"KS={d['ks_statistic']:.4f} (p={d['ks_pvalue']:.3g}) | {oor:.2%} | "
                f"mean {d['ref_mean']} -> {d['batch_mean']} |"
            )
        for col, d in rep["categorical_drift"].items():
            if "error" in d:
                lines.append(f"| `{col}` | categorical | {d['status']} | - | - | - | missing column |")
                continue
            lines.append(
                f"| `{col}` | categorical | {d['status']} | {d['psi']:.4f} | "
                f"TV={d['tv_distance']:.4f} | unseen={d['unseen_rate']:.2%} ({d['unseen_count']}) | "
                f"max_shift={d['max_share_shift']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_validation_weeks_drift(
    df: pd.DataFrame | None = None,
    reference_stats: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run drift checks on May-June 2026 validation weeks vs Jan-Apr training reference."""
    if df is None:
        df = pd.read_csv(DATA_PATH)
    if reference_stats is None:
        ref_path = ARTIFACTS_DIR / "reference_stats.json"
        reference_stats = json.loads(ref_path.read_text(encoding="utf-8"))

    ts = pd.to_datetime(df[TIMESTAMP_COL])
    val_df = df[ts >= "2026-05-01"].copy()
    # Group into complete 7-day validation windows starting 2026-05-01 to avoid partial-week day_of_week artifacts
    day_offset = (pd.to_datetime(val_df[TIMESTAMP_COL]) - pd.Timestamp("2026-05-01")).dt.days
    val_df["week_idx"] = day_offset // 7

    reports: list[dict[str, Any]] = []
    for wk_idx, grp in val_df.groupby("week_idx", sort=True):
        if len(grp) < 500:
            # Skip tiny trailing partial days from weekly day-of-week distribution check
            continue
        wk_start = (pd.Timestamp("2026-05-01") + pd.Timedelta(days=int(wk_idx) * 7)).date()
        # Strip labels & leakage columns to prove drift monitor runs unlabeled
        unlabeled = grp.drop(columns=[c for c in ["failed", "actual_duration_s", "retry_count", "partial_bytes_transferred", "error_code"] if c in grp.columns])
        rep = analyze_batch_drift(unlabeled, reference_stats, batch_name=f"week_{wk_start}")
        reports.append(rep)

    # Also summarize whole June evaluation month
    june_df = df[ts >= "2026-06-01"].drop(columns=[c for c in ["failed", "actual_duration_s", "retry_count", "partial_bytes_transferred", "error_code"] if c in df.columns])
    reports.append(analyze_batch_drift(june_df, reference_stats, batch_name="eval_month_2026_06"))

    summary_md = render_drift_markdown(reports)
    return reports, summary_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unlabeled drift report against training reference.")
    parser.add_argument("--batch", type=str, default=None, help="Path to unlabeled batch CSV (optional; defaults to validation weeks).")
    parser.add_argument("--reference", type=str, default=str(ARTIFACTS_DIR / "reference_stats.json"), help="Path to reference_stats.json.")
    parser.add_argument("--out-json", type=str, default=str(DRIFT_REPORTS_DIR / "drift_report.json"))
    parser.add_argument("--out-md", type=str, default=str(DRIFT_REPORTS_DIR / "drift_summary.md"))
    parser.add_argument("--psi-warn", type=float, default=DRIFT_PSI_WARN)
    parser.add_argument("--psi-crit", type=float, default=DRIFT_PSI_CRIT)
    args = parser.parse_args()

    ref_stats = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    if args.batch:
        batch_df = pd.read_csv(args.batch)
        rep = analyze_batch_drift(
            batch_df,
            ref_stats,
            batch_name=Path(args.batch).stem,
            psi_warn=args.psi_warn,
            psi_crit=args.psi_crit,
        )
        reports = [rep]
        summary_md = render_drift_markdown(reports)
    else:
        df = pd.read_csv(DATA_PATH)
        reports, summary_md = run_validation_weeks_drift(df, ref_stats)

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"batches": reports}, indent=2), encoding="utf-8")
    out_md.write_text(summary_md, encoding="utf-8")
    print(f"Saved drift JSON to {out_json} and summary to {out_md}")
    for rep in reports:
        print(f"  {rep['batch_name']:22s} n={rep['n_rows']:4d} status={rep['overall_status']} flagged={rep['flagged_features']}")


if __name__ == "__main__":
    main()
