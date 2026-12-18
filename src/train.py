"""End-to-end training, tuning, validation comparison, calibration, and artifact generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    DRIFT_REPORTS_DIR,
    FIGURES_DIR,
    MODEL_VERSION,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET_COL,
)
from app.decision import (
    OODDetector,
    apply_decision_policy,
    evaluate_decision_cost,
    optimal_alert_threshold,
)
from src.calibration import (
    IdentityCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    evaluate_calibration,
    save_reliability_plot,
)
from src.data_audit import audit_dataset, run_leakage_experiment
from src.drift_report import render_drift_markdown, run_validation_weeks_drift
from src.evaluation import evaluate_predictions
from src.preprocessing import (
    build_preprocessor,
    compute_reference_stats,
    engineer_features,
    map_transformed_feature_to_base,
)
from src.validation import (
    get_future_like_split,
    get_random_split,
    get_tenant_grouped_folds,
    get_time_split,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    hyperparams: dict[str, Any]
    factory: Any


def get_model_specs() -> list[ModelSpec]:
    """Define candidate models with fixed seeds and documented hyperparameters."""
    return [
        ModelSpec(
            name="dummy_prior",
            family="trivial_baseline",
            hyperparams={"strategy": "prior", "random_state": RANDOM_SEED},
            factory=lambda: DummyClassifier(strategy="prior", random_state=RANDOM_SEED),
        ),
        ModelSpec(
            name="logistic_regression",
            family="linear_baseline",
            hyperparams={"alpha": 5.0, "max_iter": 1000, "random_state": RANDOM_SEED},
            factory=lambda: LogisticRegression(alpha=5.0, max_iter=1000, random_state=RANDOM_SEED),
        ),
        ModelSpec(
            name="random_forest",
            family="bagging_trees",
            hyperparams={
                "n_estimators": 250,
                "max_depth": 10,
                "min_samples_leaf": 30,
                "max_features": "sqrt",
                "n_jobs": -1,
                "random_state": RANDOM_SEED,
            },
            factory=lambda: RandomForestClassifier(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=30,
                max_features="sqrt",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        ),
        ModelSpec(
            name="lightgbm",
            family="gradient_boosting",
            hyperparams={
                "n_estimators": 220,
                "learning_rate": 0.03,
                "num_leaves": 15,
                "max_depth": 5,
                "min_child_samples": 60,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_lambda": 5.0,
                "random_state": RANDOM_SEED,
                "n_jobs": -1,
                "verbose": -1,
            },
            factory=lambda: lgb.LGBMClassifier(
                n_estimators=220,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=5,
                min_child_samples=60,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
        ModelSpec(
            name="xgboost",
            family="gradient_boosting",
            hyperparams={
                "n_estimators": 240,
                "learning_rate": 0.03,
                "max_depth": 4,
                "min_child_weight": 40,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 5.0,
                "reg_alpha": 1.0,
                "eval_metric": "logloss",
                "tree_method": "hist",
                "random_state": RANDOM_SEED,
                "n_jobs": -1,
            },
            factory=lambda: xgb.XGBClassifier(
                n_estimators=240,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=40,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                reg_alpha=1.0,
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
    ]


def _tune_gbdt_on_train_cv(train_df: pd.DataFrame) -> dict[str, Any]:
    """
    Tune LightGBM & XGBoost on Jan-Apr training set ONLY using 4-fold tenant-grouped CV
    so May calibration and June evaluation remain completely untouched.
    """
    folds = get_tenant_grouped_folds(train_df, n_splits=4)
    X_all = engineer_features(train_df)
    y_all = train_df[TARGET_COL].to_numpy()

    candidates = [
        ("xgboost", {"max_depth": 3, "min_child_weight": 40, "n_estimators": 220, "reg_lambda": 5.0}),
        ("xgboost", {"max_depth": 4, "min_child_weight": 40, "n_estimators": 240, "reg_lambda": 5.0}),
        ("xgboost", {"max_depth": 4, "min_child_weight": 80, "n_estimators": 200, "reg_lambda": 10.0}),
        ("lightgbm", {"num_leaves": 10, "max_depth": 4, "min_child_samples": 60, "n_estimators": 220, "reg_lambda": 5.0}),
        ("lightgbm", {"num_leaves": 15, "max_depth": 5, "min_child_samples": 60, "n_estimators": 220, "reg_lambda": 5.0}),
        ("lightgbm", {"num_leaves": 15, "max_depth": 4, "min_child_samples": 100, "n_estimators": 180, "reg_lambda": 10.0}),
    ]

    tuning_records = []
    for algo, params in candidates:
        fold_briers, fold_aucs = [], []
        for tr_fold, va_fold in folds:
            pre = build_preprocessor(include_tenant=True)
            X_tr = pre.fit_transform(engineer_features(tr_fold))
            X_va = pre.transform(engineer_features(va_fold))
            y_tr = tr_fold[TARGET_COL].to_numpy()
            y_va = va_fold[TARGET_COL].to_numpy()

            if algo == "xgboost":
                clf = xgb.XGBClassifier(
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=1.0,
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    **params,
                )
            else:
                clf = lgb.LGBMClassifier(
                    learning_rate=0.03,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    verbose=-1,
                    **params,
                )
            clf.fit(X_tr, y_tr)
            p = clf.predict_proba(X_va)[:, 1]
            m = evaluate_predictions(y_va, p)
            fold_briers.append(m["brier"])
            fold_aucs.append(m["roc_auc"])

        tuning_records.append(
            {
                "algo": algo,
                "params": params,
                "cv_brier_mean": float(np.mean(fold_briers)),
                "cv_roc_auc_mean": float(np.mean(fold_aucs)),
            }
        )

    best_xgb = min([r for r in tuning_records if r["algo"] == "xgboost"], key=lambda r: r["cv_brier_mean"])
    best_lgb = min([r for r in tuning_records if r["algo"] == "lightgbm"], key=lambda r: r["cv_brier_mean"])
    return {
        "cv_strategy": "4-fold StratifiedGroupKFold on Jan-Apr train only",
        "records": tuning_records,
        "best_xgboost": best_xgb,
        "best_lightgbm": best_lgb,
    }


def _fit_and_eval_split(
    spec: ModelSpec,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    split_name: str,
) -> tuple[dict[str, Any], np.ndarray, Pipeline]:
    pre = build_preprocessor(include_tenant=True)
    X_tr = engineer_features(train_df)
    X_ev = engineer_features(eval_df)
    y_tr = train_df[TARGET_COL].to_numpy()
    y_ev = eval_df[TARGET_COL].to_numpy()

    pipe = Pipeline([("pre", pre), ("clf", spec.factory())])
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_ev)[:, 1]
    metrics = evaluate_predictions(y_ev, probs)
    row = {
        "split": split_name,
        "model": spec.name,
        "family": spec.family,
        **metrics,
    }
    return row, probs, pipe


def run_training_pipeline(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Execute complete training, validation, calibration, OOD, drift, and artifact export."""
    np.random.seed(RANDOM_SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DRIFT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # 1. Data audit & isolated leakage experiment
    audit = audit_dataset(df)
    leakage_exp = run_leakage_experiment(df)
    (REPORTS_DIR / "data_audit.json").write_text(
        json.dumps({"audit": audit, "leakage_experiment": leakage_exp}, indent=2),
        encoding="utf-8",
    )

    # 2. Construct splits
    random_split = get_random_split(df)
    time_split = get_time_split(df)
    tenant_folds = get_tenant_grouped_folds(df, n_splits=5)
    future_like_split = get_future_like_split(df)

    fl_tr_tenants = set(future_like_split.train_df["tenant_id"].unique())
    fl_cal_tenants = set(future_like_split.cal_df["tenant_id"].unique())
    fl_ev_tenants = set(future_like_split.eval_df["tenant_id"].unique())
    assert len(fl_tr_tenants & fl_ev_tenants) == 0, "Train/eval tenant leakage detected"
    assert len(fl_cal_tenants & fl_ev_tenants) == 0, "Cal/eval tenant leakage detected"

    split_metadata = {
        "random_split": random_split.metadata(),
        "time_split": time_split.metadata(),
        "tenant_grouped_5fold": {
            "name": "tenant_grouped_5fold",
            "n_folds": len(tenant_folds),
            "fold_eval_sizes": [int(len(ev)) for _, ev in tenant_folds],
            "fold_eval_tenants": [int(ev["tenant_id"].nunique()) for _, ev in tenant_folds],
        },
        "future_like_split": {
            **future_like_split.metadata(),
            "overlap_train_eval_tenants": len(fl_tr_tenants & fl_ev_tenants),
            "overlap_cal_eval_tenants": len(fl_cal_tenants & fl_ev_tenants),
        },
    }

    # 3. Tune GBDT strictly inside Jan-Apr training period
    tuning_summary = _tune_gbdt_on_train_cv(time_split.train_df)
    best_xgb_params = tuning_summary["best_xgboost"]["params"]
    best_lgb_params = tuning_summary["best_lightgbm"]["params"]

    specs = get_model_specs()
    # Apply tuned params from Jan-Apr CV
    for i, s in enumerate(specs):
        if s.name == "xgboost":
            p = {**s.hyperparams, **best_xgb_params}
            specs[i] = ModelSpec(
                name="xgboost",
                family="gradient_boosting",
                hyperparams=p,
                factory=lambda p=p: xgb.XGBClassifier(**p),
            )
        elif s.name == "lightgbm":
            p = {**s.hyperparams, **best_lgb_params}
            specs[i] = ModelSpec(
                name="lightgbm",
                family="gradient_boosting",
                hyperparams=p,
                factory=lambda p=p: lgb.LGBMClassifier(**p),
            )

    results_rows: list[dict[str, Any]] = []

    # 4A. Random split baseline
    for spec in specs:
        row, _, _ = _fit_and_eval_split(spec, random_split.train_df, random_split.eval_df, "random_80_20")
        results_rows.append(row)

    # 4B. Chronological time split (Train Jan-Apr -> Untouched Eval June)
    time_pipes: dict[str, Pipeline] = {}
    time_eval_probs: dict[str, np.ndarray] = {}
    for spec in specs:
        row, probs, pipe = _fit_and_eval_split(spec, time_split.train_df, time_split.eval_df, "time_jun_eval")
        results_rows.append(row)
        time_pipes[spec.name] = pipe
        time_eval_probs[spec.name] = probs

    # 4C. Tenant-grouped 5-fold CV (mean across unseen-tenant folds)
    for spec in specs:
        fold_metrics = []
        for tr_f, ev_f in tenant_folds:
            row, _, _ = _fit_and_eval_split(spec, tr_f, ev_f, "tenant_grouped_fold")
            fold_metrics.append(row)
        agg_row = {
            "split": "tenant_grouped_5fold",
            "model": spec.name,
            "family": spec.family,
            "n_samples": int(sum(m["n_samples"] for m in fold_metrics)),
            "failure_rate": float(np.mean([m["failure_rate"] for m in fold_metrics])),
        }
        numeric_keys = [
            "roc_auc", "pr_auc", "brier", "threshold", "precision", "recall", "f1",
            "alert_rate", "expected_cost", "expected_cost_05_threshold",
            "threshold_double_fp", "expected_cost_double_fp", "alert_rate_double_fp",
        ]
        for k in numeric_keys:
            agg_row[k] = float(np.mean([m[k] for m in fold_metrics]))
        for k in ("tn", "fp", "fn", "tp"):
            agg_row[k] = int(sum(m[k] for m in fold_metrics))
        results_rows.append(agg_row)

    # 4D. Strict future-like split (Jan-Apr seen tenants -> June unseen tenants)
    for spec in specs:
        row, _, _ = _fit_and_eval_split(
            spec,
            future_like_split.train_df,
            future_like_split.eval_df,
            "future_like_jun_unseen_tenants",
        )
        results_rows.append(row)

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(REPORTS_DIR / "results.csv", index=False)

    # 5. Model selection using Jan-Apr tenant-grouped CV ONLY.
    # May is reserved for calibration and June is reserved for final reporting, so neither
    # calibration-month nor evaluation-month labels may influence model selection.
    real_candidates = [s for s in specs if s.name != "dummy_prior"]
    selection_folds = get_tenant_grouped_folds(time_split.train_df, n_splits=5)
    score_table = []
    for spec in real_candidates:
        fold_rows = []
        for tr_fold, ev_fold in selection_folds:
            fold_row, _, _ = _fit_and_eval_split(spec, tr_fold, ev_fold, "jan_apr_selection_cv")
            fold_rows.append(fold_row)
        score_table.append(
            {
                "model": spec.name,
                "jan_apr_cv_brier": float(np.mean([r["brier"] for r in fold_rows])),
                "jan_apr_cv_roc_auc": float(np.mean([r["roc_auc"] for r in fold_rows])),
                "jan_apr_cv_pr_auc": float(np.mean([r["pr_auc"] for r in fold_rows])),
                "jan_apr_cv_expected_cost": float(np.mean([r["expected_cost"] for r in fold_rows])),
                "jan_apr_cv_expected_cost_double_fp": float(
                    np.mean([r["expected_cost_double_fp"] for r in fold_rows])
                ),
            }
        )
    selected_entry = min(
        score_table, key=lambda r: (r["jan_apr_cv_brier"], -r["jan_apr_cv_roc_auc"])
    )
    selected_model_name = selected_entry["model"]
    selected_pipe = time_pipes[selected_model_name]

    # June metrics for every candidate are retained for transparency but are NOT used for selection.
    june_reporting = []
    for spec in real_candidates:
        t_row = results_df[(results_df["split"] == "time_jun_eval") & (results_df["model"] == spec.name)].iloc[0]
        g_row = results_df[(results_df["split"] == "tenant_grouped_5fold") & (results_df["model"] == spec.name)].iloc[0]
        f_row = results_df[
            (results_df["split"] == "future_like_jun_unseen_tenants") & (results_df["model"] == spec.name)
        ].iloc[0]
        june_reporting.append(
            {
                "model": spec.name,
                "time_jun_brier": float(t_row["brier"]),
                "time_jun_roc_auc": float(t_row["roc_auc"]),
                "time_jun_expected_cost": float(t_row["expected_cost"]),
                "tenant_grouped_full_data_brier": float(g_row["brier"]),
                "tenant_grouped_full_data_roc_auc": float(g_row["roc_auc"]),
                "future_like_unseen_jun_brier": float(f_row["brier"]),
                "future_like_unseen_jun_roc_auc": float(f_row["roc_auc"]),
            }
        )

    # 6. Probability calibration on held-out May 2026 calibration set (NEVER eval labels!)
    X_cal = engineer_features(time_split.cal_df)
    y_cal = time_split.cal_df[TARGET_COL].to_numpy()
    p_cal_raw = selected_pipe.predict_proba(X_cal)[:, 1]

    X_ev = engineer_features(time_split.eval_df)
    y_ev = time_split.eval_df[TARGET_COL].to_numpy()
    p_ev_raw = selected_pipe.predict_proba(X_ev)[:, 1]

    platt = PlattCalibrator().fit(p_cal_raw, y_cal)
    iso = IsotonicCalibrator().fit(p_cal_raw, y_cal)

    ev_probs_by_cal = {
        "uncalibrated": p_ev_raw,
        "platt_sigmoid": platt.predict_proba_1d(p_ev_raw),
        "isotonic": iso.predict_proba_1d(p_ev_raw),
    }
    cal_eval = evaluate_calibration(y_ev, ev_probs_by_cal)
    save_reliability_plot(y_ev, ev_probs_by_cal, FIGURES_DIR / "reliability_diagram.png")

    # Select the calibrator with 3-fold out-of-fold Brier inside May ONLY, so June remains
    # strictly untouched for final reporting.
    cal_oof_briers: dict[str, list[float]] = {"uncalibrated": [], "platt_sigmoid": [], "isotonic": []}
    n_cal = len(y_cal)
    fold_idx = np.array_split(np.arange(n_cal), 3)
    for val_i in fold_idx:
        tr_mask = np.ones(n_cal, dtype=bool)
        tr_mask[val_i] = False
        p_tr_c, y_tr_c = p_cal_raw[tr_mask], y_cal[tr_mask]
        p_va_c, y_va_c = p_cal_raw[val_i], y_cal[val_i]
        cal_oof_briers["uncalibrated"].append(evaluate_calibration(y_va_c, {"u": p_va_c})["u"]["brier_score"])
        cal_oof_briers["platt_sigmoid"].append(
            evaluate_calibration(y_va_c, {"p": PlattCalibrator().fit(p_tr_c, y_tr_c).predict_proba_1d(p_va_c)})["p"]["brier_score"]
        )
        cal_oof_briers["isotonic"].append(
            evaluate_calibration(y_va_c, {"i": IsotonicCalibrator().fit(p_tr_c, y_tr_c).predict_proba_1d(p_va_c)})["i"]["brier_score"]
        )

    may_cv_brier = {k: float(np.mean(v)) for k, v in cal_oof_briers.items()}
    best_cal_name = min(may_cv_brier, key=lambda k: may_cv_brier[k])
    calibrator_map = {
        "uncalibrated": IdentityCalibrator(),
        "platt_sigmoid": platt,
        "isotonic": iso,
    }
    selected_calibrator = calibrator_map[best_cal_name]

    # 7. Reference stats & OOD / Abstention evaluation (fitted ONLY on Jan-Apr train_df)
    ref_stats = compute_reference_stats(time_split.train_df)
    ood_detector = OODDetector.from_reference_stats(ref_stats, train_df=time_split.train_df, mv_quantile=0.995)
    ref_stats["multivariate_ood"] = ood_detector.to_dict()

    # Evaluate abstention policy on:
    # (a) June chronological eval (seen tenants, extreme multivariate/tail OOD)
    p_ev_cal = selected_calibrator.predict_proba_1d(p_ev_raw)
    dec_no_abstain, _ = apply_decision_policy(time_split.eval_df, p_ev_cal, ood_detector=None, enable_abstention=False)
    dec_with_abstain, _ = apply_decision_policy(time_split.eval_df, p_ev_cal, ood_detector=ood_detector, enable_abstention=True)

    # (b) Future-like eval (June unseen tenants)
    fl_pipe_spec = next(s for s in specs if s.name == selected_model_name)
    _, fl_probs_raw, fl_pipe = _fit_and_eval_split(
        fl_pipe_spec, future_like_split.train_df, future_like_split.eval_df, "future_like_check"
    )
    fl_cal_raw = fl_pipe.predict_proba(engineer_features(future_like_split.cal_df))[:, 1]
    fl_calibrator = PlattCalibrator().fit(fl_cal_raw, future_like_split.cal_df[TARGET_COL].to_numpy()) if best_cal_name == "platt_sigmoid" else (
        IsotonicCalibrator().fit(fl_cal_raw, future_like_split.cal_df[TARGET_COL].to_numpy()) if best_cal_name == "isotonic" else IdentityCalibrator()
    )
    fl_probs_cal = fl_calibrator.predict_proba_1d(fl_probs_raw)
    fl_ref = compute_reference_stats(future_like_split.train_df)
    fl_ood = OODDetector.from_reference_stats(fl_ref, train_df=future_like_split.train_df, mv_quantile=0.995)

    fl_dec_no_abstain, _ = apply_decision_policy(future_like_split.eval_df, fl_probs_cal, enable_abstention=False)
    fl_dec_uncertain, _ = apply_decision_policy(
        future_like_split.eval_df, fl_probs_cal, ood_detector=fl_ood, enable_abstention=True, unseen_tenant_policy="uncertain"
    )
    fl_dec_always, _ = apply_decision_policy(
        future_like_split.eval_df, fl_probs_cal, ood_detector=fl_ood, enable_abstention=True, unseen_tenant_policy="always"
    )

    # Also evaluate the strict 48-seen-tenant model on ALL of June.
    # June partitions exactly into 5,413 seen-tenant rows + 1,330 unseen-tenant rows = 6,743.
    fl_full_jun_raw = fl_pipe.predict_proba(engineer_features(time_split.eval_df))[:, 1]
    fl_full_jun_cal = fl_calibrator.predict_proba_1d(fl_full_jun_raw)
    fl_mixed_no_abstain, _ = apply_decision_policy(time_split.eval_df, fl_full_jun_cal, enable_abstention=False)
    fl_mixed_always, _ = apply_decision_policy(
        time_split.eval_df, fl_full_jun_cal, ood_detector=fl_ood, enable_abstention=True, unseen_tenant_policy="always"
    )

    unseen_tenants = set(future_like_split.eval_df["tenant_id"].unique())
    seen_tenants = set(future_like_split.train_df["tenant_id"].unique())
    unseen_mask = time_split.eval_df["tenant_id"].isin(unseen_tenants).to_numpy()
    seen_mask = ~unseen_mask
    seen_eval_df = time_split.eval_df.loc[seen_mask].reset_index(drop=True)
    seen_probs_cal = fl_full_jun_cal[seen_mask]
    seen_dec_no_abstain, _ = apply_decision_policy(seen_eval_df, seen_probs_cal, enable_abstention=False)
    seen_dec_with_abstain, _ = apply_decision_policy(
        seen_eval_df,
        seen_probs_cal,
        ood_detector=fl_ood,
        enable_abstention=True,
        unseen_tenant_policy="always",
    )

    abstention_summary = {
        "optimal_alert_threshold": optimal_alert_threshold(),
        "time_jun_eval": {
            "without_abstention": evaluate_decision_cost(y_ev, dec_no_abstain),
            "with_abstention": evaluate_decision_cost(y_ev, dec_with_abstain),
            "description": (
                "Production 60-tenant Jan-Apr model on all June jobs; every June tenant was "
                "present in Jan-Apr training, so no tenant is unseen for this model."
            ),
        },
        "future_like_unseen_tenants_eval": {
            "without_abstention": evaluate_decision_cost(future_like_split.eval_df[TARGET_COL].to_numpy(), fl_dec_no_abstain),
            "with_abstention_always_review_unseen_tenant": evaluate_decision_cost(future_like_split.eval_df[TARGET_COL].to_numpy(), fl_dec_always),
            "with_abstention_uncertain_band": evaluate_decision_cost(future_like_split.eval_df[TARGET_COL].to_numpy(), fl_dec_uncertain),
            "description": "48-tenant model; June unseen-tenant-only cohort (12 tenants, n=1,330).",
        },
        "future_like_seen_tenants_june_eval": {
            "without_abstention": evaluate_decision_cost(
                seen_eval_df[TARGET_COL].to_numpy(), seen_dec_no_abstain
            ),
            "with_abstention": evaluate_decision_cost(
                seen_eval_df[TARGET_COL].to_numpy(), seen_dec_with_abstain
            ),
            "description": (
                "48-tenant model; June seen-tenant-only cohort (n=5,413), the exact complement "
                "of the 1,330 unseen-tenant June rows."
            ),
        },
        "future_like_mixed_june_eval": {
            "without_abstention": evaluate_decision_cost(y_ev, fl_mixed_no_abstain),
            "with_abstention_always_review_unseen_tenant": evaluate_decision_cost(y_ev, fl_mixed_always),
            "description": (
                "48-tenant model; full June cohort = 5,413 seen-tenant + 1,330 unseen-tenant "
                "rows (12/60 tenants unseen = 20% of tenants but 19.72% of June rows)."
            ),
        },
        "june_cohort_counts": {
            "chronological_june_all_60_tenants": int(len(time_split.eval_df)),
            "future_like_mixed_june": int(len(time_split.eval_df)),
            "future_like_seen_tenant_june": int(len(seen_eval_df)),
            "future_like_unseen_tenant_june": int(len(future_like_split.eval_df)),
            "unseen_fraction_of_june_rows": float(
                len(future_like_split.eval_df) / max(len(time_split.eval_df), 1)
            ),
            "n_seen_tenants": int(len(seen_tenants)),
            "n_unseen_tenants": int(len(unseen_tenants)),
        },
        "note": (
            "time_jun_eval uses the production 60-tenant Jan-Apr model on all June jobs. The "
            "future_like_* June cohorts use the 48-tenant future-like model and partition the "
            "same June month: mixed (6,743) = seen-tenant-only (5,413) + unseen-tenant-only (1,330)."
        ),
    }

    # 8. Production model: keep the Jan-Apr base fit + May calibrator. This avoids calibration
    # leakage and keeps reference_stats / OOD consistent with the evaluated model. Also save the
    # transformed feature names and training background mean for fast, faithful explanations.
    pre_step = selected_pipe.named_steps["pre"]
    transformed_names = list(pre_step.get_feature_names_out())
    base_feature_map = [map_transformed_feature_to_base(fn) for fn in transformed_names]
    X_tr_transformed = pre_step.transform(engineer_features(time_split.train_df))
    feature_background_mean = np.mean(X_tr_transformed, axis=0)

    bundle = {
        "model_version": MODEL_VERSION,
        "model_name": selected_model_name,
        "calibrator_name": best_cal_name,
        "pipeline": selected_pipe,
        "calibrator": selected_calibrator,
        "transformed_feature_names": transformed_names,
        "base_feature_map": base_feature_map,
        "feature_background_mean": feature_background_mean,
        "alert_threshold": optimal_alert_threshold(),
        "random_seed": RANDOM_SEED,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib")
    (ARTIFACTS_DIR / "reference_stats.json").write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")

    # 9. Run unlabeled drift report on May-June validation weeks
    drift_reports, drift_md = run_validation_weeks_drift(df, ref_stats)
    (DRIFT_REPORTS_DIR / "drift_report.json").write_text(json.dumps({"batches": drift_reports}, indent=2), encoding="utf-8")
    (DRIFT_REPORTS_DIR / "drift_summary.md").write_text(drift_md, encoding="utf-8")

    summary = {
        "model_version": MODEL_VERSION,
        "random_seed": RANDOM_SEED,
        "splits": split_metadata,
        "gbdt_tuning": tuning_summary,
        "model_selection": {
            "criterion": (
                "Lowest mean Brier over 5-fold StratifiedGroupKFold grouped by tenant on "
                "January-April 2026 only (tie-break: higher ROC-AUC). May and June labels are "
                "not used for selection."
            ),
            "candidates": score_table,
            "selected_model": selected_model_name,
            "june_reporting_only": june_reporting,
        },
        "calibration": {
            "may_3fold_cv_brier": may_cv_brier,
            "selected_calibrator": best_cal_name,
            "june_eval_metrics": cal_eval,
        },
        "abstention_and_cost": abstention_summary,
        "drift_batches_count": len(drift_reports),
    }
    (REPORTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Selected model={selected_model_name}, calibrator={best_cal_name}.")
    return summary


if __name__ == "__main__":
    run_training_pipeline()
