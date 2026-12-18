"""Shared inference engine used identically by the FastAPI service and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import ARTIFACTS_DIR, ID_COL, UNSEEN_TENANT_POLICY
from app.decision import (
    DECISION_ALERT,
    DECISION_OK,
    OODDetector,
    apply_decision_policy,
)
from app.explainability import FeatureExplainer
from src.preprocessing import engineer_features

DECISION_LABELS: dict[int, str] = {
    DECISION_ALERT: "ALERT",
    DECISION_OK: "OK",
    -1: "REVIEW",
}


class ModelPredictor:
    """Loads serialized model bundle + reference OOD detector once and runs vectorized inference."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        bundle_path = artifacts_dir / "model_bundle.joblib"
        ref_path = artifacts_dir / "reference_stats.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {bundle_path}. Run `make run` first.")
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference stats not found at {ref_path}. Run `make run` first.")

        bundle = joblib.load(bundle_path)
        ref_stats = json.loads(ref_path.read_text(encoding="utf-8"))

        self.model_version: str = bundle["model_version"]
        self.model_name: str = bundle["model_name"]
        self.calibrator_name: str = bundle["calibrator_name"]
        self.pipeline = bundle["pipeline"]
        self.calibrator = bundle["calibrator"]
        self.alert_threshold: float = float(bundle["alert_threshold"])
        self.ood_detector = OODDetector.from_reference_stats(ref_stats, train_df=None)
        self.explainer = FeatureExplainer(
            clf=self.pipeline.named_steps["clf"],
            base_feature_map=bundle["base_feature_map"],
            background_mean=bundle.get("feature_background_mean"),
        )

    def predict_df(
        self,
        df: pd.DataFrame,
        include_reasons: bool = True,
        unseen_tenant_policy: str = UNSEEN_TENANT_POLICY,
    ) -> list[dict[str, Any]]:
        """Run end-to-end preprocessing, probability calibration, OOD decisioning, and explanations."""
        if df.empty:
            return []

        feats = engineer_features(df)
        pre = self.pipeline.named_steps["pre"]
        clf = self.pipeline.named_steps["clf"]

        X_trans = pre.transform(feats)
        raw_probs = clf.predict_proba(X_trans)[:, 1]
        cal_probs = np.clip(self.calibrator.predict_proba_1d(raw_probs), 0.0, 1.0)

        decisions, ood_flags = apply_decision_policy(
            df=df,
            probs=cal_probs,
            ood_detector=self.ood_detector,
            threshold=self.alert_threshold,
            enable_abstention=True,
            unseen_tenant_policy=unseen_tenant_policy,
        )

        reasons_list = (
            self.explainer.top_k_reasons(X_trans, k=3)
            if include_reasons
            else [[] for _ in range(len(df))]
        )

        job_ids = df[ID_COL].astype(str).tolist()
        results: list[dict[str, Any]] = []
        for idx in range(len(df)):
            dec = int(decisions[idx])
            results.append(
                {
                    "job_id": job_ids[idx],
                    "p_fail": round(float(cal_probs[idx]), 6),
                    "decision": dec,
                    "decision_label": DECISION_LABELS[dec],
                    "reasons": reasons_list[idx],
                    "ood_flags": ood_flags[idx],
                    "model_version": self.model_version,
                }
            )
        return results
