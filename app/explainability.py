"""Faithful, deterministic per-prediction feature contribution explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from sklearn.linear_model import LogisticRegression


class FeatureExplainer:
    """Computes real per-instance feature attributions (LinearSHAP / TreeSHAP) grouped to base features."""

    def __init__(
        self,
        clf: Any,
        base_feature_map: list[str],
        background_mean: np.ndarray | None = None,
    ) -> None:
        self.clf = clf
        self.base_feature_map = base_feature_map
        self.unique_features = list(dict.fromkeys(base_feature_map))
        self._feat_to_group_idx = {f: idx for idx, f in enumerate(self.unique_features)}

        # Precompute sparse-like grouping matrix (n_transformed, n_unique_base) for fast vectorized aggregation
        n_trans = len(base_feature_map)
        n_base = len(self.unique_features)
        group_mat = np.zeros((n_trans, n_base), dtype=float)
        for j, base_name in enumerate(base_feature_map):
            group_mat[j, self._feat_to_group_idx[base_name]] = 1.0
        self._group_matrix = group_mat

        self.is_linear = isinstance(clf, LogisticRegression)
        if self.is_linear:
            self._coef = np.asarray(clf.coef_[0], dtype=float)
            self._bg_mean = (
                np.asarray(background_mean, dtype=float)
                if background_mean is not None
                else np.zeros(n_trans, dtype=float)
            )
            self._tree_explainer = None
        else:
            self._coef = None
            self._bg_mean = None
            self._tree_explainer = shap.TreeExplainer(clf)

    def compute_grouped_contributions(self, X_transformed: np.ndarray) -> np.ndarray:
        """Return array of shape (n_rows, n_unique_base) with additive log-odds contributions."""
        X = np.asarray(X_transformed, dtype=float)
        if self.is_linear:
            # Exact LinearSHAP under training background mean: w_j * (x_j - E[X_j])
            raw_contribs = (X - self._bg_mean) * self._coef
        else:
            shap_vals = self._tree_explainer.shap_values(X)
            if isinstance(shap_vals, list):
                raw_contribs = np.asarray(shap_vals[1], dtype=float)
            elif shap_vals.ndim == 3:
                raw_contribs = np.asarray(shap_vals[:, :, 1], dtype=float)
            else:
                raw_contribs = np.asarray(shap_vals, dtype=float)

        return raw_contribs @ self._group_matrix

    def top_k_reasons(
        self, X_transformed: np.ndarray, k: int = 3
    ) -> list[list[dict[str, Any]]]:
        """Return top-k reasons per row sorted deterministically by |contribution| descending."""
        grouped = self.compute_grouped_contributions(X_transformed)
        n_rows = grouped.shape[0]
        abs_vals = np.abs(grouped)

        # Deterministic partial sort using negative |val| and feature index tie-break
        reasons_all: list[list[dict[str, Any]]] = []
        for i in range(n_rows):
            row_vals = grouped[i]
            row_abs = abs_vals[i]
            # Sort descending by |contribution|, tie-break by feature name ascending
            top_indices = sorted(
                range(len(self.unique_features)),
                key=lambda idx: (-float(row_abs[idx]), self.unique_features[idx]),
            )[:k]
            row_reasons = []
            for idx in top_indices:
                val = float(row_vals[idx])
                row_reasons.append(
                    {
                        "feature": self.unique_features[idx],
                        "contribution": round(val, 5),
                        "direction": "increases_risk" if val >= 0.0 else "decreases_risk",
                    }
                )
            reasons_all.append(row_reasons)
        return reasons_all
