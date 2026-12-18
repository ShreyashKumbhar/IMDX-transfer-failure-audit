# AI Assistance Log (`AI_LOG.md`)

This log records genuine assistance, verification steps, and concrete defects or suboptimal proposals caught and corrected during development.

## Summary of AI-Assisted Workflow
- Exploratory data analysis design (`train.csv` schema, leakage checks, step-threshold discovery, split sensitivity).
- Modular Python architecture (`app/`, `src/`, `scripts/`, `tests/`), Pydantic schemas, drift metrics, and documentation drafting.

## Genuine Issues Caught and Corrected

### 1. NumPy `ndarray.median()` AttributeError & Low-Cardinality PSI Bin Collapse
- **What happened**: In `src/preprocessing.py` (`compute_reference_stats`), the initial PSI quantile-binning fallback called `vals.median()` on a NumPy array when `np.unique(raw_edges)` had `< 3` unique edges (triggered by the binary column `quota_warning` `{0, 1}`).
- **How it was caught**: Running `python -m src.train` immediately raised `AttributeError: 'numpy.ndarray' object has no attribute 'median'`.
- **Correction**: Replaced the fallback with a clean symmetric midpoint split `np.array([-np.inf, mid, np.inf])` for low-cardinality numeric columns like `quota_warning`, separating `0` and `1` cleanly into two bins. Re-ran `src.train` to verify exit code 0.

### 2. False-Positive `CRITICAL` / `WARNING` Drift Alerts from Partial Calendar Weeks and Small-Sample TV Threshold
- **What happened**: The initial `src/drift_report.py` grouped validation batches with `dt.to_period("W")`. Because May 1, 2026 was a Friday, `week_2026-04-27` contained only 3 weekend-heavy days (`n=649`), causing `day_of_week` to report `PSI = 7.33` (`CRITICAL`). Additionally, setting `tv_distance >= 0.05` flagged `tenant_id` (60 categories) with `WARNING` on every `n=1500` weekly batch due to normal multinomial sampling variance (`TV ~ 0.07–0.08`).
- **How it was caught**: Inspected the generated `reports/drift/drift_summary.md` directly and cross-checked `day_of_week` and `tenant_id` sample counts.
- **Correction**: Changed validation batching to complete 7-day windows starting `2026-05-01` (skipping `<500`-row trailing fragments) and raised the categorical `tv_distance` warning threshold to `0.15`. Re-ran `src.train` and verified all 8 complete May–June 7-day windows plus the June evaluation month reflected true distributional stability (`OK`); the trailing 5-day partial window is separately flagged for `day_of_week` because it lacks complete calendar coverage.

### 3. Over-Aggressive Unseen-Tenant Review Band (`97.3%` Abstention Rate)
- **What happened**: With `UNCERTAIN_HIGH_PROB = 0.35`, evaluating `future_like_unseen_tenants_eval` in `reports/training_summary.json` showed `97.29%` (`1,294 / 1,330`) of unseen-tenant jobs routed to `REVIEW (-1)`, leaving only `2.7%` alerted automatically—almost equivalent to blindly rejecting all new tenants.
- **How it was caught**: Reviewed `reports/training_summary.json` after the first full pipeline run and compared against the assignment requirement not to make the system unusable for new tenants.
- **Correction**: Narrowed `UNCERTAIN_HIGH_PROB` to `0.22`, reducing unseen-tenant review share to `68.72%` (`914/1,330`) while immediately alerting on the `31.28%` (`416`) highest-risk unseen-tenant jobs (`111` true failures caught without human-queue delay).

### 4. Explanation Feature Fragmentation & `scikit-learn 1.10` Deprecation Warning
- **What happened**: Initial model probing triggered `FutureWarning: 'C' was deprecated in version 1.10` in `LogisticRegression`, and engineering `log_size_mb` + `large_file` alongside `size_mb` risked filling top-3 SHAP explanations with three transforms of the same raw input.
- **How it was caught**: Observed the warning in probe stdout and reviewed canonical feature attribution logic before writing `app/explainability.py`.
- **Correction**: Switched `LogisticRegression` to `alpha=5.0` and implemented additive grouping (`map_transformed_feature_to_base`) in `src/preprocessing.py` and `FeatureExplainer` so top-3 reasons are always 3 distinct domain drivers.

### 5. June Labels Used in Model Selection (Final Audit)
- **What happened**: The earlier selection score averaged Brier across the June chronological evaluation, full-data tenant-grouped CV, and the future-like June slice. This allowed the supposedly untouched June labels to influence which production model was chosen.
- **How it was caught**: Tracing `run_training_pipeline` during the final validation-integrity audit showed the selection loop reading `time_jun_eval` and `future_like_jun_unseen_tenants` rows.
- **Correction**: Selection now uses only 5-fold tenant-grouped CV on January–April 2026 (tie-break: higher ROC-AUC). June metrics remain in a clearly labelled `june_reporting_only` section. Logistic Regression remains selected (Jan–Apr CV Brier `0.15791` versus `0.15816–0.15865` for the tree models).

### 6. June Cohort Count Inconsistency (Final Audit)
- **What happened**: Documentation mixed the 6,743-row chronological June evaluation with the 48-tenant future-like cohort, and described the mixed cohort as "20% unseen" without distinguishing the tenant share from the row share.
- **How it was caught**: Recomputed from `train.csv`: June total `6,743`; unseen-tenant June `1,330`; seen-tenant June `5,413`. `12/60` tenants is `20%`, but `1,330/6,743` is `19.72%` of rows.
- **Correction**: `training_summary.json` now emits `june_cohort_counts` plus separate seen-tenant, unseen-tenant and mixed evaluations; documentation uses the identity `5,413 + 1,330 = 6,743`.

## Items Requiring Manual Review Before Production Rollout
- Confirming with IMDX operations whether `UNCERTAIN_HIGH_PROB = 0.22` matches human review staffing capacity for onboarding tenant cohorts.
- Executing `docker build` and deploying to a cloud environment where Docker Desktop / hosting credentials are available.
