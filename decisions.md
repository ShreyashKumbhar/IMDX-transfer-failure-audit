# Architectural & Modelling Decisions (`decisions.md`)

## Assignment Questions

### Q1: Excluded Leakage Columns and Least Obvious Leakage
Four post-completion columns in `train.csv` were excluded from all production features, calibration, and inference schemas:

1. **`actual_duration_s`**: Total elapsed transfer duration after the job finishes or fails; unknown when the job starts.
2. **`retry_count`**: Number of retries performed during execution (`0` for all 31,821 succeeded jobs, `1–5` for all 8,179 failed jobs); only exists post-execution.
3. **`partial_bytes_transferred`**: Bytes transferred before failure or completion; only observed after the transfer stops.
4. **`error_code`**: Failure reason code (`AUTH_FAIL`, `CHECKSUM_FAIL`, `CONN_RESET`, `QUOTA_EXCEEDED`, `TIMEOUT`), populated (`100%`) when `failed == 1` and missing (`NaN`, `100%`) when `failed == 0`.

Additional non-feature exclusions:
- **`job_id`**: Preserved strictly as an output row identifier (uncorrelated with timestamp `r = -0.0037` and target `r = -0.0024`).
- **Raw `job_start_ts`**: Used only for chronological splitting, drift batching, and validating `hour_of_day`/`day_of_week`; never fed as a numeric epoch or date feature because future test timestamps (`> 2026-06-30`) would extrapolate monotonically.

**Least obvious leakage column:** `partial_bytes_transferred` (closely followed by `actual_duration_s`). At first glance, `partial_bytes_transferred` looks like a continuous byte counter whose raw values overlap heavily between small succeeded files and large failed files (mean `853.5 MB` for successes vs `542.6 MB` for failures). However, dividing by `size_mb * 1024^2` reveals `[0.999994, 1.000000]` for all 31,821 succeeded jobs versus `<= 0.899962` for all 8,179 failed jobs. Similarly, `actual_duration_s` is bounded at `<= 300s` for failed jobs while large succeeded transfers reach `11,255s`. Even with `error_code` and `retry_count` removed, a model using only `actual_duration_s` + `partial_bytes_transferred` achieved `ROC-AUC = 1.0000` on June 2026!

**Isolated leakage experiment (June 2026 eval, n=6,743; strictly isolated from production):**
| Variant | ROC-AUC | PR-AUC | Brier | Expected Cost |
|---|---:|---:|---:|---:|
| Legitimate (known-at-start only, HGB) | 0.6235 | 0.2847 | 0.1541 | 1.6034 |
| Invalid subtle leakage (`actual_duration_s` + `partial_bytes_transferred`) | 1.0000 | 1.0000 | 3.56e-13 | 0.0000 |
| Invalid full leakage (all 4 post-completion columns) | 1.0000 | 1.0000 | 1.30e-14 | 0.0000 |

---

### Q2: Why Random Splitting Produced Overly Optimistic Estimates
On `train.csv` (40,000 jobs, 60 tenants, Jan–Jun 2026), stratified 80/20 random splitting mixes jobs from the same months and all 60 tenants across train and test. Because tenant-level failure rates range from `15.1%` (`tenant_050`) to `28.1%` (`tenant_020`) and persist across time (`r = 0.647` between Jan–Apr and May–Jun), random splitting lets the model memorize tenant baselines and same-period conditions.

Observed generalization drop across splits (from `reports/results.csv`):

| Model | Random 80/20 ROC-AUC (PR-AUC) | Time Jun Eval ROC-AUC (PR-AUC) | Tenant-Grouped 5-Fold ROC-AUC (PR-AUC) | Future-Like Jun + Unseen Tenants ROC-AUC (PR-AUC) |
|---|---:|---:|---:|---:|
| `logistic_regression` | 0.6376 (0.3117) | 0.6305 (0.2923) | 0.6247 (0.2961) | 0.6055 (0.2940) |
| `lightgbm` | 0.6366 (0.3062) | 0.6261 (0.2885) | 0.6227 (0.2923) | 0.6080 (0.2957) |
| `xgboost` | 0.6360 (0.3077) | 0.6253 (0.2882) | 0.6234 (0.2931) | 0.6090 (0.2958) |
| `random_forest` | 0.6314 (0.3036) | 0.6206 (0.2794) | 0.6206 (0.2872) | 0.6093 (0.2907) |

Relative to Random 80/20, `logistic_regression` drops by `-0.0071` ROC-AUC on future time (`0.6305`), `-0.0129` on unseen tenants (`0.6247`), and `-0.0321` on combined future-time + unseen-tenant evaluation (`0.6055`).

**Strict tenant-exclusion verification in Future-Like split**:
In `get_future_like_split()` (`src/validation.py`), the 60 tenants are partitioned deterministically (`seed=42`) into 48 seen tenants (`Jan–Apr train n=21,308`, `May calibration n=5,392`) and 12 completely unseen evaluation tenants (`June eval n=1,330`). Programmatic assertions in `src/train.py` confirm `0` tenant overlap between `train` and `eval` and `0` tenant overlap between `May calibration` and `June eval`.

---

### Q3: Alert Threshold Derivation, Cost Savings Analysis, and Doubling False-Alarm Cost
Let $p = P(\text{failed} = 1 \mid X)$ be the failure probability. Under the cost matrix ($\text{FN} = 20$, $\text{FP} = 2$, $\text{REVIEW} = 4$):
- Expected cost of predicting **OK (`0`)**: $E[\text{cost}(\text{OK})] = 20 \cdot p + 0 \cdot (1 - p) = 20p$
- Expected cost of predicting **ALERT (`1`)**: $E[\text{cost}(\text{ALERT})] = 0 \cdot p + 2 \cdot (1 - p) = 2(1 - p)$
- Expected cost of **REVIEW (`-1`)**: $E[\text{cost}(\text{REVIEW})] = 4$

ALERT is optimal over OK when:
$$2(1 - p) \le 20p \iff 2 - 2p \le 20p \iff 22p \ge 2 \iff p \ge \frac{2}{22} = \frac{1}{11} \approx 0.090909$$

Crucially, $\min(20p, 2(1 - p)) \le 2(1 - 1/11) = 1.818 < 4$ for every $p \in [0, 1]$, so human review (`4`) is **never** cheaper than an alert under in-distribution calibrated probabilities; review exists solely as an OOD safeguard when $p$ cannot be trusted. Using a naive `0.5` threshold yields June expected cost `3.9122` (missing almost every failure) versus `1.5981` at $t^* = 1/11$.

**Why the cost improvement over Always-Alert is small (or zero after Platt scaling):**
- On June 2026 (`n=6,743`, `1,337` failures, `5,406` successes), **Always-Alert** incurs `5,406 * 2 = 10,812.0` total cost (`1.603441/job`).
- Uncalibrated `logistic_regression` at $t^* = 1/11$ predicts `OK` on `73` low-risk jobs (`68` TN, `5` FN), yielding `5,338 * 2 + 5 * 20 = 10,776.0` total cost (`1.598102/job`) — a real but modest savings of **`36.0` cost units (`0.005339/job`, or `0.33%`)**.
- After Platt calibration, `p_fail` shifts slightly upward at the lower tail (due to May's `20.64%` failure rate vs June's `19.83%`), putting all 6,743 jobs above `0.0909`, so Platt-calibrated expected cost equals Always-Alert (`10,812.0` / `1.603441/job`, `0.0` savings).
- **Root cause**: A `10:1` FN/FP cost asymmetry puts the Bayes-optimal threshold at `9.09%`, while the dataset's base failure rate is `20.45%` and even the empirically safest risk slice (low concurrency, low queue, low latency, small non-archive non-SFTP files, no quota warning) still fails `~7–11%` of the time. Consequently, nearly every transfer legitimately exceeds `9.09%` failure risk, and we intentionally do **not** alter the mathematically optimal threshold. The model's discrimination (`ROC-AUC = 0.6305`) yields major cost savings as soon as false alarms become more expensive or alert capacity is constrained.

**If false-alarm cost doubles ($2 \to 4$):**
$$4(1 - p) \le 20p \iff 24p \ge 4 \iff p \ge \frac{4}{24} = \frac{1}{6} \approx 0.166667$$
On the June evaluation set (`logistic_regression`), doubling FP cost raises the threshold from `9.09%` to `16.67%`, cutting the alert rate from `98.92%` down to `61.32%` and reducing expected cost from Always-Alert's `3.2069/job` (`21,624.0` total) to **`2.8842/job`** (`19,448.0` total) — a savings of `2,176` cost units (`10.06%`).

---

### Q4: Abstention (OOD) Policy, Review Share, and Trade-Offs
Invalid or malformed inputs (negative size, `hour_of_day > 23`, `quota_warning` not in `{0, 1}`, missing fields, or injected post-completion leakage columns) are rejected at the API boundary with **HTTP 422**. Valid but unfamiliar inputs unconditionally trigger **REVIEW (`-1`)** via `OODDetector` (`app/decision.py`), fitted exclusively on Jan–Apr 2026 training data:

1. **Unseen tenants (`UNSEEN_TENANT_POLICY=always`)**: Any `tenant_id` not present in the training set unconditionally receives `decision = -1` (`REVIEW`) while still returning a calibrated fallback `p_fail` and HTTP `200` (never rejected as 422).
2. **Unseen non-tenant categoricals or chunk size**: Any unseen `file_type`, `protocol`, `source`, `region`, or `chunk_size_mb` outside `{4, 8, 16, 32, 64}` unconditionally receives `REVIEW`.
3. **Univariate numerical range violation**: Values below training min or above training max (`size_mb` outside `[0.1, 50000]`, `dest_latency_ms > 7502`, `concurrent_jobs > 20`, `queue_depth > 150`) unconditionally receive `REVIEW`.
4. **Multivariate Mahalanobis novelty**: Distance on `[log_size_mb, log_latency_ms, concurrent_jobs, queue_depth, log_n_chunks]` above the `99.5th` training percentile receives `REVIEW`. This addresses the limitation of min/max checks alone, which miss unusual joint combinations inside the bounding box and are overly sensitive to single extreme training outliers (`dest_latency_ms = 7502`).

**Measured abstention impact:**
- **June chronological eval (production 60-tenant model; all June jobs, n=6,743; every tenant was seen in Jan–Apr)**:
  - Without abstention: `0%` reviewed, `expected_cost = 1.6034/job`.
  - With abstention: **`0.68%` reviewed** (`46/6,743` multivariate tail anomalies), observed failure rate among reviewed jobs = **`28.26%`** (vs `19.83%` overall), `expected_cost = 1.6209/job` (`+0.0175/job` safety premium).
- **Future-like pure unseen-tenant slice (12 unseen tenants in June, n=1,330)**:
  - With unconditional unseen-tenant `REVIEW (-1)`: **`100.0%` reviewed** (`1,330/1,330`, `review_failure_rate = 19.77%`), `expected_cost = 4.0000/job`.
- **Future-like seen-tenant June slice (48 seen tenants, n=5,413 = 6,743 − 1,330)**:
  - Without abstention: `expected_cost = 1.6032/job`.
  - With abstention: **`0.67%` reviewed** (`36/5,413`, `review_failure_rate = 22.22%`), `expected_cost = 1.6194/job`.
- **Future-like mixed June cohort (48-tenant model on all June jobs: 5,413 seen-tenant + 1,330 unseen-tenant = 6,743; 12/60 tenants unseen, i.e. `20%` of tenants but `19.72%` of rows)**:
  - With unconditional unseen-tenant `REVIEW (-1)`: **`20.26%` reviewed** (`1,366/6,743`, `review_failure_rate = 19.84%`), **`79.74%` alerted** (`5,377` jobs), `expected_cost = 2.0890/job` vs `1.6034/job` without abstention.
- **Cohort arithmetic**: mixed `6,743` = seen-tenant `5,413` + unseen-tenant `1,330`. The `n=6,743` chronological evaluation is a different cohort construction: it applies the 60-tenant model to all June rows, so no tenant is unseen there.
- **Trade-off**: Reviewing all unseen tenants costs `4.0/job` whenever new tenants onboard and guarantees human inspection before trusting predictions on unknown customer baselines. (An optional `UNSEEN_TENANT_POLICY=uncertain` config mode was also benchmarked—routing `68.72%` of unseen-tenant jobs to review and alerting the top `31.28%`—but disabled by default so unseen tenants unconditionally receive `decision = -1` as required.)

---

### Q5: Most Harmful Future Distribution Changes and Monitoring Strategy
1. **Concept drift ($P(\text{failed} \mid X)$ shift)**: Infrastructure upgrades, SFTP server patches, new storage quota enforcement, or region-level outages can change failure rates for identical input features.
2. **Covariate shifts in primary risk drivers**: Increased `quota_warning` prevalence, higher `concurrent_jobs` (`>= 16`) or `queue_depth` (`>= 100`), elevated `dest_latency_ms` (`>= 500`), or larger `size_mb` (`>= 1000`).
3. **New tenant cohorts & new transfer channels**: Unseen `tenant_id`s trigger review spikes under the unconditional review rule, and new protocols/file types fall outside training support.

**Monitoring strategy (`src/drift_report.py`)**: Unlabeled production batches are compared weekly against the Jan–Apr training reference (`artifacts/reference_stats.json`) using PSI (warn `>= 0.10`, critical `>= 0.25`), two-sample KS tests (`alpha = 0.01`), categorical Total Variation distance (`>= 0.15`), unseen value counts, and missingness deltas. Once post-completion outcomes arrive (`failed`), operators must pair feature drift alerts with delayed label metrics (rolling Brier score, ECE, and missed-failure rate) to separate benign covariate shift from true concept drift.

---

### Q6: What This Dataset Cannot Establish
1. **Post-deployment concept drift**: Without future post-completion labels (`failed`), unlabeled feature drift cannot prove model degradation—only input novelty.
2. **Causal effect of operator interventions**: The dataset contains observational job outcomes without intervention records, so it cannot tell us what fraction of alerted failures are actually preventable (e.g., `AUTH_FAIL` or `QUOTA_EXCEEDED` vs transient network resets).
3. **Unobserved root causes**: Missing context includes tenant SLA tier, credential expiration state, upstream ISP/AWS regional health, and payload corruption prior to transfer.
4. **Generalization to genuinely new customer populations**: The 60 tenants in Jan–Jun 2026 have stable workloads (`602–730` jobs each, uniform across months). Real future onboarding cohorts may exhibit bursty, multi-modal patterns not captured by Tenant-Grouped CV.

---

## Feature Engineering Leakage Audit, Model Selection, Calibration & Drift

- **Zero June leakage in feature engineering (`reports/feature_selection_jan_apr.json`)**: All engineered thresholds and features were independently verified on **January–April 2026 only (`n=26,577`)**, strictly excluding May and June:
  - `hour_of_day in {2,3,4}`: `24.58%` vs `19.98%`; `concurrent_jobs >= 16`: `26.96%` vs `18.52%`; `queue_depth >= 100`: `24.66%` vs `18.48%`; `size_mb >= 1000`: `27.24%` vs `19.63%`; `dest_latency_ms >= 500`: `28.82%` vs `20.27%`; `protocol == "sftp"`: `25.32%` vs `19.40%`; `file_type in {"zip", "tar.gz"}`: `23.17%` vs `19.68%`; `quota_warning == 1`: `34.78%` vs `19.30%`.
  - 4-fold `StratifiedGroupKFold` CV ablation within Jan–Apr alone improved `ROC-AUC` from `0.6087` (raw) to `0.6251` (engineered) and reduced `Brier` from `0.15923` to `0.15797`.
- **Logistic Regression configuration (`scikit-learn 1.10.0`)**: Inspected directly on the serialized estimator in `artifacts/model_bundle.joblib`: `LogisticRegression(alpha=5.0, l1_ratio=0.0, C='deprecated', max_iter=1000, random_state=42, solver='auto')`. In `scikit-learn >= 1.10`, `C` was deprecated in favor of `alpha = 1 / C` (with `l1_ratio=0.0` for L2 regularization: `0.5 * alpha / n_samples * ||w||_2^2`), so `alpha=5.0` corresponds to `C = 0.2` in earlier `scikit-learn` versions. `requirements.txt` pins `scikit-learn>=1.10.0` accordingly.
- **Model selection rationale**: Selection uses only 5-fold tenant-grouped CV on Jan–Apr 2026 (the same pre-June window used for GBDT tuning); May and June labels are not used. Regularized `logistic_regression` achieved the lowest mean CV Brier (`0.15791`) and highest mean CV ROC-AUC (`0.62601`), ahead of XGBoost (`0.15816`, `0.62241`), LightGBM (`0.15828`, `0.62091`) and Random Forest (`0.15865`, `0.61894`). It also provides exact deterministic LinearSHAP explanations in milliseconds. June metrics are reported separately and do not influence selection; on untouched June the selected Logistic Regression reached ROC-AUC `0.63049`, Brier `0.15357`, and uncalibrated expected cost `1.59810/job`.
- **Calibration results (`reports/figures/reliability_diagram.png`)**: Calibrated on May 2026 (`n=6,680`) and evaluated on untouched June 2026 (`n=6,743`):
  - Uncalibrated: Brier = `0.15357`, Uniform ECE = `0.00690`, Quantile ECE = `0.01265`
  - Platt / Sigmoid: Brier = `0.15351`, Uniform ECE = `0.00864`, Quantile ECE = `0.01381`
  - Isotonic: Brier = `0.15370`, Uniform ECE = `0.01226`, Quantile ECE = `0.01424`
  - **Honest assessment**: Calibration did **not** yield an overall calibration improvement on June. While Platt scaling marginally lowered Brier score by `0.00006` (and won May 3-fold CV Brier `0.15913` vs `0.15931`), it **worsened both ECE metrics** (Uniform ECE `0.00690 -> 0.00864`, Quantile ECE `0.01265 -> 0.01381`) because L2-regularized Logistic Regression already minimizes log-loss directly and May's slightly higher failure rate (`20.64%` vs June `19.83%`) shifted Platt's intercept slightly upward. Isotonic regression degraded both Brier and ECE due to bin-level overfitting on `n=6,680`.
- **Drift findings (`reports/drift/drift_summary.md`)**: Across all 8 complete 7-day validation windows (May 1 – Jun 25) and the full June evaluation month (`n=6,743`), all 14 monitored features remained `OK` (`PSI <= 0.052`, `0%` unseen categories); only the trailing 5-day partial window `week_2026-06-26` (`n=1,174`) flagged `day_of_week` due to missing Wednesday/Thursday calendar days.
