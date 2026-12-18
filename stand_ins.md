# Stand-Ins, Assumptions & Environment Limitations (`stand_ins.md`)

## Environment Verification & Limitations (Tested & Honestly Reported)

| Item | Specification | Actual Status / Stand-In | Impact & Verification |
|---|---|---|---|
| Public Cloud API Deployment | Deployed to a public URL | **Not deployed.** Free hosting platforms (Render, Railway, Fly.io, Hugging Face) require interactive account creation, OAuth login, or payment verification. | FastAPI service (`app/main.py`) verified locally via both `TestClient` (`pytest`) and live `uvicorn` HTTP requests (`/health`, `/predict`). |
| Docker Build Execution | `make docker` builds container image | **Built and run successfully in this environment** (Docker `29.6.2`, `desktop-linux`). The image exposes `/health`, `/predict`, and `/predict/batch`; container health and prediction responses were verified, including unseen-tenant `REVIEW`. | `Dockerfile`/`docker-compose.yml` are validated by an actual build and container run. Earlier attempts in a different session failed when the daemon was unavailable; that is no longer the current status. |
| `make` & Linux Shell on Windows | `make run`, `make predict`, `make test` | **Verified with `mingw32-make` (GNU Make 3.82.90)**: `make test` (10 passed), `make predict INPUT=... OUTPUT=...`, and `make run` all executed successfully. | The Makefile auto-detects `.venv/Scripts/python.exe` on Windows; no Linux shell is required for these targets. |
| Clean-Clone Verification | Runs from a clean clone | **Verified twice.** (1) Copied project files (excluding `train.csv`, `.env`, `reports/`, `.venv`) to a clean temporary directory: `pytest` reported `10 passed` and `scripts.predict` generated `job_id,p_fail,decision` output. (2) Copied source + `train.csv` to a second clean directory: `python -m src.train` completed and selected Logistic Regression with Platt calibration. | Confirms the API/CLI/tests need only `artifacts/`, while full training reproduces from `train.csv` with no hidden local files. |
| Batch Benchmark Transport | `POST /predict/batch` 1,000 rows < 2s | Measured via FastAPI `TestClient` (in-process ASGI including Pydantic validation, JSON serialization, inference, and top-3 explanations): `mean=94.76ms`, `p50=75.24ms`, `p95=163.45ms`, `max=185.13ms`. | Nearly 20x faster than the 2,000 ms budget; live single-request HTTP transport also verified on `uvicorn`. |

## Modelling & Policy Assumptions

1. **Unconditional unseen-tenant abstention (`UNSEEN_TENANT_POLICY=always`)**:
   - All unseen tenants (`tenant_id` not in Jan–Apr training reference) unconditionally receive `decision = -1` (`REVIEW`) with HTTP `200`, while still returning a fallback calibrated `p_fail`. On the mixed June cohort, 12/60 tenants are unseen (`20%` of tenants, `19.72%` of June rows); `20.26%` of jobs go to review (`expected_cost = 2.0890/job`). The 6,743-row mixed cohort partitions into 5,413 seen-tenant + 1,330 unseen-tenant rows.
2. **`scikit-learn >= 1.10.0` `LogisticRegression(alpha=5.0)`**:
   - `scikit-learn 1.10.0` deprecated `C` in `LogisticRegression` in favor of `alpha = 1/C` with `l1_ratio=0.0` (L2 penalty). `requirements.txt` pins `scikit-learn>=1.10.0` so clean installs match this exact estimator parameter.
3. **Multivariate OOD threshold (`mv_quantile=0.995`)**:
   - `0.5%` of extreme joint feature combinations in training set the Mahalanobis distance boundary over `[log_size_mb, log_latency_ms, concurrent_jobs, queue_depth, log_n_chunks]`, complementing hard min/max bounds.
4. **Production model training window**:
   - `artifacts/model_bundle.joblib` retains the Jan–Apr base fit + May Platt calibrator so calibration and `reference_stats.json` remain strictly leakage-free and consistent with June evaluation metrics.
5. **Input schema strictness**:
   - `POST /predict` uses `extra="forbid"` so accidentally sending post-completion leakage columns returns HTTP `422`. `scripts/predict.py` selects strictly `KNOWN_AT_START_COLUMNS` from CSVs.
