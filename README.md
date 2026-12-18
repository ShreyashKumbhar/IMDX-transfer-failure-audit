# IMDX Transfer Failure Early-Warning System

Production-ready machine learning system predicting whether an IMDX file transfer job will fail **at job start**, using calibrated probabilities, cost-sensitive decisioning (`20:2:4` FN/FP/Review cost matrix), out-of-distribution (OOD) abstention, faithful per-prediction explanations, unlabeled drift monitoring, and a FastAPI prediction service.

---

## Architecture Overview

```text
Track3_AI_ML/
├── app/
│   ├── config.py          # Central config, paths, cost matrix, schema constants
│   ├── decision.py        # Bayes-optimal threshold (1/11) & OOD abstention detector
│   ├── explainability.py  # Exact LinearSHAP / TreeSHAP top-3 feature reasons
│   ├── inference.py       # Shared vectorized inference engine (API + CLI)
│   ├── main.py            # FastAPI service (/health, /predict, /predict/batch)
│   └── schemas.py         # Strict Pydantic v2 validation (422 on invalid/leaky inputs)
├── src/
│   ├── data_audit.py      # 40k-row audit & isolated leakage experiment
│   ├── preprocessing.py   # Domain feature engineering & reference stats
│   ├── validation.py      # Random, Time, Tenant-Grouped & Future-Like splits
│   ├── calibration.py     # Platt scaling, Isotonic regression, ECE & reliability plot
│   ├── evaluation.py      # ROC-AUC, PR-AUC, Brier, confusion matrix, expected cost
│   ├── drift_report.py    # Standalone unlabeled drift monitor (PSI, KS, TV, unseen)
│   └── train.py           # Reproducible end-to-end training & artifact export
├── scripts/
│   ├── predict.py         # CLI for future CSV (`make predict INPUT=... OUTPUT=...`)
│   └── benchmark.py       # 1,000-row batch latency benchmark
├── tests/                 # Automated unit & integration tests (pytest)
├── artifacts/             # Serialized model_bundle.joblib & reference_stats.json
├── reports/               # results.csv, data_audit.json, training_summary.json, figures, drift
├── decisions.md           # Full answers to Q1-Q6, calibration, drift, limitations
├── requirements.md        # Requirement-by-requirement traceability table
├── stand_ins.md           # Environment stand-ins & documented assumptions
├── AI_LOG.md              # Honest record of AI assistance & defects caught
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
└── .env.example
```

---

## Tech Stack
- **ML & Calibration**: Python 3.13, `scikit-learn>=1.10.0`, `xgboost`, `lightgbm`, `scipy`, `numpy`, `pandas`, `joblib`
- **Explainability**: `shap` (exact LinearSHAP for selected Logistic Regression + `TreeExplainer` support)
- **Serving & Validation**: `fastapi`, `uvicorn`, `pydantic`
- **Testing & Visualization**: `pytest`, `httpx`, `matplotlib`

---

## Dataset & Feature Handling
- **Source**: 40,000 jobs (`2026-01-01` to `2026-06-30`), 60 tenants, overall failure rate `20.45%`.
- **Used features (known at job start)**: `tenant_id`, `file_type`, `size_mb`, `protocol`, `source`, `region`, `hour_of_day`, `day_of_week`, `concurrent_jobs`, `queue_depth`, `dest_latency_ms`, `chunk_size_mb`, `quota_warning`, plus deterministic domain features verified strictly on Jan–Apr 2026 (`log_size_mb`, `log_latency_ms`, `n_chunks`, `hour_sin/cos`, `is_night_maint`, `is_archive`, `is_sftp`, `load_pressure`, threshold flags).
- **Strictly excluded**:
  - `actual_duration_s`, `retry_count`, `partial_bytes_transferred`, `error_code` (post-completion leakage).
  - `job_id` (identifier only) and raw `job_start_ts` (used only for splitting/drift, never as a model feature).

---

## Setup & Reproducibility

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Train Full Pipeline (requires `train.csv` in repository root)
```bash
make run
# Or directly:
python -m src.train
```

### Predict on Future CSV
```bash
make predict INPUT=future.csv OUTPUT=pred.csv
# Or directly:
python -m scripts.predict --input future.csv --output pred.csv
```
Writes `job_id,p_fail,decision` (`1`=ALERT, `0`=OK, `-1`=REVIEW) preserving row order and `job_id`, handling future dates (`> 2026-06-30`), unseen tenants (`decision=-1`), unseen categories (`decision=-1`), and out-of-range numerical values (`decision=-1`) without requiring target or leakage columns.

### Run Drift Monitor, Tests, and Benchmark
```bash
python -m src.drift_report
python -m pytest -v tests/
python -m scripts.benchmark
```

---

## API Usage

Start the API server:
```bash
make api
# Or:
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### `GET /health`
```bash
curl http://localhost:8000/health
```

### `POST /predict`
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "job_fut_001",
    "tenant_id": "tenant_001",
    "file_type": "zip",
    "size_mb": 2500.0,
    "protocol": "sftp",
    "source": "api",
    "region": "eu-west-1",
    "job_start_ts": "2026-07-20 03:15:00",
    "hour_of_day": 3,
    "day_of_week": 0,
    "concurrent_jobs": 18,
    "queue_depth": 125,
    "dest_latency_ms": 620,
    "chunk_size_mb": 16,
    "quota_warning": 1
  }'
```

### `POST /predict/batch`
Accepts `{"jobs": [...]}` (1 to 1,000 jobs). Invalid payloads or injected leakage columns return **HTTP 422**. Unseen tenants, unseen categories, and out-of-range inputs return **HTTP 200** with `decision=-1` (`REVIEW`).
Measured 1,000-row batch latency (including validation + top-3 explanations): **`mean = 94.76 ms`**, **`p50 = 75.24 ms`**, **`p95 = 163.45 ms`**, **`max = 185.13 ms`** (target `< 2,000 ms`; see `reports/benchmark.json`).

---

## Docker

```bash
docker build -t imdx-failure-prediction:latest .
docker run -p 8000:8000 --env-file .env.example imdx-failure-prediction:latest
# Or:
docker compose up --build
```
Docker build and container runtime were verified in this environment (Docker `29.6.2`): the image builds, `/health` returns `status=ok`, a valid job returns `200`, and an unseen tenant returns `200` with `decision=-1` (`REVIEW`).

---

## Evaluation Results

### Model Comparison (Production 60-tenant time split on untouched June 2026, n=6,743; Threshold t*=1/11)

| Model | ROC-AUC | PR-AUC | Brier | Expected Cost (`t*=1/11`) | Cost (`FP=4`, `t=1/6`) |
|---|---:|---:|---:|---:|---:|
| `dummy_prior` | 0.5000 | 0.1983 | 0.1590 | 1.6034 | 3.2069 |
| **`logistic_regression` (Selected, `alpha=5.0`, L2)** | **0.6305** | **0.2923** | **0.1536** | **1.5981** | **2.8842** |
| `lightgbm` | 0.6261 | 0.2885 | 0.1538 | 1.6034 | 2.9014 |
| `xgboost` | 0.6253 | 0.2882 | 0.1538 | 1.6034 | 2.8978 |
| `random_forest` | 0.6206 | 0.2794 | 0.1545 | 1.6034 | 2.9144 |

- **Calibration (Platt/Sigmoid on May 2026 -> Evaluated on June 2026)**: Brier improved marginally (`0.15357 -> 0.15351`), while both ECE metrics **worsened** (Uniform ECE `0.00690 -> 0.00864`, Quantile ECE `0.01265 -> 0.01381`), so calibration did **not** yield an overall calibration improvement over already log-loss-regularized Logistic Regression. See `reports/figures/reliability_diagram.png`.
- **Cost & Abstention Impact**: At `t*=1/11`, uncalibrated `logistic_regression` saves `36.0` cost units (`0.0053/job`, `0.33%`) over Always-Alert (`1.5981` vs `1.6034`), while Platt-calibrated probabilities alert on all June jobs (`1.6034/job`, `0.0` savings) because the `10:1` FN/FP ratio puts `t*` (`9.09%`) near the dataset's irreducible risk floor. With OOD abstention active: `0.68%` reviewed on the June chronological cohort (`28.26%` failure rate among reviewed anomalies, `1.6209/job`); `100%` reviewed on the pure unseen-tenant slice (1,330 rows, `4.0000/job`); `0.67%` reviewed on the seen-tenant June slice (5,413 rows, `1.6194/job`); `20.26%` reviewed on the mixed June cohort (6,743 rows = 5,413 seen + 1,330 unseen; 12/60 tenants unseen = 20% of tenants but 19.72% of rows, `2.0890/job`).
- **Deployment Status**: Local API verified (`TestClient` + live `uvicorn`). Not deployed to a public URL (documented in [stand_ins.md](stand_ins.md)).
