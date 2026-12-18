# Assignment Requirements Traceability (`requirements.md`)

| # | Requirement | Implementation | Evidence | Status |
|---|---|---|---|---|
| 1 | Audit all 40,000 rows & exclude 4 leakage columns with justifications | `src/data_audit.py`, `app/config.py`, `src/preprocessing.py` | `reports/data_audit.json` (`n_rows=40000`, 4 leakage cols justified & stripped) | Done |
| 2 | Experimental leakage demonstration (isolated from production) | `run_leakage_experiment()` in `src/data_audit.py` | `reports/data_audit.json` (`AUC=1.0` leaky vs `0.6235` legitimate) | Done |
| 3 | Random, time-based, tenant-grouped, and future-like validations | `src/validation.py`, `src/train.py` | `reports/results.csv`, `reports/training_summary.json` (0 tenant overlap verified) | Done |
| 4 | At least 3 models compared by ROC-AUC, PR-AUC, Brier, confusion matrix, expected cost | `DummyClassifier`, `LogisticRegression`, `RandomForest`, `LightGBM`, `XGBoost` in `src/train.py` | `reports/results.csv` (all 5 models x 4 splits) | Done |
| 5 | Probability calibration (Platt + Isotonic), Brier, ECE, reliability plot | `src/calibration.py` (calibrated on May 2026 only, evaluated on June) | `reports/figures/reliability_diagram.png`, `reports/training_summary.json` | Done |
| 6 | Cost-sensitive decision rule (20:2:4) & threshold derivation + FP doubling | `app/decision.py`, `src/evaluation.py`, `decisions.md` | `t* = 1/11 = 0.0909`, `t_double = 1/6 = 0.1667` verified in tests & `results.csv` | Done |
| 7 | OOD / abstention (`-1` REVIEW) unconditionally for unseen tenants, unseen categories, OOR numbers | `OODDetector` in `app/decision.py` (`UNSEEN_TENANT_POLICY=always`) | `tests/test_pipeline_and_policy.py`, `tests/test_api_and_cli.py`, `reports/training_summary.json` | Done |
| 8 | Standalone unlabeled drift monitoring (`drift_report.py`) | `src/drift_report.py` (PSI, KS, TV, unseen, missingness) | `reports/drift/drift_report.json`, `reports/drift/drift_summary.md` | Done |
| 9 | Faithful top-3 per-prediction explanations (not LLM-generated) | `FeatureExplainer` (LinearSHAP + TreeSHAP fallback) in `app/explainability.py` | `tests/test_pipeline_and_policy.py`, live `POST /predict` output | Done |
| 10 | FastAPI `POST /predict` & `POST /predict/batch` (<2s for 1,000 rows), 422 validation | `app/main.py`, `app/schemas.py`, `app/inference.py` | `10/10` tests pass; 1,000-row benchmark `mean=94.76ms`, `max=185.13ms`; live uvicorn verified | Done |
| 11 | Hidden future CSV CLI (`make predict INPUT=... OUTPUT=...`) | `scripts/predict.py`, `Makefile` | Verified on synthetic future CSV (`job_id,p_fail,decision`), API parity, & clean-clone folder | Done |
| 12 | Reproducible pipeline (`make run`, fixed seed=42, `.env.example`, `requirements.txt`) | `Makefile`, `.env.example`, `requirements.txt` (`scikit-learn>=1.10.0`), `app/config.py` | `python -m src.train` runs reproducibly; clean-clone test passed; `make run`, `make predict`, `make test` verified with `mingw32-make` | Done |
| 13 | Docker (`Dockerfile`, `docker-compose.yml`) | `Dockerfile`, `docker-compose.yml` | Image built and container run verified (Docker `29.6.2`): `/health` OK, valid prediction `200`, unseen tenant `REVIEW` | Done |
| 14 | Public deployment URL | N/A (free external host requires account/auth outside sandbox) | Documented honestly in `stand_ins.md` & `README.md` | Not deployed |
| 15 | Documentation (`decisions.md`, `requirements.md`, `stand_ins.md`, `AI_LOG.md`, `README.md`) | Root markdown deliverables | All 5 files complete and verified against tool outputs | Done |
