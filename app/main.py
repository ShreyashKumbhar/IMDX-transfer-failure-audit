"""FastAPI service for real-time and batch IMDX transfer failure prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from app.inference import ModelPredictor
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    JobPredictRequest,
    PredictResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load trained model bundle once at startup."""
    app.state.predictor = ModelPredictor()
    yield


app = FastAPI(
    title="IMDX Transfer Failure Early-Warning API",
    version="1.0.0",
    description="Calibrated, cost-sensitive, explainable failure risk prediction at job start.",
    lifespan=lifespan,
)


def _get_predictor(request: Request) -> ModelPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        predictor = ModelPredictor()
        request.app.state.predictor = predictor
    return predictor


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor = _get_predictor(request)
    return HealthResponse(
        status="ok",
        model_version=predictor.model_version,
        model_name=predictor.model_name,
        calibrator_name=predictor.calibrator_name,
    )


@app.post("/predict", response_model=PredictResponse)
def predict_single(payload: JobPredictRequest, request: Request) -> PredictResponse:
    predictor = _get_predictor(request)
    df = pd.DataFrame([payload.model_dump()])
    try:
        preds = predictor.predict_df(df, include_reasons=True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(**preds[0])


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    predictor = _get_predictor(request)
    df = pd.DataFrame([job.model_dump() for job in payload.jobs])
    try:
        preds = predictor.predict_df(df, include_reasons=True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BatchPredictResponse(
        predictions=[PredictResponse(**p) for p in preds],
        count=len(preds),
        model_version=predictor.model_version,
    )
