"""FastAPI service for the fake-news classifier.

Endpoints:
  - ``GET  /health``   : liveness probe
  - ``POST /predict``  : classify a text against the current champion model
  - ``POST /train``    : retrain on ``config.PROCESSED_DATA_PATH`` and (maybe) promote
  - ``POST /reload``   : clear the in-memory model cache so the next /predict refetches

The champion model is lazily loaded on the first /predict and kept in-memory
behind a threading lock. Every /predict appends a line to the JSONL request
log and additionally creates a one-off MLflow run in the ``inference`` experiment.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from threading import Lock
from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from mlflow.sklearn import load_model as load_sklearn_model
from pydantic import BaseModel, Field

from fake_news import config
from fake_news.model import train
from fake_news.monitoring import append_log_entry, build_log_entry
from fake_news.registry import CHAMPION_ALIAS, register_and_maybe_promote

logger = logging.getLogger(__name__)

_model_lock = Lock()
_model_cache: Any = None


def _bootstrap_train_if_no_champion() -> None:
    """Make sure at least one champion model exists.

    Called from the FastAPI ``lifespan`` so the service is usable right after
    ``docker compose up``. If a champion already exists we return early; if
    the processed CSV is missing we log and skip so startup never fails hard.
    """
    try:
        _get_champion_model()
        logger.info("Champion already present; skipping bootstrap training.")
        return
    except Exception:
        logger.warning("No champion found; attempting bootstrap training.")

    try:
        df = pd.read_csv(config.PROCESSED_DATA_PATH)
    except Exception as exc:
        logger.error(
            "Bootstrap training skipped: cannot read %s (%s)",
            config.PROCESSED_DATA_PATH, exc,
        )
        return

    result = train(
        df,
        tracking_uri=config.MLFLOW_TRACKING_URI,
        experiment_name=config.MLFLOW_EXPERIMENT_NAME,
    )
    register_and_maybe_promote(
        result,
        tracking_uri=config.MLFLOW_TRACKING_URI,
        model_name=config.MLFLOW_MODEL_NAME,
    )
    logger.info("Bootstrap training complete; champion promoted.")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Startup hook: bootstrap-train a model if the registry is empty."""
    _bootstrap_train_if_no_champion()
    yield


app = FastAPI(title="Fake news classifier", version="0.1.0", lifespan=lifespan)


def _get_champion_model() -> Any:
    """Return the cached champion model, loading it from the registry if needed."""
    global _model_cache
    with _model_lock:
        if _model_cache is None:
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            uri = f"models:/{config.MLFLOW_MODEL_NAME}@{CHAMPION_ALIAS}"
            _model_cache = load_sklearn_model(uri)
        return _model_cache


def _reset_model_cache() -> None:
    """Drop the cached model so the next /predict reloads it from the registry."""
    global _model_cache
    with _model_lock:
        _model_cache = None


class HealthResponse(BaseModel):
    status: str = "ok"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    prob_fake: float
    predicted_label: int


class TrainRequest(BaseModel):
    test_size: float = 0.2
    max_features: int = 10_000
    random_state: int = 42


class TrainResponse(BaseModel):
    run_id: str
    metrics: dict[str, float]
    model_name: str
    new_version: str
    promoted: bool


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        model = _get_champion_model()
    except Exception as exc:
        logger.exception("Failed to load champion model")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No champion model available: {exc}",
        ) from exc

    probs = model.predict_proba([req.text])[0]
    prob_fake = float(probs[config.FAKE_LABEL])
    predicted_label = config.FAKE_LABEL if prob_fake >= 0.5 else config.REAL_LABEL

    entry = build_log_entry(req.text, prob_fake, predicted_label)
    append_log_entry(config.REQUEST_LOG_PATH, entry)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_INFERENCE_EXPERIMENT_NAME)
    with mlflow.start_run():
        mlflow.log_dict(dict(entry), "inference.json")

    return PredictResponse(prob_fake=prob_fake, predicted_label=predicted_label)


@app.post("/train", response_model=TrainResponse)
def train_endpoint(req: TrainRequest) -> TrainResponse:
    try:
        df = pd.read_csv(config.PROCESSED_DATA_PATH)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not load training data: {exc}",
        ) from exc

    training_result = train(
        df,
        tracking_uri=config.MLFLOW_TRACKING_URI,
        experiment_name=config.MLFLOW_EXPERIMENT_NAME,
        test_size=req.test_size,
        max_features=req.max_features,
        random_state=req.random_state,
    )
    decision = register_and_maybe_promote(
        training_result,
        tracking_uri=config.MLFLOW_TRACKING_URI,
        model_name=config.MLFLOW_MODEL_NAME,
    )

    if decision.promoted:
        _reset_model_cache()

    return TrainResponse(
        run_id=training_result.run_id,
        metrics=training_result.metrics,
        model_name=decision.model_name,
        new_version=decision.new_version,
        promoted=decision.promoted,
    )


@app.post("/reload", response_model=HealthResponse)
def reload_model() -> HealthResponse:
    """Force the next /predict to refetch the champion from the registry."""
    _reset_model_cache()
    return HealthResponse()
