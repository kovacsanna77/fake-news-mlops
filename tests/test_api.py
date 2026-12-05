"""Tests for the FastAPI service."""

import json
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow.sklearn import log_model as log_sklearn_model

from fake_news import api, config
from fake_news.model import TrainingResult, build_pipeline
from fake_news.registry import register_and_maybe_promote


@pytest.fixture(autouse=True)
def _reset_model_cache() -> Iterator[None]:
    """Keep the module-level model cache clean between tests."""
    api._reset_model_cache()
    yield
    api._reset_model_cache()


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app)


def _register_champion(tracking_uri: str, model_name: str, f1: float = 0.9) -> None:
    """Train a tiny model, register it, and promote to champion."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("api-setup")
    with mlflow.start_run() as run:
        mlflow.log_metric("f1", f1)
        pipe = build_pipeline(max_features=20)
        pipe.fit(
            ["fake lies conspiracy hoax", "real truth verified report"] * 4,
            [config.FAKE_LABEL, config.REAL_LABEL] * 4,
        )
        log_sklearn_model(sk_model=pipe, name="model")
        run_id = str(run.info.run_id)
    result = TrainingResult(
        run_id=run_id,
        metrics={"f1": f1},
        model_uri=f"runs:/{run_id}/model",
    )
    register_and_maybe_promote(
        result, tracking_uri=tracking_uri, model_name=model_name
    )


def _write_synthetic_training_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(20):
        rows.append({config.TEXT_COLUMN: f"conspiracy lies hoax {i}", config.LABEL_COLUMN: config.FAKE_LABEL})
        rows.append({config.TEXT_COLUMN: f"verified truth report {i}", config.LABEL_COLUMN: config.REAL_LABEL})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point all MLflow / log / data paths at tmp_path."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setattr(config, "MLFLOW_MODEL_NAME", "api-test-model")
    monkeypatch.setattr(config, "REQUEST_LOG_PATH", tmp_path / "logs" / "requests.jsonl")
    monkeypatch.setattr(config, "PROCESSED_DATA_PATH", tmp_path / "data.csv")
    return tmp_path


# ---------------------------------------------------------------- /health

def test_health_returns_ok(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ---------------------------------------------------------------- /predict

def test_predict_without_champion_returns_503(
    client: TestClient, api_env: Path
) -> None:
    resp = client.post("/predict", json={"text": "hello"})
    assert resp.status_code == 503
    assert "No champion" in resp.json()["detail"]


def test_predict_returns_probability_and_logs(
    client: TestClient, api_env: Path
) -> None:
    _register_champion(config.MLFLOW_TRACKING_URI, config.MLFLOW_MODEL_NAME)

    resp = client.post("/predict", json={"text": "breaking fake conspiracy story"})

    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["prob_fake"] <= 1.0
    assert body["predicted_label"] in {config.FAKE_LABEL, config.REAL_LABEL}

    # JSONL request log was written.
    log_lines = config.REQUEST_LOG_PATH.read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 1
    entry = json.loads(log_lines[0])
    assert entry["prob_fake"] == body["prob_fake"]
    assert entry["predicted_label"] == body["predicted_label"]
    assert entry["word_count"] == 4
    assert entry["text_length"] == len("breaking fake conspiracy story")

    # MLflow inference run with the JSON artifact exists.
    client_mlf = mlflow.MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    exp = client_mlf.get_experiment_by_name(config.MLFLOW_INFERENCE_EXPERIMENT_NAME)
    assert exp is not None
    runs = client_mlf.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    artifacts = {a.path for a in client_mlf.list_artifacts(runs[0].info.run_id)}
    assert "inference.json" in artifacts


def test_predict_rejects_empty_text(client: TestClient, api_env: Path) -> None:
    resp = client.post("/predict", json={"text": ""})
    assert resp.status_code == 422


def test_predict_second_call_uses_cached_model(
    client: TestClient, api_env: Path
) -> None:
    _register_champion(config.MLFLOW_TRACKING_URI, config.MLFLOW_MODEL_NAME)

    first = client.post("/predict", json={"text": "hello"})
    assert first.status_code == 200
    cached_after_first = api._model_cache

    second = client.post("/predict", json={"text": "world"})
    assert second.status_code == 200
    # The cache object must be the same instance; no reload happened.
    assert api._model_cache is cached_after_first


# ---------------------------------------------------------------- /reload

def test_reload_clears_cache(client: TestClient, api_env: Path) -> None:
    _register_champion(config.MLFLOW_TRACKING_URI, config.MLFLOW_MODEL_NAME)

    # Prime the cache via /predict.
    client.post("/predict", json={"text": "some text"})
    assert api._model_cache is not None

    resp = client.post("/reload")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert api._model_cache is None


# ---------------------------------------------------------------- /train

def test_train_endpoint_promotes_first_model(
    client: TestClient, api_env: Path
) -> None:
    _write_synthetic_training_csv(config.PROCESSED_DATA_PATH)

    resp = client.post(
        "/train",
        json={"test_size": 0.3, "max_features": 50, "random_state": 42},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"]
    assert body["promoted"] is True
    assert body["new_version"] == "1"
    assert body["model_name"] == config.MLFLOW_MODEL_NAME
    assert "f1" in body["metrics"]


def test_train_endpoint_without_data_returns_500(
    client: TestClient, api_env: Path
) -> None:
    # No CSV written to config.PROCESSED_DATA_PATH.
    resp = client.post("/train", json={})
    assert resp.status_code == 500
    assert "Could not load training data" in resp.json()["detail"]


def test_train_endpoint_does_not_promote_identical_model(
    client: TestClient, api_env: Path
) -> None:
    """Retraining with identical params yields the same F1 -> strict gt -> no promote."""
    _write_synthetic_training_csv(config.PROCESSED_DATA_PATH)
    payload = {"test_size": 0.3, "max_features": 50, "random_state": 42}

    first = client.post("/train", json=payload).json()
    assert first["promoted"] is True

    second = client.post("/train", json=payload).json()
    assert second["promoted"] is False
    assert second["new_version"] == "2"
    assert second["metrics"]["f1"] == first["metrics"]["f1"]


# ---------------------------------------------------------------- lifespan

def test_lifespan_bootstrap_trains_when_no_champion(api_env: Path) -> None:
    """Startup trains + promotes a model when the registry is empty."""
    _write_synthetic_training_csv(config.PROCESSED_DATA_PATH)

    with TestClient(api.app):
        pass  # entering/exiting runs the lifespan

    mlflow_client = mlflow.MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    champion = mlflow_client.get_model_version_by_alias(
        name=config.MLFLOW_MODEL_NAME, alias="champion"
    )
    assert str(champion.version) == "1"


def test_lifespan_skips_training_when_champion_already_exists(api_env: Path) -> None:
    """Startup leaves the registry untouched when there is already a champion."""
    _register_champion(config.MLFLOW_TRACKING_URI, config.MLFLOW_MODEL_NAME)

    with TestClient(api.app):
        pass

    mlflow_client = mlflow.MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    versions = mlflow_client.search_model_versions(
        f"name='{config.MLFLOW_MODEL_NAME}'"
    )
    # Only the single champion we pre-registered exists.
    assert len(versions) == 1


def test_lifespan_skips_training_when_csv_missing(
    api_env: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Startup logs and returns if the processed CSV is missing."""
    # No CSV is written to config.PROCESSED_DATA_PATH, and no champion exists.
    with caplog.at_level("ERROR", logger="fake_news.api"):
        with TestClient(api.app):
            pass
    assert any("Bootstrap training skipped" in rec.message for rec in caplog.records)
