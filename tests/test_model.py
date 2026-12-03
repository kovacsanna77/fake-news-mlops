"""Tests for the model pipeline, evaluator and MLflow-tracked training."""

from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow.sklearn import load_model as load_sklearn_model

from fake_news import config
from fake_news.model import TrainingResult, build_pipeline, evaluate_classification, train


def test_build_pipeline_has_expected_steps() -> None:
    pipe = build_pipeline()
    assert [name for name, _ in pipe.steps] == ["tfidf", "clf"]


def test_build_pipeline_wires_parameters_through() -> None:
    pipe = build_pipeline(
        max_features=100, ngram_range=(1, 1), c_regularization=0.5, random_state=0
    )
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    assert tfidf.max_features == 100
    assert tfidf.ngram_range == (1, 1)
    assert clf.C == 0.5
    assert clf.random_state == 0


def test_build_pipeline_fits_and_predicts_on_tiny_corpus() -> None:
    texts = [
        "fake news lies hoax conspiracy",
        "real news truth factual report",
        "another fake story made up",
        "verified article genuine source",
    ] * 6
    labels = [1, 0, 1, 0] * 6
    pipe = build_pipeline(max_features=50, random_state=42)
    pipe.fit(texts, labels)
    preds = pipe.predict(texts)
    assert len(preds) == len(labels)
    correct = sum(int(p) == y for p, y in zip(preds, labels))
    assert correct / len(labels) >= 0.9


def test_evaluate_classification_perfect_score() -> None:
    metrics = evaluate_classification([1, 0, 1, 0, 1], [1, 0, 1, 0, 1])
    assert metrics == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_evaluate_classification_mixed_scores_in_range() -> None:
    metrics = evaluate_classification([1, 1, 0, 0], [1, 0, 0, 1])
    assert metrics["accuracy"] == 0.5
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_evaluate_classification_zero_division_returns_zero() -> None:
    metrics = evaluate_classification([1, 1, 0, 0], [0, 0, 0, 0])
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Small balanced dataset the TF-IDF + LogReg pipeline can fit stably."""
    fake_texts = [f"conspiracy lies hoax fake story number {i}" for i in range(20)]
    real_texts = [f"verified real article genuine official report {i}" for i in range(20)]
    return pd.DataFrame(
        {
            config.TEXT_COLUMN: fake_texts + real_texts,
            config.LABEL_COLUMN: [config.FAKE_LABEL] * 20 + [config.REAL_LABEL] * 20,
        }
    )


def test_train_logs_params_metrics_and_artifacts(
    tmp_path: Path, synthetic_df: pd.DataFrame
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    artifact_location = (tmp_path / "artifacts").as_uri()

    result = train(
        synthetic_df,
        tracking_uri=tracking_uri,
        experiment_name="test-exp",
        artifact_location=artifact_location,
        test_size=0.3,
        max_features=50,
        random_state=42,
    )

    assert isinstance(result, TrainingResult)
    assert result.run_id
    assert result.model_uri == f"runs:/{result.run_id}/model"

    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(result.run_id)

    assert run.data.params["max_features"] == "50"
    assert run.data.params["random_state"] == "42"
    assert run.data.params["test_size"] == "0.3"
    assert run.data.params["c_regularization"] == "1.0"
    assert run.data.params["ngram_range"] == "(1, 2)"

    for key in ["accuracy", "precision", "recall", "f1"]:
        assert key in run.data.metrics
        assert 0.0 <= run.data.metrics[key] <= 1.0

    artifact_names = {a.path for a in client.list_artifacts(result.run_id)}
    assert "confusion_matrix.json" in artifact_names
    assert "confusion_matrix.png" in artifact_names
    assert "dataset.json" in artifact_names

    # MLflow 3.x stores the sklearn model as a "logged model" entity rather than
    # a plain run artifact; verify it loads back and can predict.
    mlflow.set_tracking_uri(tracking_uri)
    loaded = load_sklearn_model(result.model_uri)
    preds = loaded.predict(synthetic_df[config.TEXT_COLUMN].head(2).tolist())
    assert len(preds) == 2


def test_train_reuses_existing_experiment(
    tmp_path: Path, synthetic_df: pd.DataFrame
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    artifact_location = (tmp_path / "artifacts").as_uri()
    kwargs = {
        "tracking_uri": tracking_uri,
        "experiment_name": "reuse-exp",
        "artifact_location": artifact_location,
        "test_size": 0.3,
        "max_features": 30,
        "random_state": 42,
    }

    first = train(synthetic_df, **kwargs)
    second = train(synthetic_df, **kwargs)

    assert first.run_id != second.run_id
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("reuse-exp")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 2


def test_train_without_artifact_location(
    tmp_path: Path, synthetic_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When artifact_location is None, MLflow chooses the default location."""
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    result = train(
        synthetic_df,
        tracking_uri=tracking_uri,
        experiment_name="default-exp",
        test_size=0.3,
        max_features=30,
        random_state=42,
    )

    assert result.run_id
    assert "accuracy" in result.metrics
