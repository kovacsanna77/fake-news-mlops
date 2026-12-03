"""Sklearn pipeline builder, evaluator and MLflow-tracked training loop."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mlflow.sklearn import log_model as log_sklearn_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from fake_news import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """What :func:`train` returns so callers can wire up the registry step."""

    run_id: str
    metrics: dict[str, float]
    model_uri: str


def build_pipeline(
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    c_regularization: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Build a TF-IDF + LogisticRegression pipeline for raw-text input."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    lowercase=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_regularization,
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


# sklearn's stubs type ``zero_division`` as ``str``, but the docs allow
# ``0.0 / 1.0 / "warn" / np.nan``. Routing through an ``Any``-typed helper lets
# us pass ``0.0`` at runtime without leaking ``# type: ignore`` across callers.
def _score_with_zero_div(
    fn: Callable[..., Any], y_true: Sequence[int], y_pred: Sequence[int]
) -> float:
    return float(fn(y_true, y_pred, zero_division=0.0))


def evaluate_classification(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> dict[str, float]:
    """Return accuracy/precision/recall/F1 for binary classification.

    Zero-division cases (e.g. no predicted positives) yield 0.0 instead of raising.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": _score_with_zero_div(precision_score, y_true, y_pred),
        "recall": _score_with_zero_div(recall_score, y_true, y_pred),
        "f1": _score_with_zero_div(f1_score, y_true, y_pred),
    }


def _log_confusion_matrix_artifacts(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> None:
    """Log the confusion matrix as both JSON and a PNG figure."""
    cm = confusion_matrix(y_true, y_pred, labels=[config.REAL_LABEL, config.FAKE_LABEL])
    assert isinstance(cm, np.ndarray)

    mlflow.log_dict(
        {
            "matrix": cm.tolist(),
            "labels": [config.REAL_LABEL, config.FAKE_LABEL],
            "legend": {
                str(config.REAL_LABEL): "real",
                str(config.FAKE_LABEL): "fake",
            },
        },
        "confusion_matrix.json",
    )

    # Use Figure() directly (not pyplot) so this is thread-safe for the FastAPI
    # worker thread and headless in Docker / CI.
    fig = Figure(figsize=(4, 4))
    ax = fig.subplots()
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["real", "fake"])
    ax.set_yticklabels(["real", "fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center")
    fig.tight_layout()
    mlflow.log_figure(fig, "confusion_matrix.png")


def _log_dataset_description(
    df: pd.DataFrame,
    n_train: int,
    n_test: int,
    test_size: float,
    random_state: int,
) -> None:
    """Log a short JSON summary of the training data for later provenance."""
    label_counts = df[config.LABEL_COLUMN].value_counts().to_dict()
    mlflow.log_dict(
        {
            "n_total": int(len(df)),
            "n_train": n_train,
            "n_test": n_test,
            "test_size": test_size,
            "random_state": random_state,
            "label_distribution": {str(k): int(v) for k, v in label_counts.items()},
            "text_column": config.TEXT_COLUMN,
            "label_column": config.LABEL_COLUMN,
        },
        "dataset.json",
    )


def train(
    df: pd.DataFrame,
    tracking_uri: str,
    experiment_name: str = config.MLFLOW_EXPERIMENT_NAME,
    artifact_location: str | None = None,
    test_size: float = 0.2,
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    c_regularization: float = 1.0,
    random_state: int = 42,
) -> TrainingResult:
    """Fit the pipeline and log parameters, metrics and artifacts to MLflow."""
    logger.info("Using MLflow tracking URI: %s", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    if (
        artifact_location is not None
        and mlflow.get_experiment_by_name(experiment_name) is None
    ):
        mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)

    texts: list[str] = df[config.TEXT_COLUMN].astype(str).tolist()
    labels: list[int] = df[config.LABEL_COLUMN].astype(int).tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    pipe = build_pipeline(
        max_features=max_features,
        ngram_range=ngram_range,
        c_regularization=c_regularization,
        random_state=random_state,
    )

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "test_size": test_size,
                "max_features": max_features,
                "ngram_range": str(ngram_range),
                "c_regularization": c_regularization,
                "random_state": random_state,
            }
        )

        pipe.fit(x_train, y_train)
        y_pred = pipe.predict(x_test)
        y_test_list: list[int] = [int(v) for v in np.asarray(y_test).tolist()]
        y_pred_list: list[int] = [int(v) for v in np.asarray(y_pred).tolist()]

        metrics = evaluate_classification(y_test_list, y_pred_list)
        mlflow.log_metrics(metrics)

        _log_confusion_matrix_artifacts(y_test_list, y_pred_list)
        _log_dataset_description(
            df, len(x_train), len(x_test), test_size, random_state
        )

        log_sklearn_model(sk_model=pipe, name="model")

        run_id = str(run.info.run_id)
        logger.info("Logged run %s (F1=%.4f)", run_id, metrics["f1"])
        return TrainingResult(
            run_id=run_id,
            metrics=metrics,
            model_uri=f"runs:/{run_id}/model",
        )
