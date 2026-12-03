"""Sklearn pipeline builder and evaluation metrics for the fake-news classifier."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline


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
