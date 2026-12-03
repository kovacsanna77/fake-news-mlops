"""Tests for the model pipeline and evaluation helpers."""

from fake_news.model import build_pipeline, evaluate_classification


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
    # On a tiny linearly-separable toy set, the pipeline should fit perfectly.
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
    # No predicted positives at all -> precision/recall/f1 for class 1 would be 0/0.
    metrics = evaluate_classification([1, 1, 0, 0], [0, 0, 0, 0])
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
