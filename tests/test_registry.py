"""Tests for the model registry champion/challenger logic."""

from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient
from mlflow.sklearn import log_model as log_sklearn_model

from fake_news.model import TrainingResult, build_pipeline
from fake_news.registry import (
    CHAMPION_ALIAS,
    RegistryDecision,
    register_and_maybe_promote,
    should_promote,
)


def test_champion_alias_constant() -> None:
    assert CHAMPION_ALIAS == "champion"


@pytest.mark.parametrize(
    ("previous", "new", "expected"),
    [
        (None, 0.5, True),
        (0.5, 0.7, True),
        (0.7, 0.5, False),
        (0.5, 0.5, False),
        (0.0, 0.0, False),
        (None, 0.0, True),
    ],
)
def test_should_promote(previous: float | None, new: float, expected: bool) -> None:
    assert should_promote(previous, new) is expected


def _log_trivial_model(
    tracking_uri: str, experiment_name: str, f1: float
) -> TrainingResult:
    """Log a tiny MLflow run with a chosen f1 metric and a minimal sklearn model."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.log_metric("f1", f1)
        pipe = build_pipeline(max_features=10)
        pipe.fit(["fake lies hoax", "real truth report"], [1, 0])
        log_sklearn_model(sk_model=pipe, name="model")
        run_id = str(run.info.run_id)
    return TrainingResult(
        run_id=run_id,
        metrics={"f1": f1},
        model_uri=f"runs:/{run_id}/model",
    )


def test_first_registration_becomes_champion(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    result = _log_trivial_model(tracking_uri, "reg-exp", f1=0.8)

    decision = register_and_maybe_promote(
        result, tracking_uri=tracking_uri, model_name="test-model"
    )

    assert isinstance(decision, RegistryDecision)
    assert decision.promoted is True
    assert decision.previous_champion_version is None
    assert decision.previous_champion_metric is None
    assert decision.new_metric == 0.8
    assert decision.new_version == "1"

    client = MlflowClient(tracking_uri=tracking_uri)
    champion = client.get_model_version_by_alias(name="test-model", alias=CHAMPION_ALIAS)
    assert str(champion.version) == "1"


def test_better_candidate_overtakes_champion(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model_name = "test-model"

    first = _log_trivial_model(tracking_uri, "reg-exp", f1=0.5)
    d1 = register_and_maybe_promote(
        first, tracking_uri=tracking_uri, model_name=model_name
    )

    second = _log_trivial_model(tracking_uri, "reg-exp", f1=0.9)
    d2 = register_and_maybe_promote(
        second, tracking_uri=tracking_uri, model_name=model_name
    )

    assert d2.promoted is True
    assert d2.previous_champion_metric == 0.5
    assert d2.previous_champion_version == d1.new_version
    assert d2.new_metric == 0.9

    client = MlflowClient(tracking_uri=tracking_uri)
    champion = client.get_model_version_by_alias(name=model_name, alias=CHAMPION_ALIAS)
    assert str(champion.version) == d2.new_version


def test_worse_candidate_keeps_champion(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model_name = "test-model"

    first = _log_trivial_model(tracking_uri, "reg-exp", f1=0.9)
    d1 = register_and_maybe_promote(
        first, tracking_uri=tracking_uri, model_name=model_name
    )

    second = _log_trivial_model(tracking_uri, "reg-exp", f1=0.5)
    d2 = register_and_maybe_promote(
        second, tracking_uri=tracking_uri, model_name=model_name
    )

    assert d2.promoted is False
    assert d2.previous_champion_metric == 0.9
    assert d2.previous_champion_version == d1.new_version
    assert d2.new_metric == 0.5

    client = MlflowClient(tracking_uri=tracking_uri)
    champion = client.get_model_version_by_alias(name=model_name, alias=CHAMPION_ALIAS)
    assert str(champion.version) == d1.new_version


def test_equal_candidate_keeps_champion(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model_name = "test-model"

    first = _log_trivial_model(tracking_uri, "reg-exp", f1=0.7)
    d1 = register_and_maybe_promote(
        first, tracking_uri=tracking_uri, model_name=model_name
    )

    second = _log_trivial_model(tracking_uri, "reg-exp", f1=0.7)
    d2 = register_and_maybe_promote(
        second, tracking_uri=tracking_uri, model_name=model_name
    )

    assert d2.promoted is False
    assert d2.previous_champion_version == d1.new_version

    client = MlflowClient(tracking_uri=tracking_uri)
    champion = client.get_model_version_by_alias(name=model_name, alias=CHAMPION_ALIAS)
    assert str(champion.version) == d1.new_version
