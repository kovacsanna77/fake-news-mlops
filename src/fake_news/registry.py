"""Model Registry champion/challenger logic.

A newly trained model is registered under the project's MLflow Model Registry
name and promoted to the ``champion`` alias only when it strictly beats the
current champion on the chosen metric (default: F1). Equal scores keep the
existing champion so that the live model only changes on real improvements.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from fake_news import config
from fake_news.model import TrainingResult

logger = logging.getLogger(__name__)

CHAMPION_ALIAS = "champion"


@dataclass(frozen=True)
class RegistryDecision:
    """Outcome of a registration + promotion attempt."""

    model_name: str
    new_version: str
    promoted: bool
    previous_champion_version: str | None
    previous_champion_metric: float | None
    new_metric: float


def should_promote(previous_metric: float | None, new_metric: float) -> bool:
    """Decide whether a candidate should overtake the current champion.

    Promote iff there is no champion yet, or the new metric is strictly greater
    than the current champion's metric. Ties keep the existing champion.
    """
    return previous_metric is None or new_metric > previous_metric


def _get_champion(
    client: MlflowClient, model_name: str, metric_name: str
) -> tuple[str | None, float | None]:
    """Return ``(version, metric)`` for the current champion, or ``(None, None)``.

    Returns ``(None, None)`` when the registered model does not exist or when
    the ``champion`` alias has not been set yet.
    """
    try:
        version = client.get_model_version_by_alias(
            name=model_name, alias=CHAMPION_ALIAS
        )
    except MlflowException:
        return None, None

    # A registered model version is always backed by a run; the stubs type
    # run_id as optional, so narrow with assert to keep pyright strict happy.
    assert version.run_id is not None
    run = client.get_run(version.run_id)
    metric_value = run.data.metrics.get(metric_name)
    return str(version.version), metric_value


def register_and_maybe_promote(
    training_result: TrainingResult,
    tracking_uri: str,
    model_name: str = config.MLFLOW_MODEL_NAME,
    metric_name: str = "f1",
) -> RegistryDecision:
    """Register the training result's model and promote it if it beats the champion.

    The new candidate's metric comes from ``training_result.metrics[metric_name]``;
    the current champion's metric is read from its run in MLflow.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    logger.info("Registering %s from %s", model_name, training_result.model_uri)
    new_version = mlflow.register_model(
        model_uri=training_result.model_uri,
        name=model_name,
    )

    new_metric = float(training_result.metrics.get(metric_name, 0.0))
    previous_version, previous_metric = _get_champion(client, model_name, metric_name)

    promoted = should_promote(previous_metric, new_metric)
    if promoted:
        logger.info(
            "Promoting v%s to %s (new=%.4f, prev=%s)",
            new_version.version,
            CHAMPION_ALIAS,
            new_metric,
            f"{previous_metric:.4f}" if previous_metric is not None else "None",
        )
        client.set_registered_model_alias(
            name=model_name,
            alias=CHAMPION_ALIAS,
            version=str(new_version.version),
        )
    else:
        logger.info(
            "Keeping champion v%s (prev=%.4f, candidate=%.4f)",
            previous_version,
            previous_metric or 0.0,
            new_metric,
        )

    return RegistryDecision(
        model_name=model_name,
        new_version=str(new_version.version),
        promoted=promoted,
        previous_champion_version=previous_version,
        previous_champion_metric=previous_metric,
        new_metric=new_metric,
    )
