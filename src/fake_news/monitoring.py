"""Per-request inference logging + Evidently drift reporting."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict, cast

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from fake_news import config

logger = logging.getLogger(__name__)

# Numeric columns from the inference request log that Evidently compares
# against the same-named summaries derived from the training dataset.
DRIFT_COLUMNS: tuple[str, ...] = ("text_length", "word_count", "prob_fake")


class RequestLogEntry(TypedDict):
    """One line of ``requests.jsonl``; the columns Evidently will consume."""

    timestamp: str
    text_length: int
    word_count: int
    prob_fake: float
    predicted_label: int


def build_log_entry(
    text: str, prob_fake: float, predicted_label: int
) -> RequestLogEntry:
    """Compute the fields we persist for every /predict call."""
    return {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "text_length": len(text),
        "word_count": len(text.split()),
        "prob_fake": float(prob_fake),
        "predicted_label": int(predicted_label),
    }


def append_log_entry(log_path: Path, entry: RequestLogEntry) -> None:
    """Append one JSON line to ``log_path``, creating parent directories if needed."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def load_request_log(log_path: Path) -> pd.DataFrame:
    """Load the JSONL request log into a DataFrame; empty frame if missing."""
    if not log_path.exists():
        return pd.DataFrame(columns=pd.Index(list(DRIFT_COLUMNS)))
    rows: list[dict[str, object]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def training_drift_frame(training_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the same numeric columns on the training data that /predict logs.

    ``prob_fake`` is left as the label value (0/1) — the training data has no
    model probabilities, so we use the ground-truth label as the reference
    distribution for the production predictions.
    """
    texts = cast(pd.Series, training_df[config.TEXT_COLUMN]).astype(str)
    labels = cast(pd.Series, training_df[config.LABEL_COLUMN]).astype(float)
    text_lengths: pd.Series = texts.str.len()
    word_counts: pd.Series = texts.str.split().apply(len)
    return pd.DataFrame(
        {
            "text_length": text_lengths,
            "word_count": word_counts,
            "prob_fake": labels,
        }
    )


def build_drift_report_html(
    reference_df: pd.DataFrame, current_df: pd.DataFrame
) -> str:
    """Return an Evidently data-drift report as a standalone HTML string."""
    columns = list(DRIFT_COLUMNS)
    definition = DataDefinition(numerical_columns=columns)
    reference_ds = Dataset.from_pandas(
        cast(pd.DataFrame, reference_df[columns]), data_definition=definition
    )
    current_ds = Dataset.from_pandas(
        cast(pd.DataFrame, current_df[columns]), data_definition=definition
    )
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference_ds, current_data=current_ds)
    return snapshot.get_html_str(as_iframe=False)
