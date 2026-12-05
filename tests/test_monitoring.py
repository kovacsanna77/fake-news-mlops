"""Tests for the inference request logger and the drift report."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fake_news import config
from fake_news.monitoring import (
    DRIFT_COLUMNS,
    append_log_entry,
    build_drift_report_html,
    build_log_entry,
    load_request_log,
    training_drift_frame,
)


def test_build_log_entry_fields() -> None:
    entry = build_log_entry("hello world fake news", prob_fake=0.73, predicted_label=1)
    assert entry["text_length"] == len("hello world fake news")
    assert entry["word_count"] == 4
    assert entry["prob_fake"] == 0.73
    assert entry["predicted_label"] == 1
    # Timestamp is an ISO-8601 string we can round-trip through datetime.
    parsed = datetime.fromisoformat(entry["timestamp"])
    assert parsed.tzinfo is not None


def test_build_log_entry_coerces_types() -> None:
    entry = build_log_entry("x y", prob_fake=0, predicted_label=True)
    assert isinstance(entry["prob_fake"], float)
    assert isinstance(entry["predicted_label"], int)
    assert entry["predicted_label"] == 1
    assert entry["word_count"] == 2


def test_build_log_entry_empty_text() -> None:
    entry = build_log_entry("", prob_fake=0.1, predicted_label=0)
    assert entry["text_length"] == 0
    assert entry["word_count"] == 0


def test_append_log_entry_creates_parents_and_writes_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "dir" / "requests.jsonl"
    entry = build_log_entry("hello", prob_fake=0.5, predicted_label=1)

    append_log_entry(log_path, entry)

    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == entry


def test_append_log_entry_appends_multiple_lines(tmp_path: Path) -> None:
    log_path = tmp_path / "requests.jsonl"
    entries = [
        build_log_entry("one", prob_fake=0.1, predicted_label=0),
        build_log_entry("two words", prob_fake=0.9, predicted_label=1),
    ]
    for entry in entries:
        append_log_entry(log_path, entry)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line) for line in lines] == entries


def test_drift_columns_constant() -> None:
    assert DRIFT_COLUMNS == ("text_length", "word_count", "prob_fake")


def test_load_request_log_missing_returns_empty_frame(tmp_path: Path) -> None:
    df = load_request_log(tmp_path / "missing.jsonl")
    assert df.empty
    for col in DRIFT_COLUMNS:
        assert col in df.columns


def test_load_request_log_parses_existing_lines(tmp_path: Path) -> None:
    log_path = tmp_path / "requests.jsonl"
    entries = [
        build_log_entry("alpha", prob_fake=0.2, predicted_label=0),
        build_log_entry("beta gamma", prob_fake=0.8, predicted_label=1),
    ]
    for entry in entries:
        append_log_entry(log_path, entry)
    # Blank lines in the file must not crash the loader.
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n")

    df = load_request_log(log_path)

    assert len(df) == 2
    assert df.loc[0, "word_count"] == 1
    assert df.loc[1, "word_count"] == 2
    assert df.loc[1, "prob_fake"] == 0.8


def test_training_drift_frame_columns_and_values() -> None:
    training = pd.DataFrame(
        {
            config.TEXT_COLUMN: ["hello world", "one two three four"],
            config.LABEL_COLUMN: [config.FAKE_LABEL, config.REAL_LABEL],
        }
    )

    df = training_drift_frame(training)

    assert list(df.columns) == list(DRIFT_COLUMNS)
    assert df.loc[0, "text_length"] == len("hello world")
    assert df.loc[0, "word_count"] == 2
    assert df.loc[1, "word_count"] == 4
    assert df.loc[0, "prob_fake"] == float(config.FAKE_LABEL)
    assert df.loc[1, "prob_fake"] == float(config.REAL_LABEL)


def test_build_drift_report_html_returns_standalone_html() -> None:
    rng = np.random.default_rng(42)
    reference = pd.DataFrame(
        {
            "text_length": rng.normal(100, 20, 60),
            "word_count": rng.normal(15, 3, 60),
            "prob_fake": rng.uniform(0, 1, 60),
        }
    )
    current = pd.DataFrame(
        {
            "text_length": rng.normal(140, 20, 40),
            "word_count": rng.normal(20, 3, 40),
            "prob_fake": rng.uniform(0, 1, 40),
        }
    )

    html = build_drift_report_html(reference, current)

    assert isinstance(html, str)
    assert len(html) > 1000
    assert "<html" in html.lower() or "<div" in html.lower()
    assert "drift" in html.lower()
