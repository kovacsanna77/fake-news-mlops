"""Tests for the inference request logger."""

import json
from datetime import datetime
from pathlib import Path

from fake_news.monitoring import append_log_entry, build_log_entry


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
