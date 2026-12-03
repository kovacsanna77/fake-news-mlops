"""Tests for the preprocessing module."""

import math
from pathlib import Path

import pandas as pd
import pytest

from fake_news import config, data


def test_combine_both_present_adds_period() -> None:
    assert data._combine_title_and_text("Hello", "World") == "Hello. World"


def test_combine_title_already_punctuated_adds_space_only() -> None:
    assert data._combine_title_and_text("Hello!", "World") == "Hello! World"
    assert data._combine_title_and_text("Hello?", "World") == "Hello? World"
    assert data._combine_title_and_text("Hello.", "World") == "Hello. World"


def test_combine_nan_title_keeps_text() -> None:
    assert data._combine_title_and_text(math.nan, "World") == "World"


def test_combine_nan_text_keeps_title() -> None:
    assert data._combine_title_and_text("Hello", math.nan) == "Hello"


def test_combine_both_nan_returns_empty() -> None:
    assert data._combine_title_and_text(math.nan, math.nan) == ""


def test_combine_strips_whitespace() -> None:
    assert data._combine_title_and_text("  Hello  ", "  World  ") == "Hello. World"


def test_combine_whitespace_only_title_keeps_text() -> None:
    assert data._combine_title_and_text("   ", "World") == "World"


def _write_raw(tmp_path: Path) -> Path:
    """Write a tiny WELFake-shaped CSV covering all preprocessing branches."""
    raw = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3, 4, 5, 6, 7],
            "title": ["T1", "T1", "", "T4", None, "T6", "T7", "T8"],
            "text": ["X1", "X1", "", None, "X5", "X6", "X7", "X8"],
            # last row has a NaN label and must be dropped.
            "label": [1, 1, 0, 0, 1, 2, 0, None],
        }
    ).to_csv(raw, index=False)
    return raw


def test_preprocess_cleans_and_writes(tmp_path: Path) -> None:
    raw = _write_raw(tmp_path)
    out = tmp_path / "sub" / "clean.csv"

    result = data.preprocess(raw, out)

    assert out.exists()
    assert list(result.columns) == [config.TEXT_COLUMN, config.LABEL_COLUMN]
    # Kept: row 0 "T1. X1" / row 3 "T4" / row 4 "X5" / row 6 "T7. X7"
    # Dropped: duplicate (1), empty (2), invalid label 2 (5), NaN label (7)
    assert set(result[config.TEXT_COLUMN]) == {"T1. X1", "T4", "X5", "T7. X7"}
    assert set(result[config.LABEL_COLUMN]) == {0, 1}
    # Written CSV matches returned DataFrame.
    on_disk = pd.read_csv(out)
    assert set(on_disk[config.TEXT_COLUMN]) == set(result[config.TEXT_COLUMN])


def test_main_uses_config_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = _write_raw(tmp_path)
    out = tmp_path / "clean.csv"
    monkeypatch.setattr(config, "RAW_DATA_PATH", raw)
    monkeypatch.setattr(config, "PROCESSED_DATA_PATH", out)

    data.main()

    assert out.exists()
