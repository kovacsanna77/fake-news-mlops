"""Preprocessing pipeline for the WELFake dataset.

Reads the raw CSV, cleans it, and writes a two-column (`text`, `label`) CSV
to the processed data path. Also runnable as a module: ``python -m fake_news.data``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pandas as pd

from fake_news import config

logger = logging.getLogger(__name__)


def _combine_title_and_text(title: object, text: object) -> str:
    """Fuse title and text into one string.

    NaN parts are dropped; when both sides are present, join as ``"{title}. {text}"``
    (no extra period if the title already ends with sentence punctuation).
    """
    title_s = title.strip() if isinstance(title, str) else ""
    text_s = text.strip() if isinstance(text, str) else ""
    if not title_s:
        return text_s
    if not text_s:
        return title_s
    sep = " " if title_s[-1] in ".!?" else ". "
    return f"{title_s}{sep}{text_s}"


def preprocess(raw_path: Path, processed_path: Path) -> pd.DataFrame:
    """Load the raw WELFake CSV, clean it, write the result, and return it."""
    logger.info("Loading raw dataset from %s", raw_path)
    df: pd.DataFrame = pd.read_csv(raw_path)
    initial = len(df)
    logger.info("Loaded %d rows", initial)

    df = df.dropna(subset=[config.LABEL_COLUMN]).copy()
    df[config.LABEL_COLUMN] = df[config.LABEL_COLUMN].astype(int)
    label_mask = df[config.LABEL_COLUMN].isin(list(config.VALID_LABELS))
    df = cast(pd.DataFrame, df.loc[label_mask]).copy()

    titles = cast(pd.Series, df[config.TITLE_COLUMN])
    texts = cast(pd.Series, df[config.TEXT_COLUMN])
    df[config.TEXT_COLUMN] = [
        _combine_title_and_text(t, x) for t, x in zip(titles, texts)
    ]

    text_series = cast(pd.Series, df[config.TEXT_COLUMN])
    df = df.loc[text_series.str.strip() != ""]
    df = df.drop_duplicates(subset=config.TEXT_COLUMN)

    result = df[[config.TEXT_COLUMN, config.LABEL_COLUMN]].reset_index(drop=True)
    assert isinstance(result, pd.DataFrame)
    logger.info("Cleaned to %d rows (removed %d)", len(result), initial - len(result))

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(processed_path, index=False)
    logger.info("Wrote cleaned dataset to %s", processed_path)
    return result


def main() -> None:
    """CLI entry point: run preprocessing with default paths from :mod:`config`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    preprocess(config.RAW_DATA_PATH, config.PROCESSED_DATA_PATH)


if __name__ == "__main__":  # pragma: no cover - module-as-script entry
    main()
