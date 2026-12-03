"""Per-request inference logging (feeds the Evidently drift report later)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

logger = logging.getLogger(__name__)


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
