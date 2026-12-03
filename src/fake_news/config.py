"""Configuration constants and environment variables for the project."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "WELFake_Dataset.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "processed" / "welfake_clean.csv"

TITLE_COLUMN: str = "title"
TEXT_COLUMN: str = "text"
LABEL_COLUMN: str = "label"

# Label values are verified against the dataset; the WELFake paper's description
# is reversed relative to the published CSV.
FAKE_LABEL: int = 1
REAL_LABEL: int = 0
VALID_LABELS: frozenset[int] = frozenset({FAKE_LABEL, REAL_LABEL})

# MLflow configuration (overridable via environment variables).
MLFLOW_TRACKING_URI: str = os.environ.get("MLFLOW_TRACKING_URI", "")
MLFLOW_EXPERIMENT_NAME: str = os.environ.get("MLFLOW_EXPERIMENT_NAME", "fake-news")
MLFLOW_MODEL_NAME: str = os.environ.get("MLFLOW_MODEL_NAME", "fake-news-classifier")
MLFLOW_INFERENCE_EXPERIMENT_NAME: str = os.environ.get(
    "MLFLOW_INFERENCE_EXPERIMENT_NAME", "fake-news-inference"
)

# Per-request inference log written by the API (JSONL, one entry per line).
REQUEST_LOG_PATH: Path = Path(
    os.environ.get("REQUEST_LOG_PATH", str(DATA_DIR / "logs" / "requests.jsonl"))
)
