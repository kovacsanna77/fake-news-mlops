"""Tests for the config module."""

from fake_news import config


def test_project_root_is_absolute_and_contains_data_dir() -> None:
    assert config.PROJECT_ROOT.is_absolute()
    assert config.DATA_DIR == config.PROJECT_ROOT / "data"


def test_data_paths_point_under_data_dir() -> None:
    assert config.RAW_DATA_PATH == config.DATA_DIR / "raw" / "WELFake_Dataset.csv"
    assert config.PROCESSED_DATA_PATH == config.DATA_DIR / "processed" / "welfake_clean.csv"


def test_column_names() -> None:
    assert config.TITLE_COLUMN == "title"
    assert config.TEXT_COLUMN == "text"
    assert config.LABEL_COLUMN == "label"


def test_labels_are_distinct_and_in_valid_set() -> None:
    assert config.FAKE_LABEL == 1
    assert config.REAL_LABEL == 0
    assert config.FAKE_LABEL != config.REAL_LABEL
    assert config.VALID_LABELS == frozenset({0, 1})


def test_mlflow_defaults_are_strings() -> None:
    assert isinstance(config.MLFLOW_TRACKING_URI, str)
    assert config.MLFLOW_EXPERIMENT_NAME == "fake-news"
    assert config.MLFLOW_MODEL_NAME == "fake-news-classifier"
    assert config.MLFLOW_INFERENCE_EXPERIMENT_NAME == "fake-news-inference"


def test_request_log_path_under_data_logs() -> None:
    assert config.REQUEST_LOG_PATH == config.DATA_DIR / "logs" / "requests.jsonl"
