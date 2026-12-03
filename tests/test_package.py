"""Smoke test: the package is importable and versioned."""

import fake_news


def test_version_is_set() -> None:
    assert fake_news.__version__ == "0.1.0"
