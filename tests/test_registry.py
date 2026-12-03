"""Tests for the model registry champion/challenger logic."""

import pytest

from fake_news.registry import CHAMPION_ALIAS, should_promote


def test_champion_alias_constant() -> None:
    assert CHAMPION_ALIAS == "champion"


@pytest.mark.parametrize(
    ("previous", "new", "expected"),
    [
        (None, 0.5, True),   # no champion yet -> promote
        (0.5, 0.7, True),    # strictly better -> promote
        (0.7, 0.5, False),   # worse -> keep champion
        (0.5, 0.5, False),   # equal -> keep champion (strict gt)
        (0.0, 0.0, False),   # both zero -> keep champion
        (None, 0.0, True),   # first run even with zero metric -> promote
    ],
)
def test_should_promote(previous: float | None, new: float, expected: bool) -> None:
    assert should_promote(previous, new) is expected
