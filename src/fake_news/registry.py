"""Model Registry champion/challenger logic.

A newly trained model is promoted to the ``champion`` alias only when it
strictly beats the current champion on the chosen metric (default: F1).
Equal scores keep the existing champion so that the live model only changes
when there is a real improvement.
"""

from __future__ import annotations

CHAMPION_ALIAS = "champion"


def should_promote(previous_metric: float | None, new_metric: float) -> bool:
    """Decide whether a candidate should overtake the current champion.

    Promote iff there is no champion yet, or the new metric is strictly greater
    than the current champion's metric. Ties keep the existing champion.
    """
    return previous_metric is None or new_metric > previous_metric
