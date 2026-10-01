"""p-values near the 0.05 verdict threshold must show which side of the threshold they are on."""

from __future__ import annotations

import pytest

from src.reporting.markdown import fmt_p


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.0497, "0.0497"),  # below the threshold: "0.050" would wrongly read as not significant
        (0.0503, "0.0503"),
        (0.04996, "0.04996"),
        (0.05, "0.050"),
        (0.012, "0.012"),
        (0.3041, "0.304"),
        (0.0004, "<0.001"),
        (None, "n/a"),
    ],
)
def test_fmt_p_reveals_side_of_threshold(value, text) -> None:
    assert fmt_p(value) == text
