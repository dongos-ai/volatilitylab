"""Exact attribution identities on synthetic venue losses."""

from itertools import product
from sys import float_info

import pytest

from src.intraday.venue_attribution import decompose

CORNERS = ["".join(k) for k in product("BY", repeat=3)]


def test_additive_switches_have_no_order_dependence():
    losses = {
        k: 10 - 5 * (k[0] == "Y") + 2 * (k[1] == "Y") - (k[2] == "Y") for k in CORNERS
    }
    assert decompose(losses) == {
        "fit": {"mean": -5, "min": -5, "max": -5},
        "features": {"mean": 2, "min": 2, "max": 2},
        "target": {"mean": -1, "min": -1, "max": -1},
    }


def test_pair_and_triple_interactions_split_equally_among_participants():
    # L = 20 - 6f + 2x - 4y + 6fx - 2fy + 4xy + 12fxy, with Y encoded as one.
    losses = dict(zip(CORNERS, (20, 16, 22, 22, 14, 8, 22, 32), strict=True))
    result = decompose(losses)
    assert result == {
        "fit": {"mean": 0, "min": -8, "max": 10},
        "features": {"mean": 11, "min": 2, "max": 24},
        "target": {"mean": 1, "min": -6, "max": 10},
    }
    assert sum(v["mean"] for v in result.values()) == losses["YYY"] - losses["BBB"]


@pytest.mark.parametrize("corner", CORNERS)
def test_each_unit_corner_has_correct_sign_weight_and_range(corner):
    result = decompose(dict.fromkeys(CORNERS, 0.0) | {corner: 1.0})
    for i, channel in enumerate(("fit", "features", "target")):
        sign = 1 if corner[i] == "Y" else -1
        predecessors = corner.count("Y") - int(sign > 0)
        assert result[channel] == {
            "mean": sign / (6 if predecessors == 1 else 3),
            "min": min(0, sign),
            "max": max(0, sign),
        }


def test_finite_increments_need_not_have_a_representable_float_sum():
    result = decompose(dict.fromkeys(CORNERS, 0.0) | {"YYY": float_info.max})
    assert all(v["mean"] == float_info.max / 3 for v in result.values())


@pytest.mark.parametrize(
    "bad", [-1, float("nan"), float("inf"), -float("inf"), True, "1", None]
)
def test_invalid_loss(bad):
    with pytest.raises(ValueError, match="finite nonnegative"):
        decompose(dict.fromkeys(CORNERS, 0.0) | {"YBY": bad})


@pytest.mark.parametrize(
    "keys", [CORNERS[:-1], CORNERS + ["XXX"], CORNERS[1:] + ["bbb"]]
)
def test_invalid_corner_set(keys):
    with pytest.raises(ValueError, match="eight"):
        decompose(dict.fromkeys(keys, 1.0))


def test_corner_identity_detects_biased_orders_even_if_the_total_matches(monkeypatch):
    # A single repeated order still telescopes, but assigns the whole gain to target.
    monkeypatch.setattr(
        "src.intraday.venue_attribution.permutations", lambda _: [(0, 1, 2)] * 6
    )
    with pytest.raises(ArithmeticError, match="corner identity"):
        decompose(dict.fromkeys(CORNERS, 1.0) | {"YYY": 0.0})
