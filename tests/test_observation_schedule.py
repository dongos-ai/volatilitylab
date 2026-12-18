"""Exhaustive checks of the calendar sampling calculation, with no forecast model involved."""

import itertools
import math

import numpy as np
import pytest

from scripts import audit_schedule as second
from scripts import check_pilot
from scripts import observation_schedule as schedule


def test_hours_wrap_inside_date_and_each_parity_balances():
    design = schedule.rotations()
    assert schedule.HOURS == [int(t[11:13]) for t in check_pilot.STARTS]
    np.testing.assert_array_equal(design[0], [6, 7, 12, 13, 18, 19])
    np.testing.assert_array_equal(design[6], [12, 13, 18, 19, 0, 1])
    for parity in (0, 1):
        np.testing.assert_array_equal(np.bincount(design[parity::2].ravel()), np.full(24, 3))


def test_a_time_invariant_profile_is_balanced_exactly_across_a_complete_cycle():
    hourly = np.zeros((12, 24))
    hourly[:, 6] = 24
    row = schedule.summarise(hourly, np.ones(12, bool))
    result = schedule.results(row)
    assert row["mean"] == 1
    assert result["means"][0] == pytest.approx(4)
    assert result["fixed"] == pytest.approx(math.sqrt(3))
    assert result["independent"] == pytest.approx(0.5)
    assert result["balanced"] == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("ends", [(0, 11), (10, 12), (13, 15)])
def test_enumerate_every_pair_of_shifts_for_sparse_dates(ends):
    data = np.random.default_rng(4).normal(size=(2, 24))
    used = np.zeros(ends[-1] + 1, bool)
    used[list(ends)] = True
    row = schedule.summarise(data, used)
    result = schedule.results(row)
    whole = np.full((len(used), 24), np.nan)
    whole[used] = data
    check = second.direct(whole)

    # Enumerate the two usable slots directly, independently of the moment calculation.
    def gap(pair):
        return np.mean(
            [data[d, (h + shift) % 24] for d, shift in enumerate(pair) for h in (6, 7, 12, 13, 18, 19)]
        )

    choices = range(24)
    iid = list(itertools.product(choices, repeat=2))
    distinct = [(a, b) for a, b in iid if a != b and a % 2 == b % 2]
    balanced = distinct if ends[0] // 12 == ends[1] // 12 else iid
    for method, pairs in (("fixed", [(i, i) for i in choices]), ("independent", iid), ("balanced", balanced)):
        draws = np.array([gap(pair) for pair in pairs])
        assert draws.mean() == pytest.approx(data.mean())
        assert result[method] == pytest.approx(np.sqrt(np.mean((draws - data.mean()) ** 2)))
        assert check[method] == pytest.approx(result[method])
        if method == "fixed":
            np.testing.assert_allclose(check["means"], draws)
            np.testing.assert_allclose(result["means"], draws)


def test_randomising_without_replacement_can_increase_error():
    first = np.arange(24, dtype=float)
    row = schedule.summarise(np.stack([first, -first]), np.ones(2, bool))
    r = schedule.results(row)
    assert r["fixed"] == pytest.approx(0)
    assert r["balanced"] > r["independent"]


@pytest.mark.parametrize("shape", [(2, 23), (1, 24), (0, 24)])
def test_cannot_silently_drop_cases(shape):
    with pytest.raises(ValueError):
        schedule.summarise(np.zeros(shape), np.ones(2, bool))


def test_bad_input_stops_instead_of_neutralising_the_day():
    with pytest.raises(ValueError):
        schedule.summarise(np.full((2, 24), np.nan), np.ones(2, bool))


def test_qlike_difference():
    y, c, r = np.array([4.0, 1.0]), np.array([1.0, 2.0]), np.array([3.0, 1.0])
    expected = (y / c - 1 - np.log(y / c)) - (y / r - 1 - np.log(y / r))
    np.testing.assert_allclose(schedule.difference(y, c, r), expected)
    with pytest.raises(ValueError):
        schedule.difference(y, c, np.zeros_like(r))


@pytest.mark.parametrize("field", ["sum", "squares", "block_squares"])
def test_inconsistent_moments_are_rejected(field):
    row = schedule.summarise(np.ones((12, 24)), np.ones(12, bool))
    row[field][3] = 1 if field != "squares" else -1
    with pytest.raises(ValueError):
        schedule.results(row)


def test_reject_a_modified_evidence_file(tmp_path, monkeypatch):
    path = tmp_path / "altered.json"
    path.write_bytes(schedule.FILE.read_bytes() + b" ")
    monkeypatch.setattr(schedule, "FILE", path)
    with pytest.raises(ValueError, match="moment digest"):
        schedule.read()


def test_same_day_selection_does_not_treat_a_missing_hour_as_a_zero():
    raw = np.zeros((2, 24))
    raw[1, 19] = np.nan
    with pytest.raises(ValueError):
        second.direct(raw)
