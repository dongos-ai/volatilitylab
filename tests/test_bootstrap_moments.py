"""Exhaustive oracles for ratios of paired calendar sums, with and without missing dates."""

import itertools
import math
from fractions import Fraction

import pytest

from scripts import bootstrap_moments as audit


def enumerate_draws(rows, length):
    """Generate every legal start tuple and the resulting list of calendar indices."""
    n = len(rows)
    draws = []
    empty = 0
    for starts in itertools.product(range(n), repeat=math.ceil(n / length)):
        selected = [rows[(s + j) % n] for s in starts for j in range(length)][:n]
        valid = [v for v in selected if v is not None]
        if valid:
            draws.append(tuple(Fraction(sum(column), len(valid)) for column in zip(*valid, strict=True)))
        else:
            empty += 1
    means = tuple(sum(col) / len(draws) for col in zip(*draws, strict=True))
    variances = tuple(
        sum((v - means[i]) ** 2 for v in col) / len(draws) for i, col in enumerate(zip(*draws, strict=True))
    )
    return audit.Moments(len(draws) + empty, empty, means, variances)


@pytest.mark.parametrize(
    "values",
    [
        [1],
        [1, 4, 8, 16],
        [-7, 20, None, 0, 4],
        [3, None, None, None],
        [None, 3, 3, 19, None, 3, -5],
        [None, -1, None, 1, None, 2],
    ],
)
def test_matches_the_finite_law_exactly(values):
    rows = [None if x is None else (x, x + 10**25, 7, x * x) for x in values]
    for size in range(1, len(rows) + 1):
        if size == 1 and len(rows) > 5:
            continue
        obtained = audit.moments(rows, size)
        assert obtained == enumerate_draws(rows, size)
        assert obtained.variance[1] == obtained.variance[0]
        assert obtained.variance[2] == 0


def test_missing_dates_change_the_mean_even_if_no_draw_is_empty():
    rows = [(0,), (1,), (0,), None]
    got = audit.moments(rows, 2)
    assert got == audit.Moments(16, 0, (Fraction(7, 24),), (Fraction(19, 576),))
    assert got == enumerate_draws(rows, 2)


def test_full_calendar_matches_variance_of_sum_of_independent_block_totals():
    x = [2, -6, 1, 0, 8, 3, 5]
    law = audit.moments([(v,) for v in x], 3)
    n = len(x)
    expected = 0
    for length in [3, 3, 1]:
        sums = [sum((x + x)[i : i + length]) for i in range(n)]
        avg = Fraction(sum(sums), n)
        expected += sum((v - avg) ** 2 for v in sums) / n
    assert law.mean == (Fraction(sum(x), n),)
    assert law.variance == (expected / n**2,)


def test_loss_input_is_pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "EVIDENCE", tmp_path)
    (tmp_path / "daily.csv.gz").write_bytes(b"edited losses")
    with pytest.raises(ValueError, match="daily.csv.gz"):
        list(audit.results())


def test_keep_empty_count_even_below_floating_point_range():
    # All starts must hit the same missing date in order to draw zero observations.
    law = audit.moments([None] + [(1,)] * 199, 1)
    assert (law.empty, law.total) == (1, 200**200)
    assert law.mean == (1,) and law.variance == (0,)


@pytest.mark.parametrize(
    ("rows", "size"),
    [
        ([], 1),
        ([None], 1),
        ([(0,)], 0),
        ([(0,)], 2),
        ([(0,), (3, 4)], 1),
        ([(3.0,)], 1),
        ([()], 1),
        ([(1,), (0,)], True),
    ],
)
def test_invalid_input(rows, size):
    with pytest.raises(ValueError):
        audit.moments(rows, size)
