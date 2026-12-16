"""Locked dates, matched losses, threshold tests and independent calendar bootstrap."""

import numpy as np
import pandas as pd
import pytest

from src.intraday import MODELS
from src.intraday import replication as rep
from src.intraday.evaluate import REQUIRED
from src.intraday.features import HOUR
from src.intraday.walk import last_refit


def test_no_calendar_reanchoring_or_partial_days_in_earlier_period():
    hours = pd.date_range("2020-01-01", periods=24 * 5, freq="h", tz="UTC")
    origins = hours - HOUR
    frame = pd.DataFrame(1.0, index=origins, columns=REQUIRED)
    frame["fit"] = last_refit(origins)
    frame["state"] = "ordinary"
    assert frame.fit.iloc[0] == pd.Timestamp("2019-12-29", tz="UTC")
    frame.loc[origins[0], "y"] = 2.0
    frame.loc[origins[24], "y5"] = np.nan
    frame.loc[origins[50], [c for c in REQUIRED if c.startswith("jump_q")]] = np.nan
    day = rep._score(frame, hours, 6)
    np.testing.assert_allclose(day[0], (1 - np.log(2)) / 24)
    assert np.isnan(day[[1, 2, 4]]).all()
    np.testing.assert_array_equal(day[3], 0)
    assert not np.isnan(rep._score(frame, hours, 1)[-1]).any()
    frame.loc[origins[0], "fit"] = origins[0]
    with pytest.raises(ValueError, match="unanchored"):
        rep._score(frame, hours, 1)


@pytest.mark.parametrize("published", [False, True])
def test_threshold_contrasts_match_direct_sampled_date_indices(monkeypatch, published):
    """Sample actual dates in small batches, independently of the prefix-sum implementation."""
    if published:
        draws = 99_999
        d = rep.read_day(rep.PUBLIC)
        scored = d.loc[d.cohort == "assets"].groupby(["date", "horizon"])[["controls", "reversal"]].mean()
        daily = scored.to_numpy().reshape(-1, 2, 2)
        panels = rep.read_json(rep.PUBLIC / "summary.json")["cohorts"]["assets"]["panels"]
        tests = {h: row["tests"] for h, row in panels.items()}
    else:
        draws = 521
        monkeypatch.setattr(rep, "DRAWS", draws)
        x = np.exp(np.random.default_rng(4242).normal(size=(61, 2, len(MODELS))))
        x[[0, 1, 17, 38, 39, 40]] = np.nan
        tests = rep.intervals(x)
        daily = x[:, :, [MODELS.index("controls"), MODELS.index("reversal")]]
    count = len(daily)
    rng = np.random.default_rng(197407)
    sampled = np.empty((draws, 2, 2))
    active = np.isfinite(daily[:, 0, 0])
    for start in range(0, draws, 256):
        batch = sampled[start : start + 256]
        starts = rng.integers(count, size=(len(batch), -(-count // 14)))
        idx = ((starts[:, :, None] + np.arange(14)) % count).reshape(len(batch), -1)[:, :count]
        size = active[idx].sum(axis=1)
        for j, k in np.ndindex(2, 2):
            values = np.nan_to_num(daily[:, j, k])
            batch[:, j, k] = values[idx].sum(axis=1) / size
    observed = np.nanmean(daily, axis=0)
    for j, h in enumerate(("1", "6")):
        for label, ratio in (("zero", 1.0), ("material", 0.99)):
            value = observed[j, 0] * ratio - observed[j, 1]
            contrast = sampled[:, j, 0] * ratio - sampled[:, j, 1]
            bounds = 2 * value - np.quantile(contrast, [0.996875, 0.003125])
            test = tests[h][label]
            assert test["delta"] == pytest.approx(value, abs=1e-12)
            np.testing.assert_allclose([test["lo"], test["hi"]], bounds, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "ratio,zero,material",
    [
        (1.1, "below", "below"),
        (1, "unresolved", "below"),
        (0.995, "above", "below"),
        (0.99, "above", "unresolved"),
        (0.85, "above", "above"),
    ],
)
def test_threshold_crossing_is_not_the_same_as_improvement(monkeypatch, ratio, zero, material):
    monkeypatch.setattr(rep, "DRAWS", 541)
    daily = np.ones((69, 2, len(MODELS)))
    daily[:, :, MODELS.index("reversal")] = ratio
    for row in rep.intervals(daily).values():
        assert row["zero"]["decision"] == zero
        assert row["material"]["decision"] == material


def test_zero_denominator_and_disjoint_horizons(monkeypatch):
    monkeypatch.setattr(rep, "DRAWS", 300)
    daily = np.zeros((33, 2, len(MODELS)))
    assert rep._relative({"controls": 0}) is None
    assert rep.intervals(daily)["1"]["material"]["decision"] == "unresolved"
    daily[2, 1, :] = np.nan
    with pytest.raises(ValueError, match="paired horizon"):
        rep.intervals(daily)
    daily[:] = np.nan
    daily[0, :, :] = 1.0
    with pytest.raises(ValueError, match="no scored date"):
        rep.intervals(daily)


def test_public_clocks_blocks_and_market_omissions_reconcile(monkeypatch):
    calls = []
    original = rep.intervals

    def record(x):
        calls.append(len(x))
        return original(x)

    monkeypatch.setattr(rep, "intervals", record)
    saved = rep.verify()
    assert calls == [1430]  # Never run tests on the repaired calendar.
    assert saved["draws"] == 99_999 and saved["confidence"] == 0.99375
    assert saved["cohorts"]["earlier"]["status"] == "unresolved"
    for panel in saved["cohorts"]["earlier"]["panels"].values():
        assert panel["n"] == 0
        for test in panel["tests"].values():
            assert test["lo"] is test["hi"] is test["delta"] is None
            assert test["decision"] == "unresolved"
    day = rep.read_day(rep.PUBLIC)
    for key, data in (
        ("assets", saved["cohorts"]["assets"]),
        ("earlier_exploratory", saved["clock_sensitivity"]),
    ):
        sample = day[(day.cohort == key) & (day.included == 1)]
        for h, panel in data["panels"].items():
            assert ("tests" in panel) == (key == "assets")
            rows = sample[sample.horizon == int(h)]
            assert len(rows) * 24 == panel["n"]
            for asset, expected in panel["exclude_market_pct"].items():
                rest = rows[rows.asset != asset]
                actual = 100 * (1 - rest.reversal.mean() / rest.controls.mean())
                assert actual == pytest.approx(expected, abs=1e-12)
            if key == "assets" and h == "6":
                diff = rows.controls - rows.reversal
                mask = (rows.asset == "AVAXUSDT") & rows.date.between("2025-10-12", "2025-10-18")
                assert 100 * diff[mask].sum() / diff.sum() == pytest.approx(98.79, abs=0.005)


@pytest.mark.parametrize("defect", ["claim", "repair", "accounting", "pin", "promotion", "reallocate"])
def test_public_resealed_misstatements_fail(tmp_path, defect):
    import shutil

    for source in rep.PUBLIC.iterdir():
        shutil.copyfile(source, tmp_path / source.name)
    summary = tmp_path / "summary.json"
    packet = rep.read_json(summary)
    assets = packet["cohorts"]["assets"]
    if defect == "claim":
        assets["panels"]["6"]["tests"]["zero"]["decision"] = "above"
    elif defect == "repair":
        packet["cohorts"]["earlier"] = packet["clock_sensitivity"]
    elif defect == "accounting":
        assets["coverage"]["ADAUSDT"]["missing_minutes"] += 1
    elif defect == "promotion":
        packet["clock_sensitivity"]["panels"]["1"]["tests"] = {}
    elif defect == "reallocate":
        packet["confidence"] = 0.9875
    else:
        pins = tmp_path / "minutes.json"
        pins.write_bytes(pins.read_bytes().replace(b"ADAUSDT", b"BADUSDT", 1))
    summary.write_bytes(rep.encode(packet))
    (tmp_path / "SHA256SUMS").write_bytes(rep.checksums(tmp_path))
    with pytest.raises(ValueError):
        rep.verify(tmp_path)


@pytest.mark.parametrize("defect", ["drop", "flags", "order", "missing", "excluded", "inf"])
def test_loss_grid_does_not_silently_drop_rows_or_split_calendars(defect):
    saved = rep.read_json(rep.PUBLIC / "summary.json")
    day = rep.read_day(rep.PUBLIC)
    rows = day[day.cohort == "assets"].copy()
    if defect == "drop":
        rows = rows.iloc[1:]
    elif defect == "flags":
        rows.iloc[0, 4] = 0
    elif defect == "order":
        rows = rows.iloc[::-1]
    elif defect == "missing":
        rows.iloc[0, -1] = np.nan
    elif defect == "excluded":
        rows.iloc[-1, -1] = 0.0
    else:
        rows.iloc[0, -1] = np.inf
    with pytest.raises(ValueError):
        rep._cohort("assets", rows, saved["cohorts"]["assets"]["coverage"])
