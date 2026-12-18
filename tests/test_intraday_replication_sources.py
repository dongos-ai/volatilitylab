"""Archive lineage and full-minute validation for the fixed follow-up sample."""

import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from src.intraday import replication_sources as sources
from src.intraday.replication_sources import (
    COHORTS,
    Cohort,
    acquire,
    checked_pins,
    load,
    unpack,
)

EARLY = Cohort(("BTCUSDT",), "2019-01-01", "2019-01-01", "2019-02-01")
NAME = EARLY.files("BTCUSDT")[0]


def candle(start, scale=1):
    return [start, 12, 13, 11, 12, 3, start + 60000 * scale - 1, 36, 1, 2, 24, 0]


def archive(*rows, name=NAME):
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w") as z:
        z.writestr(name[:-4] + ".csv", "".join(",".join(map(str, row)) + "\n" for row in rows))
    return body.getvalue()


def test_exact_followup_scope_and_no_cross_cohort_file_reuse():
    new, old = COHORTS.values()
    assert len(new.urls()) == 8 * 59
    assert len(old.urls()) == 4 * 36
    assert not set(new.urls()).intersection(old.urls())
    assert set(new.assets).intersection(old.assets) == {"LTCUSDT"}
    assert old.files("LTCUSDT")[-1] == "LTCUSDT-1m-2021-12.zip"
    assert new.files("LTCUSDT")[0] == "LTCUSDT-1m-2022-01.zip"
    with pytest.raises(ValueError):
        old.files("FAKE")


@pytest.mark.parametrize("year,scale", [(2019, 1), (2025, 1000)])
def test_abbreviated_bars_quarantined_only_after_validation(year, scale):
    name = f"BTCUSDT-1m-{year}-01.zip"
    start = pd.Timestamp(f"{year}-01-01", tz="UTC").value // 1_000_000 * scale
    rows = [candle(start + j * 60000 * scale, scale) for j in range(4)]
    rows[1][6] = rows[1][0]
    rows[2][6] -= 1
    for idx in (5, 7, 8, 9, 10):
        rows[-1][idx] = 0
    b = unpack(archive(*rows, name=name), name)
    assert b.attrs["quarantined"] == 2
    assert b.index.minute.tolist() == [0, 3]
    assert b.trades.tolist() == [1, 0]
    rows[1][1] = -10
    with pytest.raises(ValueError):
        unpack(archive(*rows, name=name), name)


@pytest.mark.parametrize(
    "defect", ["overlong", "negative", "unaligned", "duplicate", "order", "month", "float"]
)
def test_invalid_bar_cannot_hide_in_quarantine(defect):
    t = 1_546_300_800_000
    a, b = candle(t), candle(t + 60000)
    b[6] -= 10
    if defect == "overlong":
        b[6] += 11
    elif defect == "negative":
        b[6] = b[0] - 1
    elif defect == "unaligned":
        b[0] += 2
    elif defect == "duplicate":
        a[0] = b[0]
        a[6] = b[6]
    elif defect == "order":
        a, b = b, a
    elif defect == "month":
        b = candle(t + 31 * 86400000)
        b[6] -= 1
    else:
        b[6] += 0.25
    with pytest.raises(ValueError):
        unpack(archive(a, b), NAME)


def test_one_missing_or_changed_source_prevents_replay(tmp_path, monkeypatch):
    payload = archive(candle(1_546_300_800_000))
    pins = {NAME: hashlib.sha256(payload).hexdigest()}
    with pytest.raises(FileNotFoundError):
        load(EARLY, "BTCUSDT", tmp_path, pins)
    path = tmp_path / NAME
    path.write_bytes(payload)
    assert len(load(EARLY, "BTCUSDT", tmp_path, pins)) == 1
    path.write_bytes(payload + b"x")
    with pytest.raises(ValueError, match="digest mismatch"):
        load(EARLY, "BTCUSDT", tmp_path, pins)

    def failed(url, cache, expected):
        assert url == EARLY.urls()[NAME] and expected == pins[NAME]
        raise OSError("simulated outage")

    monkeypatch.setattr(sources, "_fetch", failed)
    with pytest.raises(RuntimeError, match="1 archive failures"):
        acquire(EARLY, tmp_path, pins)
    with pytest.raises(ValueError):
        acquire(EARLY, tmp_path, pins, 4)


def test_archive_list_is_not_extensible_by_its_own_manifest(tmp_path):
    pins = {name: "a" * 64 for cohort in COHORTS.values() for name in cohort.urls()}
    path = tmp_path / "minutes.json"
    path.write_text(json.dumps(pins, sort_keys=True, indent=2) + "\n")
    assert checked_pins(path) == pins
    pins["new-file.zip"] = pins.pop(NAME)
    path.write_text(json.dumps(pins, sort_keys=True, indent=2) + "\n")
    with pytest.raises(ValueError, match="archive list"):
        checked_pins(path)


def tick(value):
    return pd.Timestamp(f"2020-12-21T{value}Z").value // 1_000_000


@pytest.mark.parametrize("symbol", COHORTS["earlier"].assets)
def test_strict_rejection_precedes_separate_earlier_clock_sensitivity(symbol):
    name = f"{symbol}-1m-2020-12.zip"
    start, end = sources.CLOCKS[symbol]
    bad = candle(tick(start))
    bad[6] = tick(end)
    payload = archive(candle(tick("13:46:00")), bad, candle(tick("18:00:00")), name=name)
    with pytest.raises(ValueError, match="end before start"):
        unpack(payload, name)
    data = unpack(payload, name, sensitivity=True)
    assert data.attrs["reversed"] == 1
    assert data.attrs["quarantined"] == 0
    assert data.index.strftime("%H:%M").tolist() == ["13:46", "18:00"]


@pytest.mark.parametrize("defect", ["start", "end", "next", "other_asset", "duplicate", "missing", "volume"])
def test_changed_identity_or_invalid_fields_cannot_be_quarantined(defect):
    name = "BTCUSDT-1m-2020-12.zip"
    bad = candle(tick("14:09:00"))
    bad[6] = tick("13:47:20.521")
    rows = [candle(tick("14:07:00")), bad, candle(tick("18:00:00"))]
    if defect == "start":
        bad[0] -= 60_000
    elif defect == "end":
        bad[6] -= 1
    elif defect == "next":
        rows[-1] = candle(tick("18:01:00"))
    elif defect == "other_asset":
        name = "ADAUSDT-1m-2020-12.zip"
    elif defect == "duplicate":
        rows[0][6] = bad[6]
    elif defect == "missing":
        del rows[1]
    else:
        bad[9] = 9999
    with pytest.raises(ValueError):
        unpack(archive(*rows, name=name), name, sensitivity=True)
