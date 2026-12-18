"""Fixed directory, exact ranking, explicit absence and fail-closed replay."""

import hashlib
import io
import json
import zipfile
from decimal import localcontext

import pandas as pd
import pytest

from src.intraday import universe_sources as sources


def archive(name, rows):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        body = "".join(",".join(map(str, row)) + "\n" for row in rows)
        z.writestr(name[:-4] + ".csv", body)
    return out.getvalue()


def candle(start, duration):
    return [start, 12, 13, 11, 12, 3, start + duration - 1, 36, 1, 2, 24, 0]


def month():
    return [candle(1_667_260_800_000 + d * 86_400_000, 86_400_000) for d in range(30)]


def record(asset, rows):
    name = asset + "-1d-2022-11.zip"
    return {name: sources._daily(asset, archive(name, rows))}


def test_decimal_selection_including_ties_and_exclusions():
    rows = month()
    rows[-1][7] = "10000000000000000.00000001"
    daily = record("B2USDT", rows) | record("AUSDT", rows)
    rows[-1][7] = "10000000000000000.00000002"
    daily.update(record("ZUSDT", rows))
    daily.update(record("BTCUSDT", rows))
    daily.update(record("AVAXUSDT", rows))
    daily.update(record("FILUSDT", rows))
    assert daily["ZUSDT-1d-2022-11.zip"]["quote_volume"] == "10000000000001044.00000002"
    with localcontext() as ctx:
        ctx.prec = 5
        assert sources._rank(daily) == ["ZUSDT", "AUSDT", "B2USDT"]


def test_missing_abbreviated_or_inactive_day_excludes_the_symbol():
    rows = month()
    incomplete = record("XUSDT", rows[1:])
    rows[0][6] -= 1
    short = record("YUSDT", rows)
    rows[0][6] += 1
    for i in (5, 7, 8, 9, 10):
        rows[10][i] = 0
    inactive = record("ZUSDT", rows)
    daily = incomplete | short | inactive
    assert sources._rank(daily) == []
    assert [(r["days"], r["full_days"], r["valid_days"]) for r in daily.values()] == [
        (29, 29, 29),
        (30, 29, 29),
        (30, 30, 29),
    ]
    for row in daily.values():
        assert row["status"] == "ineligible"
    next(iter(daily.values()))["status"] = "eligible"
    with pytest.raises(ValueError, match="eligibility"):
        sources._rank(daily)


@pytest.mark.parametrize(
    "column,value",
    [
        (0, 1_667_260_800_000),
        (0, 1_667_347_200_001),
        (0, 1_669_852_800_000),
        (6, 1_667_347_200_000 - 1),
        (6, 1_667_433_600_000),
        (1, 14),
        (7, "nan"),
        (7, "1e1000"),
        (8, "1.5"),
        (8, 0),
        (10, 37),
    ],
)
def test_unexpected_invalid_day_blocks_replay(column, value):
    rows = month()
    rows[1][column] = value
    with pytest.raises(ValueError):
        record("XUSDT", rows)


def test_daily_member_and_schema():
    with pytest.raises(ValueError, match="archive members"):
        sources._daily("XUSDT", archive("YUSDT-1d-2022-11.zip", month()))
    rows = month()
    rows[0].pop()
    with pytest.raises(ValueError, match="schema"):
        record("XUSDT", rows)


SELECTED = (
    "BUSDUSDT",
    "MATICUSDT",
    "CHZUSDT",
    "MASKUSDT",
    "SHIBUSDT",
    "APTUSDT",
    "TWTUSDT",
    "EURUSDT",
    "APEUSDT",
    "DYDXUSDT",
    "ALGOUSDT",
    "OPUSDT",
)


def test_published_directory_eligibility_and_months_offline(monkeypatch):
    monkeypatch.setattr(sources, "_fetch", lambda *_: pytest.fail("offline inventory requested data"))
    assert sources.inventory() == SELECTED
    data = json.loads((sources.PUBLIC / "inventory.json").read_bytes())
    assert len(data["symbols"]) == 3788
    assert len(data["daily"]) == 792
    assert len(data["ranking"]) == 314
    assert len(data["excluded"]) == 18
    assert data["daily"]["FTTUSDT-1d-2022-11.zip"]["status"] == "ineligible"
    assert sum(row["sha256"] is None for row in data["daily"].values()) == 448
    pins = json.loads((sources.PUBLIC / "minutes.json").read_bytes())
    assert len(pins) == 12 * 59
    assert sum(sha is None for sha in pins.values()) == 77
    assert sources.available("BUSDUSDT") == sources.MONTHS[:24]
    assert sources.available("MATICUSDT") == sources.MONTHS[:33]
    assert sources.available("APTUSDT") == sources.MONTHS[9:]
    assert sources.available("APEUSDT") == sources.MONTHS[2:]
    assert sources.available("OPUSDT") == sources.MONTHS[5:]
    with pytest.raises(ValueError, match="outside"):
        sources.available("BTCUSDT")


@pytest.mark.parametrize("defect", ["symbol", "excluded", "omission", "rank", "replacement", "status"])
def test_selection_rechecks_public_records(defect):
    data = json.loads((sources.PUBLIC / "inventory.json").read_bytes())
    if defect == "symbol":
        data["symbols"].pop()
    elif defect == "excluded":
        data["excluded"].pop()
    elif defect == "omission":
        del data["daily"]["0GUSDT-1d-2022-11.zip"]
    elif defect == "rank":
        data["ranking"][-2:] = data["ranking"][-2:][::-1]
    elif defect == "replacement":
        data["selected"][-1] = data["ranking"][12]
    else:
        data["daily"]["BTCUSDT-1d-2022-11.zip"]["status"] = "eligible"
    with pytest.raises(ValueError):
        sources._selection(data)


def test_digest_also_binds_unlisted_symbols_outside_the_top_twelve(tmp_path, monkeypatch):
    data = json.loads((sources.PUBLIC / "inventory.json").read_bytes())
    data["symbols"].remove("0GUSDT")
    data["symbols"].append("OTHERUSDT")
    data["symbols"].sort()
    data["daily"]["OTHERUSDT-1d-2022-11.zip"] = data["daily"].pop("0GUSDT-1d-2022-11.zip")
    assert sources._selection(data) == SELECTED
    (tmp_path / "inventory.json").write_bytes(sources.pin_bytes(data))
    monkeypatch.setattr(sources, "PUBLIC", tmp_path)
    with pytest.raises(ValueError, match="digest mismatch for inventory"):
        sources.inventory()


@pytest.mark.parametrize("defect", ["removed", "extra", "bad_hash", "replacement", "newly_available"])
def test_monthly_pins_and_absences_are_frozen(defect, tmp_path, monkeypatch):
    raw = (sources.PUBLIC / "inventory.json").read_bytes()
    (tmp_path / "inventory.json").write_bytes(raw)
    minutes = json.loads((sources.PUBLIC / "minutes.json").read_bytes())
    if defect == "removed":
        del minutes["BUSDUSDT-1m-2025-01.zip"]
    elif defect == "extra":
        minutes["BUSDUSDT-1m-2026-12.zip"] = None
    elif defect == "bad_hash":
        minutes["BUSDUSDT-1m-2022-01.zip"] = "0" * 63
    elif defect == "replacement":
        minutes["BUSDUSDT-1m-2022-01.zip"] = "0" * 64
    else:
        minutes["BUSDUSDT-1m-2025-01.zip"] = "0" * 64
    raw = sources.pin_bytes(minutes)
    (tmp_path / "minutes.json").write_bytes(raw)
    monkeypatch.setattr(sources, "PUBLIC", tmp_path)
    if defect in {"removed", "extra", "bad_hash"}:
        monkeypatch.setattr(sources, "MINUTES_SHA256", hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="digest|coverage"):
        sources.inventory()


@pytest.fixture
def panel(monkeypatch):
    """One daily file and two listed months on opposite sides of the timestamp unit switch."""
    asset = "XUSDT"
    dec = pd.Timestamp("2024-12-31T23:57Z").value // 1_000_000
    feb = pd.Timestamp("2025-02-01T00:00Z").value // 1000
    old = [candle(dec + i * 60_000, 60_000) for i in range(3)]
    old[1][6] -= 1
    for i in (5, 7, 8, 9, 10):
        old[2][i] = 0
    new = [candle(feb + i * 60_000_000, 60_000_000) for i in range(2)]
    new[0][6] -= 1
    payloads = {
        "XUSDT-1d-2022-11.zip": archive("XUSDT-1d-2022-11.zip", month()),
        "XUSDT-1m-2024-12.zip": archive("XUSDT-1m-2024-12.zip", old),
        "XUSDT-1m-2025-02.zip": archive("XUSDT-1m-2025-02.zip", new),
    }
    daily = {
        "XUSDT-1d-2022-11.zip": sources._daily(asset, payloads["XUSDT-1d-2022-11.zip"]),
        "YUSDT-1d-2022-11.zip": {"sha256": None, "status": "unlisted"},
    }
    minutes = {
        "XUSDT-1m-2024-12.zip": hashlib.sha256(payloads["XUSDT-1m-2024-12.zip"]).hexdigest(),
        "XUSDT-1m-2025-01.zip": None,
        "XUSDT-1m-2025-02.zip": hashlib.sha256(payloads["XUSDT-1m-2025-02.zip"]).hexdigest(),
    }
    monkeypatch.setattr(sources, "_manifests", lambda: ((asset,), daily, minutes))
    return payloads


def test_pinned_download_and_offline_replay_preserve_gaps(monkeypatch, tmp_path, panel):
    from src.intraday import sources as upstream

    seen = []

    def request(url, out, limit):
        name = url.rsplit("/", 1)[1]
        assert url == f"{upstream.ARCHIVE}XUSDT/{name.split('-')[1]}/{name}"
        out.write(panel[name])
        seen.append(name)

    monkeypatch.setattr(upstream, "request", request)
    assert sources.prepare(tmp_path, download=True) == ("XUSDT",)
    assert seen[0] == "XUSDT-1d-2022-11.zip" and sorted(seen) == sorted(panel)
    monkeypatch.setattr(sources, "_fetch", lambda *_: pytest.fail("network in offline replay"))
    (tmp_path / "XUSDT-1m-2025-01.zip").write_bytes(b"unlisted file in cache")
    assert sources.prepare(tmp_path, download=False) == ("XUSDT",)
    assert sources.available("XUSDT") == ("2024-12", "2025-02")
    bars = sources.load("XUSDT", tmp_path)
    assert bars.attrs["quarantined"] == 2
    assert bars.trades.tolist() == [1, 0, 1]
    assert bars.index.strftime("%Y-%m-%d %H:%M %Z").tolist() == [
        "2024-12-31 23:57 UTC",
        "2024-12-31 23:59 UTC",
        "2025-02-01 00:01 UTC",
    ]
    (tmp_path / "XUSDT-1m-2024-12.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        sources.load("XUSDT", tmp_path)


def test_listed_failure_cannot_become_an_absence(tmp_path, monkeypatch, panel):
    monkeypatch.setattr(sources, "_fetch", lambda *_: pytest.fail("network in offline replay"))
    with pytest.raises(FileNotFoundError):
        sources.prepare(tmp_path, download=False)
    for name, payload in panel.items():
        (tmp_path / name).write_bytes(payload)
    _, daily, _ = sources._manifests()
    row = daily["XUSDT-1d-2022-11.zip"]
    row["quote_volume"] = "0.1"
    with pytest.raises(ValueError, match="aggregates"):
        sources.prepare(tmp_path, download=False)
    row["quote_volume"] = "1080"
    (tmp_path / "XUSDT-1m-2024-12.zip").write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        sources.prepare(tmp_path, download=False)
    (tmp_path / "XUSDT-1d-2022-11.zip").write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        sources.prepare(tmp_path, download=False)


@pytest.mark.parametrize("failure", ["outage", "changed"])
def test_download_failure_blocks_minute_acquisition(tmp_path, monkeypatch, panel, failure):
    from src.intraday import sources as upstream

    def request(url, out, limit):
        assert url.endswith("XUSDT-1d-2022-11.zip")
        if failure == "outage":
            raise OSError("offline")
        out.write(b"changed source bytes")

    monkeypatch.setattr(upstream, "request", request)
    with pytest.raises(ValueError, match="XUSDT-1d-2022-11.zip"):
        sources.prepare(tmp_path, download=True)
    assert not list(tmp_path.iterdir())


def test_a_correct_digest_does_not_excuse_an_invalid_minute(tmp_path, panel):
    name = "XUSDT-1m-2024-12.zip"
    row = candle(pd.Timestamp("2024-12-01T00:00Z").value // 1_000_000, 60_000)
    row[6] = row[0] - 1
    payload = archive(name, [row])
    _, _, minutes = sources._manifests()
    minutes[name] = hashlib.sha256(payload).hexdigest()
    (tmp_path / name).write_bytes(payload)
    with pytest.raises(ValueError, match="end before start"):
        sources.load("XUSDT", tmp_path)


def test_directory_modification_dates_are_descriptive_and_match_the_captured_inventory():
    """LastModified is evidence about a snapshot, never a market or model input."""
    raw = (sources.PUBLIC.parent / "universe-metadata.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest() == "0a7ea8afa27c7255f1c3594823fda5668aa09f77f589b82f590f1f976f266785"
    )
    metadata = json.loads(raw)
    snapshot = json.loads((sources.PUBLIC / "inventory.json").read_bytes())
    assert set(metadata) == {k for k, v in snapshot["daily"].items() if v["sha256"]}
    assert len(metadata) == 344
    assert all(v["bytes"] > 0 for v in metadata.values())
    later = [k for k, v in metadata.items() if v["last_modified"][:10] != "2022-12-02"]
    assert later == [snapshot["ranking"][-1] + sources.DAILY] == ["NBTUSDT-1d-2022-11.zip"]
    assert metadata[later[0]]["last_modified"] == "2023-01-04T04:28:46.000Z"


def test_traded_minute_prices_and_decimal_flows_reconcile_with_the_ranking_source():
    first = 1_667_260_800_000
    minutes = [list(map(str, candle(first + i * 60_000, 60_000))) for i in range(1440)]
    for row in (minutes[0], minutes[-1]):
        row[1:6] = ["42", "42", "42", "42", "0"]
        row[7:11] = ["0"] * 4
    day = list(map(str, candle(first, 86_400_000)))
    for j in (5, 7, 8, 9, 10):
        day[j] = str(int(day[j]) * 1438)
    sources._compare_day(day, minutes)
    with pytest.raises(ValueError, match="incomplete"):
        sources._compare_day(day, minutes[:-1])
    minutes[35][7] = "36.00000001"
    with pytest.raises(ValueError, match="column 7"):
        sources._compare_day(day, minutes)
    minutes[35][7] = "36"
    minutes[35][2] = "13.01"
    with pytest.raises(ValueError, match="prices"):
        sources._compare_day(day, minutes)
