"""AVAX spot archive integrity, exchange-clock ordering, tie endpoints and overlap."""

import gzip
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from src.intraday import venue_sources as source


def ms(day):
    return pd.Timestamp(day, tz="UTC").value // 1_000_000


def archive(rows, *, daily=False):
    header = b"id,timestamp,price,volume,side" + (b",rpi" if daily else b"")
    # Opaque fields are deliberately irrelevant to prices, record identity and ordering.
    body = b"".join(f"4,{t},{p},unused,unused,0\n".encode() for t, p in rows)
    return gzip.compress(header + b"\n" + body)


def save(folder, manifest, name, data):
    (folder / name).write_bytes(data)
    manifest[name] = hashlib.sha256(data).hexdigest()


def test_pinned_calendar_and_manifest_identity(tmp_path, monkeypatch):
    files = source.pins()
    assert set(files) == {f"AVAXUSDT-2025-{m:02}.csv.gz" for m in range(4, 11)} | {
        f"AVAXUSDT_2025-10-{d}.csv.gz" for d in range(10, 20)
    }
    files["AVAXUSDT_2025-10-20.csv.gz"] = "f" * 64
    raw = source.pin_bytes(files)
    (tmp_path / "trades.json").write_bytes(raw)
    monkeypatch.setattr(source, "PUBLIC", tmp_path)
    with pytest.raises(ValueError, match="manifest digest"):
        source.pins()
    monkeypatch.setattr(source, "MANIFEST", hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="archive list"):
        source.pins()


def test_offline_and_pinned_download(monkeypatch, tmp_path):
    name = source.MONTHLY["2025-04"]
    body = archive([(ms("2025-04-01"), "1.5")])
    manifest = {name: hashlib.sha256(body).hexdigest()}
    monkeypatch.setattr(source, "pins", lambda: manifest)
    seen = []

    class Client:
        def open(self, req, timeout):
            seen.append(req.full_url)
            stream = io.BytesIO(body)
            stream.status = 200
            stream.headers = {"Content-Length": str(len(body))}
            return stream

    monkeypatch.setattr(source, "build_opener", lambda *_: Client())
    with pytest.raises(FileNotFoundError):
        source.prepare(tmp_path, download=False)
    assert not seen
    good = manifest[name]
    manifest[name] = "a" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        source.prepare(tmp_path, download=True)
    assert not list(tmp_path.iterdir())
    manifest[name] = good
    source.prepare(tmp_path, download=True)
    source.prepare(tmp_path, download=True)
    source.prepare(tmp_path, download=False)
    assert seen == [f"https://public.bybit.com/spot/AVAXUSDT/{name}"] * 2
    (tmp_path / name).write_bytes(body + b"x")
    with pytest.raises(ValueError, match="digest mismatch"):
        source.prepare(tmp_path, download=True)
    with pytest.raises(ValueError, match="digest mismatch"):
        source.read(tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        (1, "1743465600"),
        (1, "1743465600000000"),
        (1, "1743465600.00"),
        (1, ms("2025-04-01") - 1),
        (1, ms("2025-05-01")),
        (1, "not-a-time"),
        (2, "0.0"),
        (2, "NaN"),
        (2, "-1"),
        (2, "1e309"),
        (2, "inf"),
        (2, "9" * 500),
        (5, "2"),
        (5, "0,extra"),
    ],
)
def test_malformed_field_blocks_every_record_including_nonterminal(tmp_path, field, value):
    fields = ["1", str(ms("2025-04-01")), "2.0", "1", "buy", "0"]
    fields[field] = str(value)
    end = f"2,{ms('2025-04-01') + 1},3.2,1,buy,0\n"
    data = gzip.compress(source.HEADER + b"\n" + (",".join(fields) + "\n" + end).encode())
    manifest = {}
    save(tmp_path, manifest, source.MONTHLY["2025-04"], data)
    with pytest.raises(ValueError, match="time|price|layout"):
        source._records(tmp_path, "2025-04", manifest, {})


@pytest.mark.parametrize("defect", ["empty", "header", "short", "blank"])
def test_unexpected_file_shape(tmp_path, defect):
    raw = gzip.decompress(archive([(ms("2025-10-10"), 2)], daily=True))
    if defect == "empty":
        raw = raw.splitlines(keepends=True)[0]
    elif defect == "header":
        raw = raw.replace(b",rpi", b"")
    elif defect == "short":
        raw = raw[:-3] + b"\n"
    else:
        raw += b"\n"
    manifest = {}
    save(tmp_path, manifest, source.DAILY["2025-10-10"], gzip.compress(raw))
    with pytest.raises(ValueError, match="empty|header|layout"):
        source._records(tmp_path, "2025-10-10", manifest, {})


def day_rows(day):
    t = ms(day)
    return [(t, "2.00"), (t, "3"), (t + 1, "4"), (t + 1, "5"), (t + 1, "4")]


@pytest.fixture
def panel(tmp_path, monkeypatch):
    manifest = {}
    t = ms("2025-04-01")
    rows = [
        (t + 59_999, "1"),
        (t + 200, "9"),
        (t + 59_999, "2"),
        (t + 60_000, "7"),
        (t + 60_000, "8"),
        (t + 60_000, "7"),
        (t + 180_000, "5"),
    ]
    save(tmp_path, manifest, source.MONTHLY["2025-04"], archive(rows))
    for month in source.MONTHS[1:-1]:
        save(tmp_path, manifest, source.MONTHLY[month], archive([(ms(month), "20")]))
    october = []
    for day, name in source.DAILY.items():
        rows = day_rows(day)
        october.extend(rows)
        # Nonterminal ties may arrive in either order. Decimal formatting can change.
        rows[0] = (ms(day), "2")
        rows[:2] = rows[:2][::-1]
        save(tmp_path, manifest, name, archive(rows, daily=True))
    october.append((ms("2025-11-01") - 1, "11"))
    save(tmp_path, manifest, source.MONTHLY["2025-10"], archive(october))
    monkeypatch.setattr(source, "pins", lambda: manifest)
    return manifest


def test_strict_clock_stable_ties_and_no_carry(tmp_path, panel):
    frame, stats = source.read(tmp_path)
    assert frame.index.equals(pd.date_range("2025-04-01", periods=308160, freq="min", tz="UTC"))
    assert frame.columns.tolist() == ["last", "first"]
    np.testing.assert_equal(
        frame.iloc[:4].to_numpy(),
        np.array([[2, 1], [7, 7], [np.nan, np.nan], [5, 5]]),
    )
    assert frame.iloc[-1].tolist() == [11, 11]
    assert stats["trades"] == stats["unlabelled_fields"] == 63
    assert stats["minutes"] == 19 and stats["empty_minutes"] == 308141
    assert stats["time_reversals"] == stats["changed_minutes"] == 1
    assert stats["tied_timestamps"] == 22 and stats["tied_trades"] == 55
    assert stats["mixed_minutes"] == stats["tied_minutes"] == 12
    assert stats["first_minute"] == "2025-04-01T00:00:00+00:00"
    assert stats["last_minute"] == "2025-10-31T23:59:00+00:00"
    assert stats["longest_gap_minutes"] == 39 * 1440 - 1
    assert set(stats["daily"]) == set(source.DAYS)
    assert all(row["trades"] == 5 and row["same_observations"] for row in stats["daily"].values())
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats


@pytest.mark.parametrize(
    "defect,field",
    [
        ("multiplicity", "same_observations"),
        ("precision", "same_observations"),
        ("first", "same_first"),
        ("last", "same_last"),
        ("time", "same_observations"),
    ],
)
def test_overlapping_archive_disagreement_stops_replay(tmp_path, panel, defect, field):
    day = "2025-10-15"
    rows = day_rows(day)
    if defect == "multiplicity":
        rows.append(rows[-1])
    elif defect == "precision":
        rows[0] = (ms(day), "2.000000000000000000001")
    elif defect == "first":
        rows[2], rows[3] = rows[3], rows[2]
    elif defect == "last":
        rows[3], rows[4] = rows[4], rows[3]
    else:
        rows[-1] = (ms(day) + 2, "4")
    save(tmp_path, panel, source.DAILY[day], archive(rows, daily=True))
    with pytest.raises(ValueError, match=f"mismatch on {day}.*'{field}': False"):
        source.read(tmp_path)
