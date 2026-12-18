import hashlib
import io
import zipfile

import numpy as np
import pytest

from src.intraday.sources import months, ticks, unpack, verify


def bar(symbol, ms, scale=1):
    return f"{ms * scale},100,101,98,99,2,{(ms + 60000) * scale - 1},199,3,1,99,0\n"


def package(name, body):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr(name[:-4] + ".csv", body.encode())
    return stream.getvalue()


@pytest.mark.parametrize(
    "month,open_ms,scale", [("2024-01", 1704067200000, 1), ("2025-01", 1735689600000, 1000)]
)
def test_timestamps_and_gaps(tmp_path, month, open_ms, scale):
    name = f"BTCUSDT-1m-{month}.zip"
    payload = package(name, bar("BTC", open_ms, scale) + bar("BTC", open_ms + 120000, scale))
    df = unpack(payload, name)
    assert df.index[0].value == open_ms * 1_000_000
    assert df.index[1] - df.index[0] == np.timedelta64(2, "m")
    assert df.columns.tolist() == [
        "open",
        "high",
        "low",
        "close",
        "base",
        "quote",
        "trades",
        "buy_base",
        "buy",
    ]
    assert df.buy.iloc[0] == 99
    (tmp_path / name).write_bytes(payload)
    with pytest.raises(ValueError, match="digest"):
        verify(tmp_path / name, "0" * 64)
    verify(tmp_path / name, hashlib.sha256(payload).hexdigest())


@pytest.mark.parametrize(
    "fault", ["duplicate", "reversed", "impossible", "volume", "time", "wrong", "outside", "count", "nan"]
)
def test_corrupt_source_is_rejected(fault):
    start = 1735689600000
    name = "BTCUSDT-1m-2025-01.zip"
    first = bar("BTC", start, 1000)
    second = bar("BTC", start + 60000, 1000)
    body = {
        "duplicate": first + first,
        "reversed": second + first,
        "impossible": first.replace(",101,", ",97,"),
        "volume": first.replace(",199,", ",1,"),
        "time": bar("BTC", start, 1),
        "wrong": first,
        "outside": bar("BTC", start - 60000, 1000),
        "count": first.replace(",3,", ",1.5,"),
        "nan": first.replace(",199,", ",NaN,"),
    }[fault]
    with pytest.raises(ValueError):
        unpack(package(name if fault != "wrong" else "other.zip", body), name)


def test_universe_and_switch():
    assert len(list(months())) == 4 * 59
    urls = list(ticks())
    assert len(set(urls)) == 128
    assert any("kraken/trades/2026/07/01/XBT-USD" in x for x in urls)
    assert any("kraken/quotes/2026/10/01/BTC-USD" in x for x in urls)
    assert all(x.startswith("https://") for x in urls)


def test_known_shortened_minute_is_quarantined_without_reading_the_next_bar():
    t = 1679661540000
    name = "BTCUSDT-1m-2023-03.zip"
    short = bar("BTC", t).replace(str(t + 59999), str(t + 41646))
    sample = bar("BTC", t - 60000) + short + bar("BTC", t + 81 * 60000)
    df = unpack(package(name, sample), name)
    assert len(df) == 2 and df.attrs["quarantined"] == 1
    early = unpack(package(name, bar("BTC", t - 60000) + short), name)
    assert len(early) == 1 and early.attrs["quarantined"] == 1
    unknown = bar("BTC", t - 60000).replace(str(t - 1), str(t - 3100))
    with pytest.raises(ValueError):
        unpack(package(name, unknown + bar("BTC", t + 60000)), name)
