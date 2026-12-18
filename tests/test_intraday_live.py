import json

import numpy as np
import pandas as pd
import pytest

from src.intraday import ASSETS, live
from src.intraday.features import HOUR, MINUTE
from src.intraday.record import load, summary
from tests.test_intraday_record import S, T, example


def mock_bars(url):
    from urllib.parse import parse_qs, urlparse

    query = parse_qs(urlparse(url).query)
    start, end = (int(query[x][0]) for x in ("startTime", "endTime"))
    assert end < int(S.timestamp() * 1000)
    return json.dumps(
        [[t, 100, 100, 99, 100, 10, t + 59999, 1000, 1, 4, 400, 0] for t in range(start, end, 60000)]
    ).encode()


def test_only_closed_windows_and_cache_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "read_small", mock_bars)
    left = T - 30 * HOUR
    prices = live.public_bars("ETHUSDT", left, T, tmp_path)
    assert len(prices) == 30 * 60
    assert prices.index[-1] == T - MINUTE
    monkeypatch.setattr(live, "read_small", lambda u: 1 / 0)
    pd.testing.assert_frame_equal(prices, live.public_bars("ETHUSDT", left, T, tmp_path))
    entry = next(tmp_path.rglob("*.json"))
    entry.write_bytes(b"[]")
    with pytest.raises(ValueError, match="digest"):
        live.public_bars("ETHUSDT", left, T, tmp_path)
    with pytest.raises(ValueError):
        live.public_bars("../BTC", left, T, tmp_path)


def test_does_not_accept_open_candles(monkeypatch, tmp_path):
    def extra(u):
        data = json.loads(mock_bars(u))
        last = data[-1][0] + 60000
        return json.dumps(data + [[last, 100, 100, 99, 100, 10, last + 59999, 1000, 1, 4, 400, 0]]).encode()

    monkeypatch.setattr(live, "read_small", extra)
    with pytest.raises(ValueError):
        live.public_bars("BTCUSDT", T - HOUR, T, tmp_path)
    assert not list(tmp_path.rglob("*.json"))


def test_different_clocks_abort(monkeypatch):
    monkeypatch.setattr(live, "read_small", lambda u: b'{"serverTime":1}')
    with pytest.raises(ValueError, match="clock"):
        live.now()


@pytest.mark.parametrize("late", [False, True])
def test_refuses_late_publication_even_when_fitting_started_in_time(monkeypatch, tmp_path, late):
    times = iter([T + 2 * MINUTE, S if late else T + 3 * MINUTE])
    monkeypatch.setattr(live, "now", lambda: next(times))
    monkeypatch.setattr(live, "snapshot", lambda *args: {})
    monkeypatch.setattr(live, "issue", lambda *args: example())
    monkeypatch.setattr(live, "revision", lambda: "3" * 40)
    folder = tmp_path / "record"
    if late:
        with pytest.raises(ValueError):
            live.publish(folder, tmp_path)
        assert not load(folder)
    else:
        live.publish(folder, tmp_path)
        assert summary(load(folder))["issued"] == 8


def test_manual_update_scores_all_matured_only(monkeypatch, tmp_path):
    folder = tmp_path / "record"
    live.append(folder, "issue", example(), T + 2 * MINUTE)

    def prices(symbol, start, end, cache):
        assert symbol in ASSETS
        index = pd.date_range(start, end - MINUTE, freq="min")
        return pd.DataFrame({"close": np.exp(np.arange(len(index)) * 0.0001) * 100}, index=index)

    monkeypatch.setattr(live, "public_bars", prices)
    monkeypatch.setattr(live, "now", lambda: S + 2 * HOUR)
    assert live.update(folder, tmp_path) == 1
    assert live.update(folder, tmp_path) == 0
    assert summary(load(folder))["pending"] == 4
    monkeypatch.setattr(live, "now", lambda: S + 7 * HOUR)
    assert live.update(folder, tmp_path) == 1
    assert summary(load(folder))["settled"] == 8
