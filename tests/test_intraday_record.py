import json

import numpy as np
import pandas as pd
import pytest

from src.intraday import ASSETS, HORIZONS, MODELS, encode
from src.intraday.features import HOUR, MINUTE
from src.intraday.record import (
    append,
    checkpoint,
    load,
    pending,
    settle,
    summary,
    verify_score,
)

T = pd.Timestamp("2026-12-16 03:00:00", tz="UTC")
S = T + HOUR


def example():
    return {
        "cutoff": T.isoformat(),
        "start": S.isoformat(),
        "study_sha256": "c" * 64,
        "code_sha256": "a" * 64,
        "commit": "3" * 40,
        "versions": {"python": "3.14.11", "numpy": "2.5.3", "pandas": "3.0.6"},
        "inputs": {a: "2" * 64 for a in ASSETS},
        "forecasts": [
            {
                "symbol": asset,
                "horizon": h,
                "state": "ordinary",
                "fit": "2026-12-13T00:00:00+00:00",
                "models": {
                    m: {"variance": 0.16, "quantiles": [0.2, 0.27, 0.33, 0.4, 0.5, 0.6, 0.7]} for m in MODELS
                },
            }
            for asset in ASSETS
            for h in HORIZONS
        ],
    }


def first(tmp_path):
    return append(tmp_path, "issue", example(), T + 5 * MINUTE)


def test_event_order_timing_and_stored_errors(tmp_path):
    issued = first(tmp_path)
    origin = load(tmp_path)
    assert checkpoint(origin) == issued["hash"]
    assert pending(origin, S + HOUR) == []
    assert pending(origin, S + HOUR + MINUTE) == [(issued, 1)]
    with pytest.raises(ValueError):
        append(tmp_path, "issue", example(), T + 6 * MINUTE)
    with pytest.raises(ValueError):
        append(tmp_path, "issue", example(), T + 4 * MINUTE)
    assert len(list(tmp_path.glob("*.json"))) == 1
    bars = {
        a: pd.Series(
            100 * np.exp(np.arange(61) / 1e3), index=pd.date_range(S - MINUTE, periods=61, freq="min")
        )
        for a in ASSETS
    }
    scored = settle(issued, 1, bars)
    with pytest.raises(ValueError):
        append(tmp_path, "score", scored, S + HOUR)
    assert load(tmp_path) == origin
    now = S + HOUR + 2 * MINUTE
    event = append(tmp_path, "score", scored, now)
    rows = load(tmp_path)
    assert rows[0] == issued
    assert event["prev"] == issued["hash"]
    assert summary(rows)["settled"] == 4
    assert summary(rows)["pending"] == 4
    assert pending(rows, S + 7 * HOUR) == [(issued, 6)]
    with pytest.raises(ValueError):
        append(tmp_path, "score", scored, now)
    with pytest.raises(ValueError):
        load(tmp_path, expected=issued["hash"])
    with pytest.raises(ValueError):
        verify_score(issued, {**scored, "horizon": 6})
    scored["results"][0]["qlike"]["har"] += 0.01
    with pytest.raises(ValueError):
        verify_score(issued, scored)
    with pytest.raises(ValueError):
        settle(issued, 1, {k: v.iloc[1:] for k, v in bars.items()})


@pytest.mark.parametrize("offset", [-1, 0, 60, 90])
def test_reject_early_or_late_forecasts(tmp_path, offset):
    with pytest.raises(ValueError):
        append(tmp_path, "issue", example(), T + offset * MINUTE)


@pytest.mark.parametrize("field", ["hash", "prev", "body", "format", "truncated", "sequence"])
def test_tampering_detected(tmp_path, field):
    head = first(tmp_path)["hash"]
    path = next(tmp_path.glob("*.json"))
    entry = json.loads(path.read_bytes())
    if field == "hash":
        entry["hash"] = "0" * 64
    elif field == "prev":
        entry["prev"] = "1" * 64
    elif field == "body":
        entry["body"]["forecasts"][2]["horizon"] = 4
    if field in ("hash", "prev", "body"):
        path.write_bytes(encode(entry))
    elif field == "truncated":
        path.unlink()
    elif field == "format":
        path.write_text(json.dumps(entry))
    elif field == "sequence":
        path.rename(tmp_path / "000004.json")
    with pytest.raises(ValueError):
        load(tmp_path, expected=head)


@pytest.mark.parametrize(
    "field", ["quantile", "symbol", "duplicate", "cutoff", "missing", "fit", "infinite", "future"]
)
def test_bad_forecast_is_rejected_before_any_write(tmp_path, field):
    data = example()
    a = data["forecasts"][0]
    if field == "quantile":
        a["models"]["jump"]["quantiles"][2] = 2
    if field == "symbol":
        a["symbol"] = "FAKE"
    if field == "duplicate":
        data["forecasts"][-1] = a
    if field == "cutoff":
        data["start"] = T.isoformat()
    if field == "missing":
        del a["models"]["jump"]
    if field == "infinite":
        a["models"]["har"]["variance"] = float("inf")
    if field == "fit":
        a["fit"] = (T + HOUR).isoformat()
    if field == "future":
        data["outcome"] = 0.1
    with pytest.raises(ValueError):
        append(tmp_path, "issue", data, T + MINUTE)
    assert not list(tmp_path.glob("*.json"))
