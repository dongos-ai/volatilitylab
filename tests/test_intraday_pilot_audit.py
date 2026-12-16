"""Synthetic clocks and independently known predictions for the read-only pilot audit."""

import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from scripts import audit_pilot as pilot

core = pilot.core
T = pd.Timestamp("2026-12-16T05:00:00Z")


def make_page(cache, start, count, damage=None):
    begin = int(start.timestamp()) * 1000
    path = cache / "rest" / f"BTCUSDT-{begin}-{begin + count * 60000}.json"
    path.parent.mkdir(exist_ok=True)
    rows = [
        [t, 100, 100, 100, "100", 10, t + 59999, "1000", 5, 4, "400", 0]
        for t in range(begin, begin + count * 60000, 60000)
    ]
    if damage == "extra":
        rows.append(rows[-1])
    if damage == "start":
        rows[-1][0] += 60000
    if damage == "end":
        rows[-1][6] -= 1
    if damage == "negative":
        rows[0][10] = "-1"
    raw = json.dumps(rows).encode()
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(
        "0" * 64 if damage == "digest" else hashlib.sha256(raw).hexdigest()
    )


@pytest.mark.parametrize("bad", ["extra", "start", "end", "negative", "digest", None])
def test_exact_rest_page_boundaries_and_hash(tmp_path, bad):
    make_page(tmp_path, T, 960)
    make_page(tmp_path, T + 960 * pilot.MINUTE, 1, bad)
    args = (tmp_path, "BTCUSDT", T, T + 961 * pilot.MINUTE)
    if bad:
        with pytest.raises(ValueError, match="REST|digest"):
            pilot.rest(*args)
    else:
        np.testing.assert_array_equal(pilot.rest(*args), np.tile([100, 1000, 400], (961, 1)))


@pytest.mark.parametrize("bad", ["clock", "fingerprint", None])
def test_archive_and_rest_are_one_exclusive_calendar(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(pilot, "HISTORY", 1)
    first = int(core.T1.timestamp() * 1e6) - 31 * 60_000_000
    grid = first + 60_000_000 * np.arange(61, dtype="<i8")
    path = tmp_path / "BTCUSDT-1m-2026-11.zip"
    rows = [f"{t},0,0,0,100,0,{t + 59999999},1000,5,0,400,0\n" for t in grid[:31]]
    if bad == "clock":
        rows.pop(-1)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.with_suffix(".csv").name, "".join(rows))
    pins = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    make_page(tmp_path, core.T1, 30)
    values = np.tile(np.array([100, 1000, 400], dtype="<f8"), (61, 1))
    if bad == "fingerprint":
        values[0, 0] += 1
    digest = hashlib.sha256(grid.tobytes() + values.tobytes()).hexdigest()
    args = (tmp_path, pins, "BTCUSDT", core.T1 + 30 * pilot.MINUTE, digest)
    if bad:
        with pytest.raises(ValueError, match="incomplete|digest"):
            pilot.history(*args)
    else:
        np.testing.assert_array_equal(pilot.history(*args), values)


@pytest.mark.parametrize("h", [1, 6])
def test_exact_training_and_calibration_maturities_across_sunday(monkeypatch, h):
    times = pd.date_range(end=T, periods=pilot.HISTORY, freq="h")
    indices = np.arange(len(times))
    x = np.zeros((len(times), 18))
    x[:, 0] = indices
    rv = (1 + (indices % 73)) / 8760
    trained = []

    def profile(inputs, y, errors):
        start = int(inputs[0, 0])
        assert len(inputs) == len(y) == 4320
        last = int(inputs[-1, 0])
        maturity = times[last + 1 + h]
        assert maturity.dayofweek == 6 and maturity.hour == 0
        assert start == last - 4319
        assert y[-1] == pytest.approx(rv[last + 2 : last + 2 + h].mean() * 8760)
        trained.append(maturity)
        return np.log(2), np.zeros(inputs.shape[1])

    monkeypatch.setattr(core, "profile_fit", profile)
    fit, point, q = pilot.refit(times, x, rv, h, core.Comparisons())
    assert fit == max(trained) == pd.Timestamp("2026-12-13T00:00Z")
    assert min(trained) == pd.Timestamp("2026-10-11T00:00Z")
    assert len(trained) == 10 * 5
    np.testing.assert_allclose(point, [1, 2, 2, 2, 2, 2])
    # One final quantile distribution per model from 1,440 elapsed, mature labels.
    outcomes = [rv[i - h + 1 : i + 1].mean() * 8760 for i in range(len(rv) - 1440, len(rv))]
    np.testing.assert_allclose(q, np.tile(np.sqrt(np.quantile(outcomes, core.PROBS)), (6, 1)))


def test_flat_history_has_known_floor_and_unchanged_cutoff(tmp_path, monkeypatch):
    bars = np.full((pilot.HISTORY * 60 + 1, 3), 1.0)
    monkeypatch.setattr(pilot, "history", lambda *args: bars)
    monkeypatch.setattr(pilot, "rest", lambda *args: bars[:61])
    event = json.loads((core.STUDY / "forward/000001.json").read_bytes())
    outcome = json.loads((core.STUDY / "forward/000003.json").read_bytes())
    for row in event["body"]["forecasts"]:
        row["state"] = "ordinary"
        for model in row["models"].values():
            model.update(variance=1e-8, quantiles=[1e-4] * 7)
    for item in outcome["body"]["results"]:
        item.update(
            variance=1e-8,
            qlike=dict.fromkeys(core.MODELS, 0.0),
            input_sha256=hashlib.sha256(np.ones(61, dtype="<f8").tobytes()).hexdigest(),
        )
    (tmp_path / "000001.json").write_text(json.dumps(event))
    (tmp_path / "000002.json").write_text(json.dumps(outcome))
    result = pilot.audit(tmp_path, tmp_path)
    assert (result["issued"], result["settled"], result["pending"]) == (8, 4, 4)
    assert result["issue_fingerprints"] == result["outcome_fingerprints"] == 4
    assert {key: value["n"] for key, value in result["comparisons"].items()} == {
        "profile_gradient": 400,
        "variance": 48,
        "quantiles": 336,
        "realised": 4,
        "qlike": 24,
    }


@pytest.mark.parametrize("field", ["fit", "state", "variance", "quantiles", "cutoff", "start"])
def test_refuse_wrong_forecast_even_when_structure_looks_valid(tmp_path, monkeypatch, field):
    body = json.loads((core.STUDY / "forward/000001.json").read_bytes())["body"]
    for item in body["forecasts"]:
        item["state"] = "ordinary"
        for model in item["models"].values():
            model.update(variance=1.0, quantiles=[1.0] * 7)
    row = body["forecasts"][0]
    if field in ("start", "cutoff"):
        body[field] = (T + 2 * core.HOUR).isoformat()
    elif field in ("state", "fit"):
        row[field] = "high" if field == "state" else T.isoformat()
    elif field == "variance":
        row["models"]["har"][field] = 1.001
    else:
        row["models"]["controls"][field][-1] = 1.001
    monkeypatch.setattr(pilot, "history", lambda *args: None)
    monkeypatch.setattr(pilot, "features", lambda *args: (None, np.zeros((721, 3)), None))
    monkeypatch.setattr(
        pilot, "refit", lambda *args: (pd.Timestamp("2026-12-13T00:00Z"), np.ones(6), np.ones((6, 7)))
    )
    reason = {"fit": "metadata", "state": "metadata", "start": "clock", "cutoff": "clock"}.get(field, field)
    with pytest.raises(ValueError, match=reason):
        pilot.check_issue(tmp_path, {}, body, T + 2 * pilot.MINUTE, core.Comparisons())


@pytest.mark.parametrize("bad", ["early", "digest", "realised", "loss", None])
def test_six_hour_outcome_uses_prior_close_and_full_horizon(tmp_path, monkeypatch, bad):
    start, end = T + core.HOUR, T + 7 * core.HOUR
    stamp = end + pilot.MINUTE
    price = np.ones(361, dtype="<f8")
    price[-1] = np.exp(0.01)
    y = 0.01**2 * 8760 / 6
    digest = hashlib.sha256(price.tobytes()).hexdigest()
    loss = dict.fromkeys(core.MODELS, 1 - np.log(2))
    outcomes = [
        {"symbol": s, "variance": y, "input_sha256": digest, "qlike": loss.copy()} for s in core.SYMBOLS
    ]
    body = {"horizon": 6, "end": end.isoformat(), "results": outcomes}
    issue = start, {(s, 6): np.full(6, y / 2) for s in core.SYMBOLS}

    def prices(cache, symbol, left, right):
        assert (left, right) == (start - pilot.MINUTE, end)
        return price[:, None]

    monkeypatch.setattr(pilot, "rest", prices)
    if bad == "early":
        stamp -= pd.Timedelta(milliseconds=1)
    elif bad == "digest":
        outcomes[-1]["input_sha256"] = "0" * 64
    elif bad == "realised":
        outcomes[-1]["variance"] += 1e-4
    elif bad == "loss":
        outcomes[-1]["qlike"]["reversal"] = 0
    args = (tmp_path, body, stamp, issue, core.Comparisons())
    if bad:
        with pytest.raises(ValueError, match="score clock" if bad == "early" else bad):
            pilot.check_score(*args)
    else:
        pilot.check_score(*args)
        assert args[-1].metrics["qlike"]["n"] == 24
