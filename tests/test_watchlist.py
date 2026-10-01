"""Watchlist / compare API (``/api/watchlist``): one REAL synthetic batch, then batches driven by a
counting stub pipeline (fast) for failures, cache reuse, the busy rule shared with single research
runs, SSE, progress, limits and validation. Every finished row must carry exactly the numbers of
``GET /api/runs/{run_id}/glance`` for its run."""

from __future__ import annotations

import copy
import dataclasses
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import forms
from src.api import models as M
from src.api.app import create_app
from src.api.jobs import cache_key, run_inline
from src.data.errors import DataProviderError, TickerNotFoundError
from src.settings import Settings

TIMEOUT_S = 300
ROW_GLANCE_FIELDS: dict[str, tuple[str, str]] = {
    "last_close": ("expected_move", "price_basis"),
    "trailing_vol_20": ("outlook", "trailing_vol_20"),
    "forecast_vol": ("outlook", "forecast_vol"),
    "lower": ("outlook", "lower"),
    "upper": ("outlook", "upper"),
    "vol_level": ("outlook", "level"),
    "forecast_percentile": ("outlook", "forecast_percentile"),
    "expected_move_pct": ("expected_move", "sigma_pct"),
    "regime_display": ("regime", "display"),
    "regime_probability": ("regime", "probability"),
    "evidence_grade": ("evidence", "grade"),
    "evidence_label": ("evidence", "label"),
}


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def template(client: TestClient, **changes) -> dict:
    inputs = client.get("/api/meta").json()["defaults"]
    inputs.update({"mode": "synthetic", "horizon": 20})
    inputs.update(changes)
    return inputs


def compare(client: TestClient, tickers: list, inputs: dict):
    return client.post("/api/watchlist", json={"tickers": tickers, "inputs": inputs})


def wait_for_batch(client: TestClient, batch_id: str, timeout: float = TIMEOUT_S) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        resp = client.get(f"/api/watchlist/{batch_id}")
        assert resp.status_code == 200, resp.text
        batch = resp.json()
        if batch["status"] in ("done", "failed"):
            return M.WatchlistBatch.model_validate(batch).model_dump()
        assert time.monotonic() < deadline, f"batch {batch_id} did not finish: {batch}"
        time.sleep(0.1)


def assert_row_matches_glance(client: TestClient, row: dict, horizon: int) -> None:
    resp = client.get(f"/api/runs/{row['run_id']}/glance", params={"horizon": horizon})
    assert resp.status_code == 200, resp.text
    glance = M.GlanceView.model_validate(resp.json()).model_dump()
    for key, (section, name) in ROW_GLANCE_FIELDS.items():
        assert row[key] == glance[section][name], key
    assert row["is_synthetic"] == glance["is_synthetic"] and row["last_session"] == glance["last_session"]
    assert (row["tier"], row["currency"]) == (glance["tier"], glance["currency"])


def parse_sse(text: str) -> list[dict]:
    return [json.loads(line[len("data: "):]) for line in text.splitlines() if line.startswith("data: ")]


class StubPipeline:
    """Replaces ``src.pipeline.run_research``: records every call, then returns a copy of a real
    result carrying the submitted configuration and ticker (or runs ``behaviour`` instead)."""

    def __init__(self, base, behaviour=None) -> None:
        self.base = base
        self.behaviour = behaviour
        self.calls: list[dict] = []

    def __call__(self, config, *args, **kwargs):
        self.calls.append({"config": config, **kwargs})
        if self.behaviour is not None:
            return self.behaviour(config, **kwargs)
        return self.clone(config)

    def clone(self, config):
        out = copy.copy(self.base)
        out.config = config
        out.data_meta = dataclasses.replace(self.base.data_meta, ticker=config.data.ticker)
        out.run_id = f"{self.base.run_id}-{config.data.ticker}-stub{len(self.calls)}"
        out.manifest = {**self.base.manifest, "run_id": out.run_id, "config_hash": config.config_hash()}
        return out

    @property
    def tickers(self) -> list[str]:
        return [c["config"].data.ticker for c in self.calls]


def stub_app(base, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, behaviour=None, inline: bool = True):
    from src import pipeline as pipeline_module

    stub = StubPipeline(base, behaviour)
    monkeypatch.setattr(pipeline_module, "run_research", stub)
    settings = Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="synthetic")
    app = create_app(settings, job_runner=run_inline if inline else None, dist_dir=tmp_path / "no_dist")
    return app, TestClient(app), stub


def failing_for(tickers: dict[str, Exception], holder: dict):
    def behaviour(config, **kwargs):
        exc = tickers.get(config.data.ticker)
        if exc is not None:
            raise exc
        return holder["stub"].clone(config)

    return behaviour


def blocking_on(ticker: str | None, release: threading.Event, started: threading.Event, holder: dict):
    """Behaviour that reports progress 0.5 and waits for ``release`` (only for ``ticker`` when given)."""

    def slow(config, progress=None, **kwargs):
        if ticker is None or config.data.ticker == ticker:
            if progress is not None:
                progress(0.5, "halfway there")
            started.set()
            assert release.wait(30)
        return holder["stub"].clone(config)

    return slow


# ---------------------------------------------------------------------------------------
# One real synthetic batch
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_batch(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("aqrt_watchlist")
    settings = Settings(cache_dir=root / "cache", artifact_dir=root / "artifacts", default_mode="synthetic")
    app = create_app(settings, dist_dir=root / "no_dist")  # the real single-worker runner
    client = TestClient(app)
    inputs = template(client)
    resp = compare(client, ["qqq"], inputs)
    assert resp.status_code == 202, resp.text
    body = M.WatchlistResponse.model_validate(resp.json())
    assert body.status == "queued" and body.batch_id and body.job_id is None
    batch = wait_for_batch(client, body.batch_id)
    record = app.state.cache.by_run_id(batch["rows"][0]["run_id"])
    assert record is not None
    return SimpleNamespace(app=app, client=client, inputs=inputs, batch=batch, record=record, result=record.result)


def test_real_synthetic_batch(real_batch) -> None:
    c, batch = real_batch.client, real_batch.batch
    assert batch["status"] == "done" and batch["progress"] == 1.0 and batch["horizon"] == 20
    assert batch["mode"] == "synthetic" and batch["finished_at"] and batch["message"] == "Compared 1 ticker: 1 done."
    [row] = batch["rows"]
    assert row["ticker"] == "QQQ" and row["status"] == "done" and row["error"] is None and row["is_synthetic"]
    assert_row_matches_glance(c, row, 20)
    result = real_batch.result
    latest = result.forecasts[20].latest
    assert (row["forecast_vol"], row["lower"], row["upper"]) == (latest.point, latest.lower, latest.upper)
    assert row["last_close"] == float(result.prices["raw_close"].iloc[-1])
    assert (row["tier"], row["currency"]) == ("full", None)  # a full analysis of simulated prices (no currency)
    # The configuration is the template with the row's ticker (same validation as POST /api/runs).
    config, errors, _ = forms.inputs_to_config(M.FormInputs.model_validate({**real_batch.inputs, "ticker": "QQQ"}))
    assert errors == [] and real_batch.record.key == cache_key(config)
    # Stored and recorded like a single run, but NOT made the active run.
    index = c.get("/api/runs").json()
    assert index["active_run_id"] is None and [r["run_id"] for r in index["cached"]] == [row["run_id"]]
    assert row["run_id"] in [r["run_id"] for r in index["history"]["rows"]]
    header = c.get(f"/api/runs/{row['run_id']}").json()  # opening the row activates it
    text = header["messages"][0]["text"]
    assert text.startswith("QQQ analysis finished") and text.endswith(
        f"(run {row['run_id']}) as part of a comparison of 1 ticker.")
    assert batch["batch_id"] not in text
    assert c.get("/api/runs").json()["active_run_id"] == row["run_id"]
    assert real_batch.app.state.jobs.jobs() == []  # batches create no research jobs
    listing = M.WatchlistIndex.model_validate(c.get("/api/watchlist").json())
    assert listing.active is None and [b.batch_id for b in listing.recent] == [batch["batch_id"]]


# ---------------------------------------------------------------------------------------
# Stub pipeline: failures, reuse, busy rule, SSE, progress, limits, validation
# ---------------------------------------------------------------------------------------
def test_a_failing_ticker_becomes_a_failed_row_and_the_batch_continues(real_batch, tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    holder: dict = {}
    fail = failing_for({"ZZZZ": TickerNotFoundError("The provider returned no data for ZZZZ (test).")}, holder)
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch, behaviour=fail)
    holder["stub"] = stub
    resp = compare(c, ["spy", "zzzz", "QQQ"], template(c))
    assert resp.status_code == 202, resp.text
    batch = wait_for_batch(c, resp.json()["batch_id"])
    assert stub.tickers == ["SPY", "ZZZZ", "QQQ"]  # one at a time, in order
    assert batch["status"] == "done" and batch["progress"] == 1.0
    assert batch["message"] == "Compared 3 tickers: 2 done, 1 failed."
    spy, zzzz, qqq = batch["rows"]
    assert [r["status"] for r in batch["rows"]] == ["done", "failed", "done"]
    assert zzzz["run_id"] is None and zzzz["forecast_vol"] is None and zzzz["is_synthetic"]
    assert zzzz["tier"] is None and zzzz["currency"] is None  # a failed row has no analysis
    assert zzzz["error"] == ("No data for this ticker: The provider returned no data for ZZZZ (test). Check the symbol. "
                             "VolatilityLab never substitutes a different ticker.")
    for row in (spy, qqq):
        assert row["error"] is None and row["run_id"]
        assert_row_matches_glance(c, row, 20)
    assert spy["run_id"] != qqq["run_id"]


def test_a_batch_where_every_ticker_fails_is_failed(real_batch, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    holder: dict = {}
    fail = failing_for({"AAPL": DataProviderError("Yahoo Finance could not be reached (test)."),
                        "BRK.B": TickerNotFoundError("No data for BRK.B (test).")}, holder)
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch, behaviour=fail)
    holder["stub"] = stub
    batch = wait_for_batch(c, compare(c, ["brk.b", "AAPL"], template(c, mode="market")).json()["batch_id"])
    assert stub.tickers == ["BRK.B", "AAPL"] and batch["status"] == "failed"
    assert batch["message"] == "Compared 2 tickers: 0 done, 2 failed." and batch["mode"] == "market"
    brk, aapl = batch["rows"]
    assert not brk["is_synthetic"] and "Try again in a few minutes" in aapl["error"]
    assert aapl["error"].startswith("The market-data provider failed: Yahoo Finance could not be reached (test).")
    # BRK.B is never rewritten; the Yahoo spelling is only a hint in the row's reason.
    assert "did you mean BRK-B?" in brk["error"]


def test_cached_identical_configurations_are_reused(real_batch, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch)
    single = c.post("/api/runs", json={"inputs": template(c, ticker="IWM"), "action": "run"})
    assert single.status_code == 202
    active = c.get("/api/runs").json()["active_run_id"]
    assert active and len(stub.calls) == 1

    first = wait_for_batch(c, compare(c, ["SPY", "IWM", "QQQ"], template(c)).json()["batch_id"])
    assert stub.tickers == ["IWM", "SPY", "QQQ"]  # IWM reused from the single run: no new call for it
    assert first["rows"][1]["run_id"] == active
    assert c.get("/api/runs").json()["active_run_id"] == active  # a comparison never changes the active run

    calls = len(stub.calls)
    again = wait_for_batch(c, compare(c, ["QQQ", "SPY"], template(c)).json()["batch_id"])
    assert len(stub.calls) == calls  # nothing recomputed
    assert [r["run_id"] for r in again["rows"]] == [first["rows"][2]["run_id"], first["rows"][0]["run_id"]]
    assert again["rows"] == [first["rows"][2], first["rows"][0]]  # identical rows, identical numbers

    # A single run of a configuration computed by a batch is served from the cache too.
    cached = c.post("/api/runs", json={"inputs": template(c, ticker="QQQ"), "action": "run"})
    assert cached.status_code == 200 and cached.json()["run_id"] == first["rows"][2]["run_id"]
    assert len(stub.calls) == calls
    # Different settings are a different configuration: computed again.
    other = wait_for_batch(c, compare(c, ["SPY"], template(c, synthetic_seed=99)).json()["batch_id"])
    assert len(stub.calls) == calls + 1 and other["rows"][0]["run_id"] != first["rows"][0]["run_id"]


def test_batches_and_single_runs_exclude_each_other(real_batch, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    release, started, holder = threading.Event(), threading.Event(), {}
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch,
                            behaviour=blocking_on(None, release, started, holder), inline=False)
    holder["stub"] = stub
    try:
        # 1. A single research job is running: a comparison is refused with the job id.
        job_id = c.post("/api/runs", json={"inputs": template(c), "action": "run"}).json()["job_id"]
        assert started.wait(10)
        busy = compare(c, ["SPY", "QQQ"], template(c))
        assert busy.status_code == 409
        body = M.WatchlistResponse.model_validate(busy.json())
        assert body.status == "busy" and body.job_id == job_id and body.batch_id is None
        ticker = template(c)["ticker"]
        assert body.errors == [f"An analysis of {ticker} is still running (analyses run one at a time). Wait for "
                               "it to finish, then press Compare again. Nothing new was started."]
        assert job_id not in body.errors[0]
        release.set()
        deadline = time.monotonic() + 30
        while c.get(f"/api/jobs/{job_id}").json()["status"] != "succeeded":
            assert time.monotonic() < deadline
            time.sleep(0.05)

        # 2. A batch is running: single runs and other comparisons are refused with the batch id.
        release.clear()
        started.clear()
        batch_id = compare(c, ["AAA", "BBB"], template(c, synthetic_seed=3)).json()["batch_id"]
        assert started.wait(10)
        run = c.post("/api/runs", json={"inputs": template(c, synthetic_seed=4), "action": "run"})
        assert run.status_code == 409
        run_body = M.RunResponse.model_validate(run.json())
        assert run_body.status == "busy" and run_body.job_id is None
        assert run_body.messages[0].text == ("A comparison of 2 tickers is still running (analyses run one at a "
                                             "time). Wait for it to finish, then try again. Nothing new was started.")
        assert batch_id not in run_body.messages[0].text  # plain words, no internal id
        for action in ("retrain", "refresh"):
            assert c.post("/api/runs", json={"inputs": template(c), "action": action}).status_code == 409
        again = compare(c, ["CCC"], template(c))
        assert again.status_code == 409 and again.json()["batch_id"] == batch_id and again.json()["job_id"] is None
        assert again.json()["errors"] == [run_body.messages[0].text]
        listing = M.WatchlistIndex.model_validate(c.get("/api/watchlist").json())
        assert listing.active is not None and listing.active.batch_id == batch_id
        assert listing.active.status == "running"
        assert len(stub.calls) == 2  # the job and the first row; nothing else started
    finally:
        release.set()
    batch = wait_for_batch(c, batch_id)
    assert batch["status"] == "done" and [r["status"] for r in batch["rows"]] == ["done", "done"]
    after = c.post("/api/runs", json={"inputs": template(c, synthetic_seed=4), "action": "run"})
    assert after.status_code == 202  # free again
    deadline = time.monotonic() + 30
    while c.get(f"/api/jobs/{after.json()['job_id']}").json()["status"] not in ("succeeded", "failed"):
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_progress_is_rows_done_plus_the_current_fraction(real_batch, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    release, started, holder = threading.Event(), threading.Event(), {}
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch,
                            behaviour=blocking_on("BBB", release, started, holder), inline=False)
    holder["stub"] = stub
    try:
        batch_id = compare(c, ["AAA", "BBB", "CCC", "DDD"], template(c)).json()["batch_id"]
        assert started.wait(10)
        batch = M.WatchlistBatch.model_validate(c.get(f"/api/watchlist/{batch_id}").json())
        assert batch.status == "running"
        assert batch.progress == pytest.approx((1 + 0.5) / 4)
        assert [r.status for r in batch.rows] == ["done", "running", "pending", "pending"]
        assert batch.message == "BBB (2 of 4): halfway there"
        assert batch.rows[2].forecast_vol is None and batch.rows[2].run_id is None
    finally:
        release.set()
    assert wait_for_batch(c, batch_id)["progress"] == 1.0


def test_batch_events_stream_until_the_batch_finishes(real_batch, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    release, started, holder = threading.Event(), threading.Event(), {}
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch,
                            behaviour=blocking_on("BBB", release, started, holder), inline=False)
    holder["stub"] = stub
    batch_id = compare(c, ["AAA", "BBB"], template(c)).json()["batch_id"]
    assert started.wait(10)
    timer = threading.Timer(0.8, release.set)
    timer.start()
    try:
        resp = c.get(f"/api/watchlist/{batch_id}/events")  # returns once the stream has ended
    finally:
        release.set()
        timer.cancel()
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    events = parse_sse(resp.text)
    assert len(events) >= 2
    for e in events:
        M.WatchlistBatch.model_validate(e)
    assert any(e["message"] == "BBB (2 of 2): halfway there" and e["progress"] == 0.75 for e in events)
    progress = [e["progress"] for e in events]
    assert progress == sorted(progress)
    assert events[-1]["status"] == "done" and all(r["status"] == "done" for r in events[-1]["rows"])
    finished = parse_sse(c.get(f"/api/watchlist/{batch_id}/events").text)
    assert len(finished) == 1 and finished[0]["status"] == "done"


@pytest.mark.parametrize("tickers, inputs_changes, expected", [
    ([], {}, "Add at least one ticker symbol, for example SPY or AAPL."),
    (["", "   "], {}, "Add at least one ticker symbol, for example SPY or AAPL."),
    (["SPY", "^GSPC"], {}, "Ticker 2: '^GSPC' is not a valid ticker symbol"),
    (["SPY", "spı"], {}, "Ticker 2: 'spı' is not a valid ticker symbol"),  # never upper-cased into another symbol
    ([f"T{i}" for i in range(11)], {}, "Compare at most 10 tickers at a time; got 11 different symbols."),
    (["SPY"] * 101, {}, "Compare at most 10 tickers at a time; the list has 101 entries."),
    (["SPY", "QQQ"], {"target_vol_pct": 50}, "Backtest volatility target (%) must be between 5 and 30"),
    (["SPY"], {"start": "2024-06-01", "end": "2024-01-01"}, "must be earlier than end date"),
])
def test_invalid_requests_return_422_and_run_nothing(real_batch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     tickers, inputs_changes, expected) -> None:
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch)
    resp = compare(c, tickers, template(c, **inputs_changes))
    assert resp.status_code == 422, resp.text
    body = M.WatchlistResponse.model_validate(resp.json())
    assert body.status == "invalid" and body.batch_id is None
    assert any(expected in e for e in body.errors), body.errors
    assert len(body.errors) == len(set(body.errors))  # a template error is reported once, not per ticker
    assert stub.calls == [] and c.get("/api/watchlist").json() == {"active": None, "recent": []}


def test_malformed_requests_return_422(real_batch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch)
    inputs = template(c)
    cases = [
        ({"inputs": inputs}, "Tickers: this field is required."),
        ({"tickers": "SPY", "inputs": inputs}, "Tickers:"),
        ({"tickers": ["SPY", 5], "inputs": inputs}, "Tickers (entry 2):"),
        ({"tickers": ["SPY"]}, "Inputs: this field is required."),
        ({"tickers": ["SPY"], "inputs": "SPY"}, "Inputs:"),
        ({"tickers": ["SPY"], "inputs": {**inputs, "horizon": 7}}, "Forecast horizon"),
        ({"tickers": ["SPY"], "inputs": inputs, "extra": 1}, "Extra"),
        (None, "required"),
    ]
    for payload, expected in cases:
        resp = c.post("/api/watchlist", json=payload)
        assert resp.status_code == 422, (payload, resp.text)
        body = resp.json()
        assert body["status"] == "invalid" and any(expected in e for e in body["errors"]), (payload, body)
    resp = c.post("/api/watchlist", content=b"{not json", headers={"content-type": "application/json"})
    assert resp.status_code == 422 and resp.json()["status"] == "invalid"
    assert resp.json()["errors"] == ["The request body is not valid JSON."]
    assert stub.calls == []


def test_tickers_are_normalised_deduplicated_and_limited_to_ten(real_batch, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AQRT_MAX_CACHED_RESULTS", raising=False)
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch)
    raw = [" spy ", "SPY", "brk.b", "", "qqq", "Spy"] + [f"t{i}" for i in range(7)]  # 10 different symbols
    batch = wait_for_batch(c, compare(c, raw, template(c)).json()["batch_id"])
    expected = ["SPY", "BRK.B", "QQQ"] + [f"T{i}" for i in range(7)]
    assert [r["ticker"] for r in batch["rows"]] == expected and stub.tickers == expected
    assert len(batch["rows"]) == 10 and batch["status"] == "done"
    for row in batch["rows"][:2]:
        assert_row_matches_glance(c, row, 20)
    # 10 results were computed in this app: all still open with the default cache of 12.
    assert app.state.cache.max_size == 12 and all(c.get(f"/api/runs/{r['run_id']}/glance").status_code == 200
                                                  for r in batch["rows"])


def test_the_last_ten_batches_are_kept(real_batch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, c, stub = stub_app(real_batch.result, tmp_path, monkeypatch)
    ids = [wait_for_batch(c, compare(c, ["SPY"], template(c)).json()["batch_id"])["batch_id"] for _ in range(12)]
    assert len(stub.calls) == 1  # every later batch reused the stored result
    listing = M.WatchlistIndex.model_validate(c.get("/api/watchlist").json())
    assert listing.active is None and [b.batch_id for b in listing.recent] == list(reversed(ids[2:]))
    for old in ids[:2]:
        resp = c.get(f"/api/watchlist/{old}")
        assert resp.status_code == 404 and resp.json()["error"]["title"] == "Comparison not found"
    assert c.get("/api/watchlist/nope/events").status_code == 404
