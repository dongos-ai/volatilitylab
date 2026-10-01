"""Unit tests of the API's pure parts: form validation, cache helpers, settings / ``python -m
src.api`` defaults, static frontend serving and the Pydantic models. No research run is needed."""

from __future__ import annotations

import math
import typing
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import __version__, forms
from src.api import models as M
from src.api.app import NOT_BUILT_HTML, create_app
from src.api.charts import slice_window, window_start
from src.api.glossary import GLOSSARY, canonical_term, define, plain_help
from src.api.jobs import (
    DEFAULT_MAX_CACHED_RESULTS,
    MIN_CACHED_RESULTS,
    ResultCache,
    RunRecord,
    cache_key,
    max_cached_results,
    plan_execution,
)
from src.api.scenes import landscape_positions, subsample_positions
from src.api.tables import cell, jsonable, make_table
from src.config import ResearchConfig, load_default_config
from src.settings import DEFAULT_HOST, DEFAULT_PORT, Settings, get_settings

TODAY = date(2026, 9, 29)


def form(**changes) -> M.FormInputs:
    base = forms.default_inputs(load_default_config(), "synthetic", TODAY)
    return base.model_copy(update=changes)


# ---------------------------------------------------------------------------------------
# Forms
# ---------------------------------------------------------------------------------------
def test_defaults_reproduce_the_default_configuration() -> None:
    base = load_default_config()
    inputs = forms.default_inputs(base, "market", TODAY)
    assert inputs.mode == "market" and inputs.end == TODAY.isoformat() and inputs.start == base.data.start
    config, errors, hints = forms.inputs_to_config(inputs, base, today=TODAY)
    assert errors == [] and hints == []
    assert config.config_hash() == base.with_updates(data={"end": TODAY.isoformat()}).config_hash()
    assert cache_key(config) == f"market:{config.config_hash()}"


def test_percentages_and_options_are_converted_like_the_sidebar() -> None:
    config, errors, _ = forms.inputs_to_config(form(
        ticker=" aapl ", benchmark="", target_vol_pct=12, rebalance_band_pct=3, cash_rate_pct=2.5, horizon=5,
        model="har_ridge", refit_every=63, holdout_fraction=0.25, n_states=3, tune=False,
        point_model_training="before_calibration", synthetic_seed=5, commission_bps=2.5, slippage_bps=0.0),
        today=TODAY)
    assert errors == []
    assert config.data.ticker == "AAPL" and config.data.benchmark is None and config.data.synthetic_seed == 5
    assert config.backtest.target_vol == 0.12 and config.backtest.rebalance_band == 0.03
    assert config.backtest.cash_rate_annual == 0.025 and config.backtest.commission_bps == 2.5
    assert config.horizon == 5 and config.model.model == "har_ridge" and config.model.refit_every == 63
    assert config.model.holdout_fraction == 0.25 and config.regime.n_states == 3 and config.model.tune is False
    assert config.model.point_model_training == "before_calibration"
    # config_to_inputs is the inverse (same hash)
    again, errors, _ = forms.inputs_to_config(forms.config_to_inputs(config, TODAY), today=TODAY)
    assert errors == [] and again.config_hash() == config.config_hash()


def test_every_problem_is_reported_at_once() -> None:
    config, errors, _ = forms.inputs_to_config(form(ticker="^GSPC", benchmark="$$$", start="2026-01-01",
                                                    end="2025-01-01", target_vol_pct=50, n_states=1,
                                                    refit_every=30, synthetic_seed=-1), today=TODAY)
    assert config is None
    text = "\n".join(errors)
    for part in ("'^GSPC' is not a valid ticker symbol", "Benchmark:", "must be earlier than end date",
                 "Backtest volatility target (%) must be between 5 and 30; got 50",
                 "Number of regime states must be between 2 and 8; got 1",
                 "Refit frequency (sessions) must be one of 5, 10, 21, 42, 63; got 30",
                 "Synthetic data seed must be between 0 and 1000000; got -1"):
        assert part in text, part


def test_short_range_and_future_start_use_the_validation_messages() -> None:
    _, errors, _ = forms.inputs_to_config(form(start="2026-07-01", end="2026-09-01"), today=TODAY)
    assert "covers only 62 calendar days" in errors[0] and "at least 92 are required" in errors[0]
    # a range of about three months is enough for a basic analysis, so the form accepts it
    config, errors, _ = forms.inputs_to_config(form(start="2026-06-01", end="2026-09-01"), today=TODAY)
    assert errors == [] and config is not None
    _, errors, _ = forms.inputs_to_config(form(start="2027-01-01", end="2028-01-01"), today=TODAY)
    assert "is in the future" in errors[0]


def test_ticker_hint_only_in_market_mode_and_never_a_rewrite() -> None:
    config, errors, hints = forms.inputs_to_config(form(mode="market", ticker="brk.b"), today=TODAY)
    assert errors == [] and config.data.ticker == "BRK.B"
    assert hints and "BRK-B" in hints[0] and "never substitutes" in hints[0]
    _, _, hints = forms.inputs_to_config(form(mode="synthetic", ticker="brk.b"), today=TODAY)
    assert hints == []


def test_ticker_validation_is_offline() -> None:
    ok = forms.validate_ticker(" spy ")
    assert ok.ok and ok.symbol == "SPY" and ok.known_name
    unknown = forms.validate_ticker("zzzz")
    assert unknown.ok and unknown.symbol == "ZZZZ" and unknown.known_name is None
    assert not forms.validate_ticker("spı").ok  # non-ASCII is rejected before upper-casing


def test_meta_payload_is_complete() -> None:
    meta = forms.meta_payload("market", frontend_built=True, today=TODAY)
    assert meta.app.version == __version__ and meta.frontend_built is True
    assert meta.disclaimers == [forms.DISCLAIMER_RESEARCH, forms.DISCLAIMER_EOD]
    assert meta.today == TODAY.isoformat() and meta.defaults.mode == "market"
    assert set(meta.limits) == {"target_vol_pct", "commission_bps", "slippage_bps", "rebalance_band_pct",
                                "cash_rate_pct", "min_train_size", "calibration_size", "holdout_fraction",
                                "n_states", "synthetic_seed"}
    assert {"action_run", "action_refresh", "action_retrain", "display_window"} <= set(meta.field_help)
    assert "**" not in "".join(meta.field_help.values())  # plain text, no Markdown


def test_version_matches_pyproject() -> None:
    import tomllib

    data = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == __version__
    deps = data["project"]["dependencies"]
    assert "fastapi==0.142.1" in deps and "uvicorn==0.54.0" in deps and not any("streamlit" in d for d in deps)
    assert "httpx==0.28.1" in data["project"]["optional-dependencies"]["dev"]


def test_glossary() -> None:
    for term in ("QLIKE", "Walk-forward", "Holdout", "Prediction interval", "Posterior probability", "Sharpe ratio",
                 "End-of-day data", "Volatility targeting", "Diebold-Mariano test"):
        assert GLOSSARY[term]
    assert define("qlike") == GLOSSARY["QLIKE"] and canonical_term("dm") == "Diebold-Mariano test"
    assert plain_help("MAE", lead="Lead.") == "Lead.\n\nMAE: " + GLOSSARY["MAE"]
    with pytest.raises(KeyError):
        canonical_term("not a term")


# ---------------------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------------------
def test_plan_execution_truth_table() -> None:
    assert plan_execution("run", "k", ["k"]) == (False, False)
    assert plan_execution("run", "k", []) == (True, False)
    assert plan_execution("retrain", "k", ["k"]) == (True, False)
    assert plan_execution("refresh", "k", ["k"]) == (True, True)
    with pytest.raises(ValueError):
        plan_execution("delete", "k", [])


def test_cache_key_separates_modes_and_configs() -> None:
    base = ResearchConfig()
    market = cache_key(base)
    synthetic = cache_key(base.with_updates(data={"mode": "synthetic"}))
    assert market.startswith("market:") and synthetic.startswith("synthetic:") and market != synthetic
    assert cache_key(base.with_updates(horizon=5)) != market


def fake_record(key: str, run_id: str) -> RunRecord:
    return RunRecord(key=key, result=SimpleNamespace(run_id=run_id))


def test_result_cache_is_an_lru_of_three_with_eviction_callback() -> None:
    evicted: list[str] = []
    cache = ResultCache(max_size=3, on_evict=lambda r: evicted.append(r.result.run_id))
    for i in range(3):
        cache.store(fake_record(f"k{i}", f"r{i}"))
    assert cache.keys() == ["k0", "k1", "k2"] and cache.active().key == "k2"
    cache.store(cache.get("k0"))  # reuse = most recently used
    assert cache.keys() == ["k1", "k2", "k0"] and cache.active().key == "k0"
    cache.store(fake_record("k3", "r3"))
    assert cache.keys() == ["k2", "k0", "k3"] and evicted == ["r1"]
    assert cache.by_run_id("r1") is None and cache.activate("r1") is None
    assert cache.activate("r2").key == "k2" and cache.keys() == ["k0", "k3", "k2"] and cache.active_key == "k2"
    cache.store(fake_record("k3", "r3-retrained"))  # a recomputed result replaces the old one under its key
    assert evicted == ["r1", "r3"] and cache.by_run_id("r3") is None and cache.keys() == ["k0", "k2", "k3"]


def test_store_without_activation_keeps_the_active_run() -> None:
    """Watchlist batches store results without changing the run the other views show."""
    cache = ResultCache(max_size=3)
    cache.store(fake_record("a", "ra"))
    cache.store(fake_record("b", "rb"), activate=False)
    assert cache.active_key == "a" and cache.keys() == ["a", "b"]
    cache.store(cache.get("a"), activate=False)  # reuse = most recently used, still not re-activated
    assert cache.keys() == ["b", "a"] and cache.active_key == "a"
    cache.store(fake_record("c", "rc"), activate=False)
    cache.store(fake_record("d", "rd"), activate=False)  # evicts b (LRU); a stays active
    assert cache.keys() == ["a", "c", "d"] and cache.active_key == "a"
    cache.store(fake_record("e", "re"), activate=False)  # evicts the active run: no active run any more
    assert cache.active() is None and cache.active_key is None


def test_cache_size_from_the_environment() -> None:
    assert DEFAULT_MAX_CACHED_RESULTS == 12 and MIN_CACHED_RESULTS == 3
    assert ResultCache().max_size == 12
    assert max_cached_results({}) == 12
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": ""}) == 12
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": " 20 "}) == 20
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": "3"}) == 3
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": "1"}) == 3  # at least 3
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": "-5"}) == 3
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": "100000"}) == 100  # capped
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": "twelve"}) == 12  # not an integer: default
    assert max_cached_results({"AQRT_MAX_CACHED_RESULTS": "7.5"}) == 12


def test_app_reads_the_cache_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AQRT_MAX_CACHED_RESULTS", "5")
    assert create_app(make_settings(tmp_path), dist_dir=tmp_path / "missing").state.cache.max_size == 5
    monkeypatch.delenv("AQRT_MAX_CACHED_RESULTS")
    assert create_app(make_settings(tmp_path), dist_dir=tmp_path / "missing").state.cache.max_size == 12
    assert create_app(make_settings(tmp_path), dist_dir=tmp_path / "missing", max_cached=4).state.cache.max_size == 4


def test_window_slicing() -> None:
    idx = pd.bdate_range("2020-01-01", "2024-12-31")
    s = pd.Series(np.arange(len(idx)), index=idx)
    assert window_start(idx[-1], "All") is None and slice_window(s, None) is s
    start = window_start(idx[-1], "1y")
    assert start == pd.Timestamp("2023-12-31")
    sliced = slice_window(s, start)
    assert sliced.index[0] >= start and sliced.index[-1] == idx[-1] and (sliced.values == s.loc[sliced.index].values).all()
    with pytest.raises(ValueError):
        window_start(idx[-1], "10y")


def test_scene_sampling_positions() -> None:
    assert landscape_positions(5) == [0, 2, 4] and landscape_positions(6) == [1, 3, 5] and landscape_positions(0) == []
    pos = subsample_positions(4000, 1500)
    assert len(pos) <= 1500 and pos[0] == 0 and pos[-1] == 3999 and (np.diff(pos) > 0).all()
    assert list(subsample_positions(10, 1500)) == list(range(10))


# ---------------------------------------------------------------------------------------
# Models and tables
# ---------------------------------------------------------------------------------------
def test_non_finite_numbers_become_null_and_nothing_is_rounded() -> None:
    x = 0.1234567890123456789
    table = make_table("t", [M.Column(key="a", label="A", kind="number")],
                       [{"a": np.float64(x)}, {"a": float("nan")}, {"a": np.inf}, {"a": np.int64(7)},
                        {"a": pd.Timestamp("2024-01-02")}, {"a": np.bool_(True)}, {"a": pd.NaT}])
    values = [r["a"] for r in table.rows]
    assert values == [x, None, None, 7, "2024-01-02", True, None]
    assert isinstance(values[3], int) and isinstance(values[5], bool)
    dumped = M.Table.model_validate_json(table.model_dump_json())
    assert dumped.rows[0]["a"] == x  # exact round trip through JSON
    fact = M.Fact(label="x", value="y", raw=float("nan"))
    assert fact.raw is None and M.Fact(label="x", value="y", raw=3).raw == 3
    assert cell(None) is None and jsonable({"a": [np.float64(1.5), float("inf")]}) == {"a": [1.5, None]}
    assert M.LandscapeLatest(date="d", horizon=5, point=math.nan, lower=1, upper=2, coverage=0.8,
                             trailing={"5": np.nan}).point is None


def test_models_reject_unknown_fields() -> None:
    with pytest.raises(Exception):
        M.Message(kind="info", text="x", colour="red")
    with pytest.raises(Exception):
        M.ChartRef(id="not_a_chart", title="t", alt="a")


def test_optional_contract_fields_have_defaults() -> None:
    """ExportFile.description, BacktestView.comparison_level and OverviewView.callouts (types.ts)."""
    f = M.ExportFile(name="n", label="l", filename="f.csv", media_type="text/csv", url="/u")
    assert f.description is None and M.ExportFile(**f.model_dump() | {"description": "d"}).description == "d"
    level = M.BacktestView.model_fields["comparison_level"]
    assert level.default == "info" and typing.get_args(level.annotation) == ("info", "warning")
    assert M.OverviewView.model_fields["callouts"].default_factory() == []


def test_unique_keeps_first_occurrences_in_order() -> None:
    from src.api.views import unique

    assert unique(["b", "a", "b", "c", "a"]) == ["b", "a", "c"] and unique([]) == []


def test_busy_response() -> None:
    from src.api.jobs import busy_response

    body = busy_response("job123", ["hint"])
    assert body.status == "busy" and body.job_id == "job123" and body.hints == ["hint"]
    assert body.messages[0].kind == "info" and "Nothing new was started" in body.messages[0].text
    assert "job123" not in body.messages[0].text  # the id travels in job_id, never in the plain text
    named = busy_response("job123", ticker="AAPL").messages[0].text
    assert named == ("An analysis of AAPL is still running (analyses run one at a time). Wait for it to finish, "
                     "then try again. Nothing new was started.")
    from src.api.jobs import PROVIDER_ADVICE, batch_busy_response, batch_busy_text, watchlist_busy_response

    assert batch_busy_text(1).startswith("A comparison of 1 ticker is still running")
    assert batch_busy_text(3).startswith("A comparison of 3 tickers is still running")
    assert batch_busy_text().startswith("A comparison is still running")
    batch = batch_busy_response("abc123def456", n_tickers=2)
    assert batch.job_id is None and "abc123def456" not in batch.messages[0].text
    wl = watchlist_busy_response(job_id="job123", ticker="SPY")
    assert wl.job_id == "job123" and wl.errors == [
        "An analysis of SPY is still running (analyses run one at a time). Wait for it to finish, then press "
        "Compare again. Nothing new was started."]
    assert watchlist_busy_response(batch_id="b1", n_tickers=4).errors == [batch_busy_text(4)]
    assert not any("Run research" in a for a in PROVIDER_ADVICE) and "press Analyse" in PROVIDER_ADVICE[1]


def test_plain_messages_name_no_ids_and_give_no_instructions() -> None:
    """Busy, advice, previous-run and glossary texts: plain words, current button names, no internal
    ids and nothing that reads as a trading instruction."""
    from src.api import watchlist
    from src.api.jobs import (
        PROVIDER_ADVICE,
        batch_busy_text,
        busy_text,
        describe_run,
        watchlist_busy_response,
    )
    from src.reporting.glance import find_trading_instructions

    run = SimpleNamespace(ticker="AAPL", is_synthetic=False, config=SimpleNamespace(horizon=20))
    assert describe_run(run) == "AAPL, market data, next 20 trading days"
    syn = SimpleNamespace(ticker="SPY", is_synthetic=True, config=SimpleNamespace(horizon=5))
    assert describe_run(syn) == "SPY, synthetic demo data, next 5 trading days"
    _, empty = watchlist.normalize_tickers([])
    assert empty == ["Add at least one ticker symbol, for example SPY or AAPL."]
    texts = [*PROVIDER_ADVICE, busy_text(), busy_text("SPY"), batch_busy_text(), batch_busy_text(4),
             *watchlist_busy_response(job_id="j1", ticker="QQQ").errors, describe_run(run), *empty,
             *GLOSSARY.values()]
    for text in texts:
        assert find_trading_instructions(text) == [], text
        assert "Run research" not in text and "Notes view" not in text, text
    assert GLOSSARY["Volatility targeting"].startswith(
        "A risk-sizing rule: weight in the stock = target volatility ÷ forecast volatility")
    assert GLOSSARY["Basis points"].endswith("charged on every trade, in either direction.")


def test_figure_subtitles_wrap_to_narrow_lines() -> None:
    from src.api.figures import SUBTITLE_LINE_CHARS, subtitle

    long = ("Every 2nd session of the last 504 modelling sessions (2024-09-30 to 2026-09-29), counted back from "
            "the last session so it is always included: 252 sessions shown.")
    lines = subtitle(long, None, "Short line.").split("<br>")
    assert all(len(line) <= SUBTITLE_LINE_CHARS for line in lines) and lines[-1] == "Short line."
    assert " ".join(lines[:-1]) == long  # nothing is dropped, only line breaks are added
    assert subtitle() == "" and subtitle("x" * 60) == "x" * 60  # a single long word is never split


def test_manifest_tracks_the_web_stack_not_streamlit() -> None:
    from src.reporting.manifest import TRACKED_PACKAGES, dependency_versions

    assert {"fastapi", "uvicorn", "starlette", "pydantic"} <= set(TRACKED_PACKAGES)
    assert "streamlit" not in TRACKED_PACKAGES
    versions = dependency_versions()
    for pkg in ("fastapi", "uvicorn", "starlette", "pydantic"):
        assert versions[pkg] != "not installed", pkg
    assert "streamlit" not in versions


# ---------------------------------------------------------------------------------------
# Settings and python -m src.api
# ---------------------------------------------------------------------------------------
def test_settings_default_to_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AQRT_HOST", "AQRT_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("src.settings._load_dotenv", lambda: None)
    s = get_settings()
    assert (s.host, s.port) == ("127.0.0.1", 8000) == (DEFAULT_HOST, DEFAULT_PORT)
    monkeypatch.setenv("AQRT_HOST", "0.0.0.0")
    monkeypatch.setenv("AQRT_PORT", "8091")
    s = get_settings()
    assert (s.host, s.port) == ("0.0.0.0", 8091)
    for bad in ("abc", "0", "70000"):
        monkeypatch.setenv("AQRT_PORT", bad)
        assert get_settings().port == 8000
    assert Settings(cache_dir=Path("c"), artifact_dir=Path("a"), default_mode="market").host == "127.0.0.1"


def test_main_binds_to_localhost_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import uvicorn

    from src.api import __main__ as entry

    for name in ("AQRT_HOST", "AQRT_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("src.settings._load_dotenv", lambda: None)
    monkeypatch.setenv("AQRT_ARTIFACT_DIR", str(tmp_path / "a"))
    monkeypatch.setenv("AQRT_CACHE_DIR", str(tmp_path / "c"))
    args = entry.parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 8000)
    args = entry.parse_args(["--host", "::1", "--port", "8123"])
    assert (args.host, args.port) == ("::1", 8123)
    with pytest.raises(SystemExit):
        entry.parse_args(["--port", "0"])
    seen: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw, app=app))
    assert entry.main([]) == 0
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8000
    assert seen["app"].state.settings.host == "127.0.0.1"


# ---------------------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------------------
def make_settings(tmp_path: Path) -> Settings:
    return Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="market")


def test_spa_is_served_from_dist_with_fallback_and_cache_headers(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>AQRT</title><div id=root></div>", encoding="utf-8")
    (dist / "assets" / "index-abc123.js").write_text("console.log('aqrt');", encoding="utf-8")
    (dist / "assets" / "index-abc123.css").write_text("body{}", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    c = TestClient(create_app(make_settings(tmp_path), dist_dir=dist))

    for url in ("/", "/forecasts", "/runs/abc/regimes", "/index.html"):
        resp = c.get(url)
        assert resp.status_code == 200 and "<div id=root>" in resp.text, url
        assert resp.headers["content-type"].startswith("text/html") and resp.headers["cache-control"] == "no-cache"
    js = c.get("/assets/index-abc123.js")
    assert js.status_code == 200 and js.text == "console.log('aqrt');"
    assert js.headers["content-type"].startswith("text/javascript")
    assert js.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert c.get("/assets/index-abc123.css").headers["content-type"].startswith("text/css")
    svg = c.get("/favicon.svg")
    assert svg.headers["content-type"].startswith("image/svg+xml") and svg.headers["cache-control"] == "no-cache"
    for url in ("/assets/missing.js", "/../secret.txt", "/assets/..%2F..%2Fsecret.txt"):
        resp = c.get(url)
        assert resp.status_code == 404 and "do not serve" not in resp.text, url
    api_404 = c.get("/api/does-not-exist")
    assert api_404.status_code == 404 and api_404.json()["status"] == 404
    assert c.get("/api/health").json()["frontend_built"] is True
    assert c.get("/api/meta").json()["frontend_built"] is True


def test_not_built_page_when_dist_is_missing(tmp_path: Path) -> None:
    c = TestClient(create_app(make_settings(tmp_path), dist_dir=tmp_path / "missing"))
    resp = c.get("/")
    assert resp.status_code == 200 and resp.text == NOT_BUILT_HTML
    assert "npm --prefix web ci" in resp.text and "npm --prefix web run build" in resp.text
    assert "Not investment advice" in resp.text
    assert c.get("/some/route").text == NOT_BUILT_HTML
    missing = c.get("/assets/index.js")
    assert missing.status_code == 404 and missing.json()["error"]["kind"] == "error"
    health = c.get("/api/health").json()
    assert health == {"status": "ok", "version": __version__, "frontend_built": False}
    assert c.get("/api/runs").json()["cached"] == []


def test_openapi_documents_the_api(tmp_path: Path) -> None:
    spec = TestClient(create_app(make_settings(tmp_path), dist_dir=tmp_path / "missing")).get("/openapi.json").json()
    paths = set(spec["paths"])
    for path in ("/api/health", "/api/meta", "/api/tickers/validate", "/api/runs", "/api/runs/{run_id}",
                 "/api/jobs/{job_id}", "/api/jobs/{job_id}/events", "/api/runs/{run_id}/overview",
                 "/api/runs/{run_id}/forecasts", "/api/runs/{run_id}/regimes", "/api/runs/{run_id}/importance",
                 "/api/runs/{run_id}/backtest", "/api/runs/{run_id}/backtest/trades", "/api/runs/{run_id}/notes",
                 "/api/runs/{run_id}/charts/{chart_id}", "/api/runs/{run_id}/scenes/{scene_id}",
                 "/api/runs/{run_id}/exports/{name}", "/api/runs/{run_id}/glance", "/api/watchlist",
                 "/api/watchlist/{batch_id}", "/api/watchlist/{batch_id}/events", "/api/tickers/search"):
        assert path in paths, path
    assert "/{full_path}" not in paths


# ---------------------------------------------------------------------------------------
# Analysis tiers (pure helpers of src/api/tiers.py)
# ---------------------------------------------------------------------------------------
def tier_result(tier: str = "full", *, forecasts=None, regimes=None, backtest=None, importance=None, notes=(),
                warnings=(), rows: int = 30, tier_info=None, basic=None) -> SimpleNamespace:
    idx = pd.bdate_range("2025-01-02", periods=rows, name="date")
    feats = pd.DataFrame({f"rv_{w}": np.linspace(0.1, 0.2, rows) for w in (5, 10, 20, 60)}, index=idx)
    info = tier_info if tier_info is not None else {
        "tier": tier, "label": {"full": "Full analysis", "short": "Short-history analysis",
                                "basic": "Basic analysis"}[tier],
        "sessions": 331, "first_session": "2025-06-05", "explanation": "Why this tier.",
        "requirements": {"full": 1300, "short": 558, "basic": 63}}
    return SimpleNamespace(tier=tier, tier_info=info, forecasts=forecasts if forecasts is not None else {20: object()},
                           regimes=regimes, backtest=backtest, importance=importance, notes=list(notes),
                           warnings=list(warnings), features=feats, prices=feats, ticker="XYZ", basic=basic,
                           config=load_default_config(), effective_config=None)


def test_tier_components_views_and_horizons() -> None:
    from src.api import tiers

    full = tier_result("full", regimes=object(), backtest=object(), importance=object())
    assert tiers.components(full) == {"model", "regimes", "backtest", "importance", "landscape"}
    assert tiers.available_views(full) == list(tiers.RUN_VIEWS) and tiers.computed_horizons(full) == [20]
    short = tier_result("short")
    assert tiers.available_views(short) == ["overview", "forecasts", "importance", "notes"]
    basic = tier_result("basic", forecasts={}, basic=SimpleNamespace(typical_moves={20: 0.1, 5: 0.05}))
    assert tiers.available_views(basic) == ["overview", "notes"] and not tiers.has_model(basic)
    assert tiers.computed_horizons(basic) == [5, 20]
    assert tiers.computed_horizons(tier_result("basic", forecasts={})) == [int(load_default_config().horizon)]
    assert tiers.model_label(basic) == tiers.BASIC_MODEL_LABEL
    assert tiers.tier_of(SimpleNamespace(tier="weird")) == "full" and tiers.tier_of(SimpleNamespace()) == "full"
    few = tier_result("basic", forecasts={}, rows=tiers.MIN_LANDSCAPE_ROWS - 1)
    assert "landscape" not in tiers.components(few) and tiers.landscape_rows(few) == tiers.MIN_LANDSCAPE_ROWS - 1
    assert "at least 20 sessions" in tiers.scene_unavailable(few, "volatility_landscape")
    assert tiers.scene_unavailable(full, "volatility_landscape") is None
    assert tiers.chart_unavailable(full, "price") is None and tiers.chart_unavailable(few, "price") is None


def test_tier_reasons_are_plain_and_specific() -> None:
    from src.api import tiers
    from src.reporting.glance import find_trading_instructions

    basic = tier_result("basic", forecasts={})
    texts = {need: tiers.missing_reason(basic, need) for need in ("model", "regimes", "importance", "backtest")}
    assert texts["model"].startswith("Model forecasts and their test results are not available in a basic analysis")
    assert texts["regimes"].startswith("Market regimes are not available in a basic analysis")
    assert texts["backtest"].startswith("The backtest is not available in a basic analysis")
    for text in texts.values():
        assert "558" in text and "XYZ has 331 usable daily sessions since 2025-06-05" in text
        assert find_trading_instructions(text) == []
    assert tiers.view_unavailable(basic, "importance").startswith("Feature importance is not available")
    note = "Market regimes are not included: too few sessions with complete regime inputs."
    warning = "Backtest not available in this short-history analysis: too few forecasts"
    short = tier_result("short", notes=[note], warnings=[warning])
    assert tiers.view_unavailable(short, "regimes") == note
    assert tiers.view_unavailable(short, "backtest") == warning + "."
    assert tiers.view_unavailable(short, "forecasts") is None
    bare = tier_result("short")
    assert "could not be fitted" in tiers.view_unavailable(bare, "regimes")
    assert "too few out-of-sample forecasts" in tiers.view_unavailable(bare, "backtest")
    assert tiers.explanation_extra(short) == ["Why this tier."]
    rebuilt = tiers.tier_info(tier_result("full", tier_info={}))
    assert rebuilt.tier == "full" and rebuilt.requirements.basic == 63 and rebuilt.sessions == 30
