"""Analysis tiers through the HTTP API: full, short-history and basic analyses side by side.

Real pipeline runs (no stubs) through the job API:

* synthetic data of three lengths (about 12.7 years -> full, 3.3 years -> short, 1.25 years ->
  basic): the run header's tier and ``available_views``, every available view validating
  against its model, unavailable views, charts, scenes and exports answering 404 with the plain
  tier reason (kind "info", the tier explanation in ``error.extra``), the glance of each tier and
  the exports each tier has;
* "market" data from a fake provider whose listings start on different dates and report
  different currencies (USD, GBp, JPY): currency, exchange and instrument type reach the status
  strip, the glance and the compare rows, and one compare batch mixes a full, a short and a
  basic analysis with a listing that is too new to analyse (a failed row with a plain reason).

A short-history analysis without regimes or backtest is a copy of the real short run with those
components removed (as the pipeline leaves them when they cannot be computed).
"""

from __future__ import annotations

import copy
import io
import re
import zipfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import downloads, tiers
from src.api import models as M
from src.api.app import create_app
from src.api.jobs import RunRecord, cache_key, run_inline
from src.data.errors import TickerNotFoundError
from src.data.providers import MarketDataProvider, empty_provider_metadata
from src.data.synthetic import generate_synthetic_ohlcv
from src.pipeline import run_research
from src.reporting import exports
from src.reporting.glance import find_trading_instructions
from src.settings import PROJECT_ROOT, Settings
from tests.test_api import is_display_text, text_leaves

SYNTHETIC_RANGES: dict[str, tuple[str, str]] = {
    "full": ("2014-01-01", "2026-09-01"),
    "short": ("2023-06-01", "2026-09-01"),
    "basic": ("2025-06-01", "2026-09-01"),
}
VIEW_MODELS: dict[str, type] = {
    "overview": M.OverviewView, "forecasts": M.ForecastsView, "regimes": M.RegimesView,
    "importance": M.ImportanceView, "backtest": M.BacktestView, "notes": M.NotesView,
}
MODEL_CHARTS = ("recent_forecast", "forecast", "fold_metric", "per_year", "rolling_coverage", "forecast_scatter")
REGIME_CHARTS = ("regime_price", "regime_probability", "regime_current_probabilities", "regime_profile",
                 "regime_scatter")
BACKTEST_CHARTS = ("equity", "drawdown", "exposure", "rolling_vol", "annual_returns", "cost_sensitivity")
IMPORTANCE_CHARTS = ("importance_features", "importance_groups")


# ---------------------------------------------------------------------------------------
# A "market" provider with listings of different ages and currencies (no network)
# ---------------------------------------------------------------------------------------
class FakeListingProvider(MarketDataProvider):
    """Deterministic simulated bars for a few fake listings, reported as market data with metadata."""

    name = "fakelistings"
    is_synthetic = False
    reports_metadata = True
    adjustment = "Test adjustment convention (fake listings)."
    LISTINGS: dict[str, tuple[date, dict[str, str]]] = {
        "OLDCO": (date(2012, 1, 3), {"currency": "USD", "exchange": "NasdaqGS", "instrument_type": "EQUITY",
                                     "exchange_timezone": "America/New_York"}),
        "MIDCO.L": (date(2023, 6, 1), {"currency": "GBp", "exchange": "LSE", "instrument_type": "EQUITY",
                                       "exchange_timezone": "Europe/London"}),
        "NEWCO.T": (date(2025, 6, 2), {"currency": "JPY", "exchange": "Tokyo", "instrument_type": "ETF",
                                       "exchange_timezone": "Asia/Tokyo"}),
        "TINY": (date(2026, 7, 20), {"currency": "EUR", "exchange": "XETRA", "instrument_type": "EQUITY",
                                     "exchange_timezone": "Europe/Berlin"}),
        "SPY": (date(2005, 1, 3), {"currency": "USD", "exchange": "NYSEArca", "instrument_type": "ETF",
                                   "exchange_timezone": "America/New_York"}),
    }

    def version(self) -> str:
        return "fakelistings 1.0"

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        if ticker not in self.LISTINGS:
            raise TickerNotFoundError(f"No data for {ticker}.")
        listed, meta = self.LISTINGS[ticker]
        frame = generate_synthetic_ohlcv(ticker, max(start, listed), end, 11)
        frame.attrs["notes"] = []
        frame.attrs["provider_metadata"] = {**empty_provider_metadata(), **meta}
        return frame


def pipeline(config, **kwargs):
    provider = FakeListingProvider() if config.data.mode == "market" else None
    return run_research(config, provider=provider, **kwargs)


def submit(client: TestClient, inputs: dict) -> dict:
    resp = client.post("/api/runs", json={"inputs": inputs, "action": "run"})
    assert resp.status_code in (200, 202), resp.text
    body = resp.json()
    if body["status"] == "cached":
        return {"status": "succeeded", "run_id": body["run_id"], "messages": body["messages"]}
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["status"] in ("succeeded", "failed"), job
    return job


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("aqrt_tiers")
    settings = Settings(cache_dir=root / "cache", artifact_dir=root / "artifacts", default_mode="synthetic")
    app = create_app(settings, job_runner=run_inline, pipeline_fn=pipeline, dist_dir=root / "no_dist")
    client = TestClient(app)
    defaults = client.get("/api/meta").json()["defaults"]
    runs: dict[str, SimpleNamespace] = {}
    for tier, (start, end) in SYNTHETIC_RANGES.items():
        inputs = {**defaults, "mode": "synthetic", "ticker": "SPY", "horizon": 20, "start": start, "end": end}
        job = submit(client, inputs)
        assert job["status"] == "succeeded", job
        record = app.state.cache.by_run_id(job["run_id"])
        runs[tier] = SimpleNamespace(run_id=job["run_id"], job=job, result=record.result, inputs=inputs)
    market = {**defaults, "mode": "market", "horizon": 20, "start": "2014-01-01", "end": "2026-09-01"}
    return SimpleNamespace(app=app, client=client, settings=settings, runs=runs, defaults=defaults, market=market)


def unavailable(resp) -> M.ApiError:
    assert resp.status_code == 404, resp.text
    body = M.ApiError.model_validate(resp.json())
    assert body.status == 404 and body.error.kind == "info" and body.error.title == tiers.UNAVAILABLE_TITLE
    assert body.error.text and not body.error.details
    return body


def inject(app, result) -> None:
    app.state.cache.store(RunRecord(key=cache_key(result.config) + ":" + result.run_id, result=result),
                          activate=False)


# ---------------------------------------------------------------------------------------
# Header, status strip, available views
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tier", ["full", "short", "basic"])
def test_header_carries_the_tier_and_the_views_it_has(env, tier) -> None:
    run = env.runs[tier]
    head = M.RunHeader.model_validate(env.client.get(f"/api/runs/{run.run_id}").json())
    info = head.tier
    assert info.tier == tier == run.result.tier
    assert info.label == {"full": "Full analysis", "short": "Short-history analysis", "basic": "Basic analysis"}[tier]
    assert info.sessions == len(run.result.prices) and info.first_session == run.result.prices.index[0].strftime(
        "%Y-%m-%d")
    assert info.requirements.model_dump() == {"full": 1300, "short": 558, "basic": 63}
    assert info.explanation == run.result.tier_info["explanation"] and len(info.explanation) > 80
    lo, hi = {"full": (1300, 10 ** 6), "short": (558, 1299), "basic": (63, 557)}[tier]
    assert lo <= info.sessions <= hi
    status = head.status
    assert (status.tier, status.tier_label) == (tier, info.label)
    assert status.currency is None and status.exchange is None and status.instrument_type is None  # synthetic
    if tier == "basic":
        assert head.available_views == ["overview", "notes"]
        assert head.horizons == [5, 20] and head.selected_horizon == 20
        assert status.training_cutoff is None and status.training_cutoff_label_date is None
        assert status.calibration_start is None and status.holdout_start is None and status.holdout_end is None
        assert status.model_label == "No model (basic analysis)"
    else:
        assert head.available_views == list(tiers.RUN_VIEWS)
        assert head.horizons == [20]
        assert status.training_cutoff is not None and status.holdout_start is not None
        assert status.model_label != "No model (basic analysis)"


@pytest.mark.parametrize("tier", ["full", "short", "basic"])
def test_every_available_view_validates(env, tier) -> None:
    run = env.runs[tier]
    head = env.client.get(f"/api/runs/{run.run_id}").json()
    for view in head["available_views"]:
        resp = env.client.get(f"/api/runs/{run.run_id}/{view}")
        assert resp.status_code == 200, (view, resp.text[:2000])
        VIEW_MODELS[view].model_validate(resp.json())
    glance = env.client.get(f"/api/runs/{run.run_id}/glance")
    assert glance.status_code == 200, glance.text[:2000]
    M.GlanceView.model_validate(glance.json())


def test_basic_overview_has_basic_cards_price_chart_and_no_recent_forecasts(env) -> None:
    run = env.runs["basic"]
    view = M.OverviewView.model_validate(env.client.get(f"/api/runs/{run.run_id}/overview").json())
    assert view.charts.recent_forecast is None and view.charts.price.id == "price"
    assert view.scene == "volatility_landscape"
    keys = [c.key for c in view.cards]
    assert 1 <= len(keys) < 7 and "latest_close" in keys
    assert not {"forecast_vol", "forecast_interval", "regime", "oos_performance"} & set(keys)
    full = M.OverviewView.model_validate(env.client.get(f"/api/runs/{env.runs['full'].run_id}/overview").json())
    assert full.charts.recent_forecast is not None and len(full.cards) == 7


def test_short_history_results_carry_their_caveat(env) -> None:
    from src.reporting import summary as rsummary

    c = env.client
    short, full = env.runs["short"], env.runs["full"]
    caveat = rsummary.short_history_caveat(short.result)
    assert "less reliable" in caveat and "fewer test points" in caveat
    fv = M.ForecastsView.model_validate(c.get(f"/api/runs/{short.run_id}/forecasts").json())
    assert caveat in fv.holdout.callout.extra
    tier_fact = fv.model.protocol[0]
    assert (tier_fact.label, tier_fact.value, tier_fact.tone) == ("Analysis tier", "Short-history analysis", "warning")
    protocol = {f.label: f.raw for f in fv.model.protocol}
    eff = short.result.effective_config.model
    assert protocol["Minimum training size"] == eff.min_train_size == min(short.result.config.model.min_train_size, 252)
    assert protocol["Development folds"] == eff.n_dev_folds
    assert M.BacktestView.model_validate(c.get(f"/api/runs/{short.run_id}/backtest").json()).warnings[0] == caveat
    assert M.RegimesView.model_validate(c.get(f"/api/runs/{short.run_id}/regimes").json()).warnings[0] == caveat
    iv = M.ImportanceView.model_validate(c.get(f"/api/runs/{short.run_id}/importance").json())
    assert iv.caveats[0] == caveat if iv.available else caveat not in iv.caveats
    # A full analysis is unchanged: no tier fact, no caveat.
    ff = M.ForecastsView.model_validate(c.get(f"/api/runs/{full.run_id}/forecasts").json())
    assert ff.model.protocol[0].label == "Walk-forward refits"
    assert not any("Short-history" in x for x in ff.holdout.callout.extra)
    assert not any("Short-history" in w for w in c.get(f"/api/runs/{full.run_id}/backtest").json()["warnings"])


@pytest.mark.parametrize("view", ["forecasts", "regimes", "importance", "backtest", "backtest/trades"])
def test_views_a_basic_analysis_does_not_have_answer_404_with_the_reason(env, view) -> None:
    run = env.runs["basic"]
    body = unavailable(env.client.get(f"/api/runs/{run.run_id}/{view}"))
    text = body.error.text
    assert "basic analysis" in text and "558" in text and "SPY" in text
    assert f"{len(run.result.prices):,}" in text
    assert body.error.extra == [run.result.tier_info["explanation"]]
    assert find_trading_instructions(text) == []


def test_the_tier_check_comes_before_parameter_checks(env) -> None:
    basic, full = env.runs["basic"], env.runs["full"]
    unavailable(env.client.get(f"/api/runs/{basic.run_id}/forecasts", params={"horizon": 7}))
    unavailable(env.client.get(f"/api/runs/{basic.run_id}/charts/forecast", params={"horizon": 7}))
    assert env.client.get(f"/api/runs/{full.run_id}/forecasts", params={"horizon": 7}).status_code == 400
    assert env.client.get(f"/api/runs/{basic.run_id}/glance", params={"horizon": 7}).status_code == 400
    assert env.client.get(f"/api/runs/{basic.run_id}/scenes/volatility_landscape",
                          params={"horizon": 7}).status_code == 400


# ---------------------------------------------------------------------------------------
# Charts, scenes, exports per tier
# ---------------------------------------------------------------------------------------
def test_charts_per_tier(env) -> None:
    c = env.client
    for tier in ("full", "short"):
        run = env.runs[tier]
        for chart_id in ("price", "vol_landscape_heatmap") + MODEL_CHARTS + REGIME_CHARTS + BACKTEST_CHARTS \
                + IMPORTANCE_CHARTS:
            resp = c.get(f"/api/runs/{run.run_id}/charts/{chart_id}")
            assert resp.status_code == 200, (tier, chart_id, resp.text[:500])
    basic = env.runs["basic"]
    for chart_id in ("price", "vol_landscape_heatmap"):
        resp = c.get(f"/api/runs/{basic.run_id}/charts/{chart_id}")
        assert resp.status_code == 200, (chart_id, resp.text[:500])
        assert "SYNTHETIC DEMO DATA" in resp.text
    assert c.get(f"/api/runs/{basic.run_id}/charts/vol_landscape_heatmap", params={"horizon": 5}).status_code == 200
    for chart_id in MODEL_CHARTS + REGIME_CHARTS + BACKTEST_CHARTS + IMPORTANCE_CHARTS + ("regime_retrospective",
                                                                                         "regime_transitions"):
        body = unavailable(c.get(f"/api/runs/{basic.run_id}/charts/{chart_id}"))
        assert "basic analysis" in body.error.text, chart_id


def test_basic_volatility_landscape_is_observed_volatility_without_a_forecast(env) -> None:
    run = env.runs["basic"]
    result = run.result
    scene = M.VolatilityLandscapeScene.model_validate(
        env.client.get(f"/api/runs/{run.run_id}/scenes/volatility_landscape").json())
    feats = result.features
    assert feats is result.basic.features and feats["rv_60"].notna().all()
    assert scene.provenance == "simulated" and scene.windows == [5, 10, 20, 60]
    positions = list(range(len(feats) - 1, -1, -2))[::-1]
    assert scene.dates == [feats.index[p].strftime("%Y-%m-%d") for p in positions]
    for i, w in enumerate(scene.windows):
        assert scene.z[i] == [float(feats[f"rv_{w}"].iloc[p]) for p in positions]
    latest = scene.latest
    assert (latest.point, latest.lower, latest.upper, latest.coverage) == (None, None, None, None)
    assert latest.date == result.last_session.strftime("%Y-%m-%d") and latest.horizon == 20
    assert latest.trailing == {str(w): result.basic.realized_vol[w] for w in (5, 10, 20, 60)}
    assert "no model forecast" in scene.alt and "basic analysis" in scene.alt
    s5 = env.client.get(f"/api/runs/{run.run_id}/scenes/volatility_landscape", params={"horizon": 5}).json()
    assert s5["latest"]["horizon"] == 5
    unavailable(env.client.get(f"/api/runs/{run.run_id}/scenes/regime_space"))


def test_a_landscape_with_too_few_rows_is_404(env) -> None:
    result = copy.copy(env.runs["basic"].result)
    result.run_id = result.run_id + "-FEWROWS"
    result.features = result.features.iloc[-(tiers.MIN_LANDSCAPE_ROWS - 1):]
    inject(env.app, result)
    body = unavailable(env.client.get(f"/api/runs/{result.run_id}/scenes/volatility_landscape"))
    assert f"at least {tiers.MIN_LANDSCAPE_ROWS} sessions" in body.error.text
    unavailable(env.client.get(f"/api/runs/{result.run_id}/charts/vol_landscape_heatmap"))
    assert env.client.get(f"/api/runs/{result.run_id}/charts/price").status_code == 200


def test_exports_per_tier(env) -> None:
    c = env.client
    for tier in ("full", "short", "basic"):
        run = env.runs[tier]
        notes = M.NotesView.model_validate(c.get(f"/api/runs/{run.run_id}/notes").json())
        names = [f.name for f in notes.exports]
        assert names == [s.name for s in downloads.export_specs(run.result)]
        assert names == [base for base, _, _ in exports.available_exports(run.result)]  # = the bundle's files
        if tier == "basic":
            assert names == ["basic_analysis", "basic_summary", "price_summary", "config", "manifest", "report"]
        else:
            assert names[:1] == ["predictions_h20"] and not set(downloads.BASIC_EXPORTS) & set(names)
            assert {"backtest_trades", "backtest_equity", "backtest_metrics", "metrics"} <= set(names)
        for f in notes.exports + [notes.bundle]:
            resp = c.get(f.url)
            assert resp.status_code == 200, (tier, f.name, resp.text[:1000])
            assert f'filename="{f.filename}"' in resp.headers["content-disposition"]
            assert f.filename.startswith("SYNTHETIC_DEMO_DATA_")
    basic = env.runs["basic"]
    missing = exports.unavailable_exports(basic.result)
    for name in ("predictions_h20", "predictions_h5", "latest_forecast", "metrics", "per_fold", "per_year",
                 "backtest_trades"):
        body = unavailable(c.get(f"/api/runs/{basic.run_id}/exports/{name}"))
        assert body.error.text == missing["predictions" if name.startswith("predictions") else name]
        assert "basic analysis" in body.error.text
    full = env.runs["full"]
    for name in downloads.BASIC_EXPORTS:
        body = unavailable(c.get(f"/api/runs/{full.run_id}/exports/{name}"))
        assert "full analysis" in body.error.text
    for run_id, name in ((basic.run_id, "nope"), (full.run_id, "predictions_h7")):
        resp = c.get(f"/api/runs/{run_id}/exports/{name}")
        assert resp.status_code == 404 and resp.json()["error"]["title"] == "Unknown export"


def test_the_basic_analysis_csv_holds_the_pipeline_estimates(env) -> None:
    run = env.runs["basic"]
    data = env.client.get(f"/api/runs/{run.run_id}/exports/basic_analysis").content
    assert data == exports.basic_analysis_csv(run.result)
    text = data.decode("utf-8")
    assert text.startswith("# SYNTHETIC DEMO DATA") and f"# run_id={run.result.run_id}" in text
    frame = exports.read_export_csv(data)
    est = run.result.basic.estimates
    for column in ("rv_20", "ewma_vol", "hist_vol"):
        assert column in frame.columns
        np.testing.assert_array_equal(frame[column].to_numpy(dtype=float), est[column].to_numpy(dtype=float))
    bundle = zipfile.ZipFile(io.BytesIO(env.client.get(f"/api/runs/{run.run_id}/exports/bundle").content))
    members = bundle.namelist()
    assert "README.txt" in members and not any("predictions" in m or "backtest" in m for m in members)


# ---------------------------------------------------------------------------------------
# Glance per tier
# ---------------------------------------------------------------------------------------
def test_glance_per_tier(env) -> None:
    for tier in ("full", "short"):
        run = env.runs[tier]
        g = M.GlanceView.model_validate(env.client.get(f"/api/runs/{run.run_id}/glance").json())
        assert g.tier == tier and g.currency is None
        assert g.outlook.source == "ml" and g.outlook.forecast_vol == run.result.forecasts[20].latest.point
        assert g.outlook.lower == run.result.forecasts[20].latest.lower
    basic = env.runs["basic"]
    g = M.GlanceView.model_validate(env.client.get(f"/api/runs/{basic.run_id}/glance").json())
    b = basic.result.basic
    assert g.tier == "basic" and g.outlook.source == "ewma" and "EWMA" in g.outlook.source_label
    assert g.outlook.forecast_vol == b.ewma_vol
    assert g.outlook.lower is None and g.outlook.upper is None
    assert g.expected_move.low_pct is None and g.expected_move.high_pct is None
    assert g.evidence.grade == "unavailable" and g.regime.state_id is None
    assert g.sizing.forecast_vol is None and g.sizing.ml_weight is None
    for h in (5, 20):
        gh = M.GlanceView.model_validate(env.client.get(f"/api/runs/{basic.run_id}/glance",
                                                        params={"horizon": h}).json())
        assert gh.horizon == h and gh.expected_move.sigma_pct == pytest.approx(b.typical_moves[h], rel=1e-12)


# ---------------------------------------------------------------------------------------
# Short-history analysis without regimes or backtest
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def short_without(env) -> SimpleNamespace:
    real = env.runs["short"].result
    result = copy.copy(real)
    result.run_id = real.run_id + "-NOREGBT"
    result.regimes = None
    result.backtest = None
    regime_note = ("Market regimes are not included: the regime model needs 253 sessions with complete regime "
                   "inputs, and its 252-session drawdown input needs a year of history first (about 504 sessions in "
                   "total); SPY has 200 such sessions.")
    backtest_warning = "Backtest not available in this short-history analysis: too few out-of-sample forecasts"
    result.notes = list(real.notes) + [regime_note]
    result.warnings = list(real.warnings) + [backtest_warning]
    inject(env.app, result)
    return SimpleNamespace(result=result, regime_note=regime_note, backtest_warning=backtest_warning)


def test_short_analysis_without_regimes_or_backtest(env, short_without) -> None:
    c, rid = env.client, short_without.result.run_id
    head = M.RunHeader.model_validate(c.get(f"/api/runs/{rid}").json())
    assert head.tier.tier == "short"
    assert head.available_views == ["overview", "forecasts", "importance", "notes"]
    body = unavailable(c.get(f"/api/runs/{rid}/regimes"))
    assert body.error.text == short_without.regime_note
    body = unavailable(c.get(f"/api/runs/{rid}/backtest"))
    assert body.error.text == short_without.backtest_warning + "."
    unavailable(c.get(f"/api/runs/{rid}/backtest/trades"))
    for chart_id in REGIME_CHARTS + BACKTEST_CHARTS:
        unavailable(c.get(f"/api/runs/{rid}/charts/{chart_id}"))
    unavailable(c.get(f"/api/runs/{rid}/scenes/regime_space"))
    for chart_id in ("price", "forecast", "vol_landscape_heatmap"):
        assert c.get(f"/api/runs/{rid}/charts/{chart_id}").status_code == 200
    names = [s.name for s in downloads.export_specs(short_without.result)]
    assert not {"backtest_trades", "backtest_equity", "backtest_metrics"} & set(names)
    assert "predictions_h20" in names
    unavailable(c.get(f"/api/runs/{rid}/exports/backtest_equity"))
    for view in head.available_views:
        resp = c.get(f"/api/runs/{rid}/{view}")
        assert resp.status_code == 200, (view, resp.text[:1500])
        VIEW_MODELS[view].model_validate(resp.json())
    g = c.get(f"/api/runs/{rid}/glance")
    assert g.status_code == 200, g.text[:1500]
    assert M.GlanceView.model_validate(g.json()).regime.state_id is None


# ---------------------------------------------------------------------------------------
# Jobs, currencies, compare
# ---------------------------------------------------------------------------------------
def test_job_messages_state_the_tier(env) -> None:
    kinds = {}
    for tier, run in env.runs.items():
        titles = [m.get("title") for m in run.job["messages"]]
        kinds[tier] = [m["kind"] for m in run.job["messages"] if m.get("title") == run.result.tier_label]
        if tier == "full":
            assert "Full analysis" not in titles
        else:
            notice = next(m for m in run.job["messages"] if m.get("title") == run.result.tier_label)
            assert notice["text"] == run.result.tier_info["explanation"]
            assert run.job["messages"][0]["kind"] == "success"
    assert kinds["short"] == ["warning"] and kinds["basic"] == ["info"]


def test_listing_currency_exchange_and_type_propagate(env) -> None:
    job = submit(env.client, {**env.market, "ticker": "MIDCO.L"})
    assert job["status"] == "succeeded", job
    rid = job["run_id"]
    head = M.RunHeader.model_validate(env.client.get(f"/api/runs/{rid}").json())
    assert head.tier.tier == "short" and head.is_synthetic is False
    assert (head.status.currency, head.status.exchange, head.status.instrument_type) == ("GBp", "LSE", "EQUITY")
    g = M.GlanceView.model_validate(env.client.get(f"/api/runs/{rid}/glance").json())
    assert g.currency == "GBp" and g.tier == "short"
    result = env.app.state.cache.by_run_id(rid).result
    assert g.expected_move.price_basis == float(result.prices["raw_close"].iloc[-1])  # unchanged: pence stay pence
    assert result.data_meta.currency == "GBp"


def test_compare_batch_mixes_tiers_and_currencies(env) -> None:
    c = env.client
    resp = c.post("/api/watchlist", json={"tickers": ["OLDCO", "midco.l", "NEWCO.T", "TINY"], "inputs": env.market})
    assert resp.status_code == 202, resp.text
    batch = M.WatchlistBatch.model_validate(c.get(f"/api/watchlist/{resp.json()['batch_id']}").json())
    assert batch.status == "done" and [r.ticker for r in batch.rows] == ["OLDCO", "MIDCO.L", "NEWCO.T", "TINY"]
    rows = {r.ticker: r for r in batch.rows}
    expected = {"OLDCO": ("full", "USD"), "MIDCO.L": ("short", "GBp"), "NEWCO.T": ("basic", "JPY")}
    for ticker, (tier, currency) in expected.items():
        row = rows[ticker]
        assert row.status == "done" and (row.tier, row.currency) == (tier, currency), row
        g = M.GlanceView.model_validate(c.get(f"/api/runs/{row.run_id}/glance", params={"horizon": 20}).json())
        assert (row.forecast_vol, row.lower, row.upper, row.expected_move_pct, row.last_close) == (
            g.outlook.forecast_vol, g.outlook.lower, g.outlook.upper, g.expected_move.sigma_pct,
            g.expected_move.price_basis)
        assert (row.evidence_grade, row.regime_display, row.tier, row.currency) == (
            g.evidence.grade, g.regime.display, g.tier, g.currency)
        assert row.is_synthetic is False
    basic = rows["NEWCO.T"]
    result = env.app.state.cache.by_run_id(basic.run_id).result
    assert basic.forecast_vol == result.basic.ewma_vol and basic.lower is None and basic.upper is None
    assert basic.evidence_grade == "unavailable" and basic.regime_display is None
    assert rows["OLDCO"].lower is not None and rows["OLDCO"].evidence_grade != "unavailable"
    tiny = rows["TINY"]
    assert tiny.status == "failed" and tiny.run_id is None and tiny.tier is None and tiny.currency is None
    assert "Not enough price history" in tiny.error and "63" in tiny.error
    assert find_trading_instructions(tiny.error) == []


def test_fewer_than_63_sessions_fail_with_a_plain_message(env) -> None:
    job = submit(env.client, {**env.market, "ticker": "TINY"})
    assert job["status"] == "failed"
    error = job["error"]
    assert error["title"] == "Not enough price history" and "63" in error["text"]
    assert "newly listed" in error["text"] and not error.get("details")


# ---------------------------------------------------------------------------------------
# Wording and contract
# ---------------------------------------------------------------------------------------
def test_tier_payload_texts_have_no_trading_instructions(env) -> None:
    c = env.client
    hits = []
    for tier, run in env.runs.items():
        payloads = {"header": c.get(f"/api/runs/{run.run_id}").json(),
                    "glance": c.get(f"/api/runs/{run.run_id}/glance").json()}
        for view in ("forecasts", "regimes", "importance", "backtest"):
            resp = c.get(f"/api/runs/{run.run_id}/{view}")
            if resp.status_code == 404:
                payloads[f"{view}_404"] = resp.json()
        for chart_id in MODEL_CHARTS + BACKTEST_CHARTS:
            resp = c.get(f"/api/runs/{run.run_id}/charts/{chart_id}")
            if resp.status_code == 404:
                payloads[f"{chart_id}_404"] = resp.json()
        for name, payload in payloads.items():
            for path, text in text_leaves(payload, (tier, name)):
                if is_display_text(path, text) and find_trading_instructions(text):
                    hits.append((path, find_trading_instructions(text), text[:160]))
    assert hits == []


def _strip_ts_comments(src: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", src, flags=re.S))


def ts_interface_fields(src: str) -> dict[str, list[str]]:
    """Top-level field names of every ``export interface`` in ``types.ts``."""
    src = _strip_ts_comments(src)
    out: dict[str, list[str]] = {}
    for m in re.finditer(r"export interface (\w+)[^{]*\{", src):
        depth, i, top = 1, m.end(), []
        while depth:
            ch = src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif depth == 1:
                top.append(ch)
            i += 1
        statements = re.split(r"[;\n]", "".join(top))
        out[m.group(1)] = [f.group(1) for s in statements if (f := re.match(r"\s*(\w+)\??\s*:", s))]
    return out


def test_models_mirror_every_interface_of_the_contract() -> None:
    interfaces = ts_interface_fields((Path(PROJECT_ROOT) / "web" / "src" / "api" / "types.ts").read_text("utf-8"))
    checked = []
    for name, fields in interfaces.items():
        model = getattr(M, name, None)
        if model is None or not hasattr(model, "model_fields"):
            continue
        assert set(fields) == set(model.model_fields), (name, set(fields) ^ set(model.model_fields))
        checked.append(name)
    for name in ("StatusStrip", "RunHeader", "OverviewView", "GlanceOutlook", "GlanceView", "WatchlistRow",
                 "AnalysisTierInfo", "TickerSearchResult", "TickerSearchResponse", "VolatilityLandscapeScene"):
        assert name in checked, name
    assert set(M.TierRequirements.model_fields) == {"full", "short", "basic"}
    assert M.OverviewCharts.model_fields["recent_forecast"].is_required()  # present, may be null
    assert M.OverviewCharts(price=M.ChartRef(id="price", title="t", alt="a"), recent_forecast=None)


# ---------------------------------------------------------------------------------------
# Money in the listing currency, the basic landscape subtitle, the history table
# ---------------------------------------------------------------------------------------
def test_backtest_money_is_written_in_the_listing_currency(env) -> None:
    """The head-to-head sentence and the backtest-metrics CSV write costs in pence for a GBp listing and in
    simulated price units for synthetic data; only a USD listing gets "$" (its strings are unchanged)."""
    c = env.client
    job = submit(c, {**env.market, "ticker": "MIDCO.L"})
    assert job["status"] == "succeeded", job
    cases = {"MIDCO.L": (job["run_id"], "pence"), "synthetic short": (env.runs["short"].run_id,
                                                                      "in simulated price units")}
    for name, (rid, unit) in cases.items():
        view = M.BacktestView.model_validate(c.get(f"/api/runs/{rid}/backtest").json())
        sentence = view.comparison_sentence
        assert "costing" in sentence and "$" not in sentence, (name, sentence)
        assert unit in sentence.split("costing", 1)[1], (name, sentence)
        csv = c.get(f"/api/runs/{rid}/exports/backtest_metrics")
        assert csv.status_code == 200, csv.text[:300]
        body = exports.read_export_csv(csv.content)
        money = body.loc[body["metric"] == "total_costs", "display"].astype(str)
        assert len(money) and not money.str.contains("$", regex=False).any(), (name, list(money))
    usd = submit(c, {**env.market, "ticker": "OLDCO"})
    assert usd["status"] == "succeeded", usd
    result = env.app.state.cache.by_run_id(usd["run_id"]).result
    view = M.BacktestView.model_validate(c.get(f"/api/runs/{usd['run_id']}/backtest").json())
    disp = result.backtest.metrics_display["net"]
    assert (f"costing {disp.loc['vt_ml', 'total_costs']} vs {disp.loc['vt_hist', 'total_costs']}."
            in view.comparison_sentence)                                     # USD: the "$" strings, unchanged


def test_basic_landscape_heatmap_does_not_claim_a_forecast(env) -> None:
    for tier in ("basic", "full"):
        fig = env.client.get(f"/api/runs/{env.runs[tier].run_id}/charts/vol_landscape_heatmap").json()
        sub = fig["layout"]["title"]["subtitle"]["text"]
        assert sub.count("<br>") <= 2, sub
        if tier == "basic":
            assert "forecast (" not in sub and "n/a" not in sub and "interval" not in sub, sub
            # synthetic data: "Observed" is relabelled "Simulated" like every other observed series
            assert "Simulated volatility only" in sub and "no model forecast" in sub.replace("<br>", " ")
        else:
            assert "forecast (" in sub and "n/a" not in sub


def test_price_and_equity_axes_name_the_unit(env) -> None:
    c = env.client
    job = submit(c, {**env.market, "ticker": "MIDCO.L"})
    rid = job["run_id"]
    price = c.get(f"/api/runs/{rid}/charts/price").json()
    assert price["layout"]["yaxis"]["title"]["text"] == "Adjusted close (GBp, pence)"
    equity = c.get(f"/api/runs/{rid}/charts/equity").json()
    assert equity["layout"]["yaxis"]["title"]["text"] == "Portfolio value (GBp, pence)"
    exposure = c.get(f"/api/runs/{rid}/charts/exposure").json()
    assert exposure["layout"]["yaxis"]["title"]["text"] == "Weight in the security"
    synthetic = c.get(f"/api/runs/{env.runs['basic'].run_id}/charts/price").json()
    assert synthetic["layout"]["yaxis"]["title"]["text"] == "Adjusted close (simulated price units)"
    overview = M.OverviewView.model_validate(c.get(f"/api/runs/{rid}/overview").json())
    assert "in GBp (British pence, 1/100 of a pound); end-of-day data" in overview.charts.price.alt
    view = M.BacktestView.model_validate(c.get(f"/api/runs/{rid}/backtest").json())
    assert "portfolio value in GBp" in view.charts.equity.alt


def test_recent_runs_show_the_tier_and_currency(env) -> None:
    index = M.RunsIndex.model_validate(env.client.get("/api/runs").json())
    keys = [col.key for col in index.history.columns]
    assert keys.index("tier") == keys.index("model") + 1 and keys.index("currency") == keys.index("tier") + 1
    tier_col = next(col for col in index.history.columns if col.key == "tier")
    assert tier_col.label == "Analysis tier" and tier_col.help
    rows = {r["run_id"]: r for r in index.history.rows}
    for tier, run in env.runs.items():
        row = rows[run.run_id]
        assert row["tier"] == run.result.tier_info["label"] and row["tier_code"] == tier
        assert row["currency"] == "simulated price units"
    assert "analysis tier" in index.history.caption.lower() and "less reliable" in index.history.caption
    midco = next((r for r in index.history.rows if r["ticker"] == "MIDCO.L"), None)
    if midco is not None:
        assert midco["currency"] == "GBp" and midco["tier"] == "Short-history analysis"
