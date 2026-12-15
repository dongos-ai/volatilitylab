"""FastAPI endpoint tests (``src/api``) around ONE real research run on synthetic data.

The run is started through the job API exactly as the frontend does (``POST /api/runs`` then
polling ``GET /api/jobs/{id}``) with the default single-worker runner. Every view, chart, scene
and export endpoint is then checked against the pipeline's own numbers: tables carry the raw
values, charts are byte-identical to the ``src.visualization.charts`` builders for the same
(sliced) inputs, scenes copy the feature values exactly and exports equal ``src.reporting.exports``.

Cache semantics, failure mapping, the busy rule and SSE use a stub pipeline (the last section of
this module, including one check against a real uvicorn server); pure helpers are covered in
tests/test_api_units.py.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
import threading
import time
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import plotly.graph_objects as go
import pytest
from fastapi.testclient import TestClient

from src.api import charts as api_charts
from src.api import downloads, forms, scenes, views
from src.api import models as M
from src.api.app import UNEXPECTED_REQUEST_TEXT, create_app
from src.api.glossary import GLOSSARY
from src.api.jobs import (
    UNEXPECTED_BATCH_START_TEXT,
    UNEXPECTED_RUN_TEXT,
    UNEXPECTED_START_TEXT,
    RunRecord,
    cache_key,
)
from src.config import load_default_config
from src.data.universe import BENCHMARK_CHOICES, TICKER_UNIVERSE
from src.evaluation.metrics import evaluate_forecasts
from src.models.ml import MODEL_LABELS
from src.reporting import exports, narrative
from src.reporting import summary as rsummary
from src.settings import PROJECT_ROOT, Settings, get_settings
from src.visualization import charts

RUN_TIMEOUT_S = 300
VIEW_MODELS: dict[str, type] = {
    "overview": M.OverviewView, "forecasts": M.ForecastsView, "regimes": M.RegimesView,
    "importance": M.ImportanceView, "backtest": M.BacktestView, "notes": M.NotesView,
}


# ---------------------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------------------
def wait_for_job(client: TestClient, job_id: str, timeout: float = RUN_TIMEOUT_S) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200, resp.text
        job = resp.json()
        if job["status"] in ("succeeded", "failed"):
            return job
        assert time.monotonic() < deadline, f"job {job_id} did not finish: {job}"
        time.sleep(0.2)


def assert_api_error(resp, status: int) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    M.ApiError.model_validate(body)
    assert body["status"] == status and body["error"]["kind"] == "error" and body["error"]["text"]
    return body


def synthetic_inputs(client: TestClient, **changes) -> dict:
    inputs = client.get("/api/meta").json()["defaults"]
    inputs.update({"mode": "synthetic", "ticker": "SPY", "horizon": 5})
    inputs.update(changes)
    return inputs


@pytest.fixture(scope="session")
def api_run(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """A real synthetic run (h = 5, so both horizons are computed) submitted through the job API."""
    root = tmp_path_factory.mktemp("aqrt_api")
    settings = Settings(cache_dir=root / "cache", artifact_dir=root / "artifacts", default_mode="synthetic")
    app = create_app(settings, dist_dir=root / "no_dist")
    client = TestClient(app)
    inputs = synthetic_inputs(client)
    resp = client.post("/api/runs", json={"inputs": inputs, "action": "run"})
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["status"] == "queued" and body["job_id"]
    job = wait_for_job(client, body["job_id"])
    assert job["status"] == "succeeded", job
    record = app.state.cache.by_run_id(job["run_id"])
    assert record is not None
    return SimpleNamespace(app=app, client=client, settings=settings, root=root, job=job, inputs=inputs,
                           run_id=job["run_id"], result=record.result, record=record)


def as_market(result, suffix: str = "-MKTCOPY"):
    """Shallow copy flagged as market data (no synthetic post-processing on its charts)."""
    out = copy.copy(result)
    out.data_meta = dataclasses.replace(result.data_meta, is_synthetic=False, provider="testprovider")
    out.run_id = result.run_id.replace("-SYN-", "-MKT-") + suffix
    out.manifest = {**result.manifest, "data_mode": "market", "run_id": out.run_id}
    return out


def with_worse_holdout(result):
    """Copy whose holdout ML forecasts are 40% of the truth (QLIKE heavily penalises this); re-evaluated."""
    out = copy.copy(result)
    forecasts, evaluations = {}, {}
    for h, wf in result.forecasts.items():
        pred = wf.predictions.copy()
        hold = pred["segment"] == "holdout"
        pred.loc[hold, "pred_ml"] = 0.4 * pred.loc[hold, "y_true"].fillna(pred.loc[hold, "pred_ml"])
        new_wf = dataclasses.replace(wf, predictions=pred)
        forecasts[h] = new_wf
        evaluations[h] = evaluate_forecasts(new_wf, nominal=result.config.model.interval_coverage)
    out.forecasts, out.evaluations = forecasts, evaluations
    out.run_id = result.run_id + "-WORSE"
    return out


def inject(app, result) -> None:
    app.state.cache.store(RunRecord(key=cache_key(result.config) + ":" + result.run_id, result=result))


# ---------------------------------------------------------------------------------------
# Health, meta, tickers
# ---------------------------------------------------------------------------------------
def test_health(api_run) -> None:
    resp = api_run.client.get("/api/health")
    assert resp.status_code == 200
    body = M.Health.model_validate(resp.json())
    assert body.status == "ok" and body.version and body.frontend_built is False


def test_meta_defaults_options_and_disclaimers(api_run) -> None:
    resp = api_run.client.get("/api/meta")
    assert resp.status_code == 200
    meta = M.Meta.model_validate(resp.json())
    base = load_default_config()
    d = meta.defaults
    assert meta.default_mode == "synthetic" and d.mode == "synthetic"
    assert (d.ticker, d.benchmark, d.start) == (base.data.ticker, base.data.benchmark, base.data.start)
    assert d.end == meta.today
    assert d.horizon == base.horizon and d.model == base.model.model
    assert d.target_vol_pct == pytest.approx(base.backtest.target_vol * 100)
    assert d.commission_bps == base.backtest.commission_bps and d.slippage_bps == base.backtest.slippage_bps
    assert d.rebalance_band_pct == pytest.approx(base.backtest.rebalance_band * 100)
    assert d.cash_rate_pct == pytest.approx(base.backtest.cash_rate_annual * 100)
    assert (d.min_train_size, d.calibration_size, d.refit_every) == (
        base.model.min_train_size, base.model.calibration_size, base.model.refit_every)
    assert d.holdout_fraction == base.model.holdout_fraction and d.n_states == base.regime.n_states
    assert d.tune == base.model.tune and d.point_model_training == base.model.point_model_training
    assert d.synthetic_seed == base.data.synthetic_seed
    # The defaults are a valid submission that reproduces the default configuration (end = today).
    config, errors, _ = forms.inputs_to_config(d)
    assert errors == [] and config is not None
    assert config.config_hash() == base.with_updates(data={"end": meta.today, "mode": "synthetic"}).config_hash()

    assert "Research and education only. Not investment advice." in meta.disclaimers
    assert any("not a live price" in x for x in meta.disclaimers)
    assert any("Synthetic demo data" in x for x in meta.disclaimers)  # default mode is synthetic here
    o = meta.options
    assert [m.value for m in o.modes] == ["market", "synthetic"]
    assert [t.symbol for t in o.tickers] == [s for s, _ in TICKER_UNIVERSE]
    assert all(t.label.startswith(t.symbol) for t in o.tickers)
    assert [b.value for b in o.benchmarks] == list(BENCHMARK_CHOICES) + [""]
    assert o.benchmarks[-1].label == "None (no benchmark features)"
    assert [h.value for h in o.horizons] == [5, 20]
    assert [m.value for m in o.models] == list(MODEL_LABELS) and all(m.description_md for m in o.models)
    assert o.refit_choices == [5, 10, 21, 42, 63] and len(o.point_model) == 2
    assert o.windows == ["All", "5y", "2y", "1y"]
    assert set(M.FormInputs.model_fields) <= set(meta.field_help)
    assert all(meta.field_help[k].strip() for k in M.FormInputs.model_fields)
    assert meta.limits["target_vol_pct"].min == 5 and meta.limits["target_vol_pct"].max == 30
    assert meta.limits["holdout_fraction"].min == 0.15 and meta.limits["n_states"].max == 8
    assert meta.glossary == GLOSSARY and meta.min_start_date == "1970-01-02"


def test_ticker_validation(api_run) -> None:
    c = api_run.client
    ok = M.TickerValidation.model_validate(c.get("/api/tickers/validate", params={"symbol": " brk-b "}).json())
    assert ok.ok and ok.symbol == "BRK-B" and ok.error is None and ok.known_name
    dotted = c.get("/api/tickers/validate", params={"symbol": "brk.b"}).json()
    assert dotted["ok"] and dotted["symbol"] == "BRK.B"  # never rewritten to BRK-B
    bad = M.TickerValidation.model_validate(c.get("/api/tickers/validate", params={"symbol": "^GSPC"}).json())
    assert not bad.ok and bad.symbol is None and "not a valid ticker symbol" in bad.error
    empty = c.get("/api/tickers/validate").json()
    # The wording comes from src.data.validation; only the shared, instruction-free part is pinned.
    assert empty["ok"] is False and "a ticker symbol, for example SPY or AAPL" in empty["error"]


# ---------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("changes, expected", [
    ({"ticker": "^GSPC"}, "not a valid ticker symbol"),
    ({"ticker": "  "}, "a ticker symbol, for example SPY or AAPL"),
    ({"start": "2024-06-01", "end": "2024-01-01"}, "must be earlier than end date"),
    ({"target_vol_pct": 40}, "Backtest volatility target (%) must be between 5 and 30"),
    ({"holdout_fraction": 0.9}, "Holdout fraction must be between 0.15 and 0.5"),
    ({"n_states": 12}, "Number of regime states must be between 2 and 8"),
    ({"refit_every": 7}, "Refit frequency (sessions) must be one of 5, 10, 21, 42, 63"),
    ({"horizon": 7}, "Forecast horizon"),
    ({"model": "lstm"}, "Forecasting model"),
])
def test_invalid_submission_returns_422_and_runs_nothing(api_run, changes, expected) -> None:
    c = api_run.client
    calls = api_run.app.state.jobs.pipeline_calls
    resp = c.post("/api/runs", json={"inputs": synthetic_inputs(c, **changes), "action": "run"})
    assert resp.status_code == 422, resp.text
    body = M.RunResponse.model_validate(resp.json())
    assert body.status == "invalid" and body.job_id is None
    assert any(expected in e for e in body.errors), body.errors
    # The previous analysis is named in plain words (ticker, data kind, horizon), not by its run id.
    assert [m.text for m in body.messages] == [
        "Nothing was run. The views still show the previous analysis (SPY, synthetic demo data, next 5 trading days)."]
    assert api_run.app.state.jobs.pipeline_calls == calls


def test_malformed_submissions_return_422(api_run) -> None:
    c = api_run.client
    calls = api_run.app.state.jobs.pipeline_calls
    for payload in ({"inputs": synthetic_inputs(c), "action": "explode"}, {"action": "run"}, [], None):
        resp = c.post("/api/runs", json=payload)
        assert resp.status_code == 422, resp.text
        body = resp.json()
        assert body["status"] == "invalid" and body["errors"]
    resp = c.post("/api/runs", content=b"{not json", headers={"content-type": "application/json"})
    assert resp.status_code == 422 and resp.json()["status"] == "invalid"
    assert api_run.app.state.jobs.pipeline_calls == calls


def test_real_job_succeeded_with_messages_and_persistence(api_run) -> None:
    job = M.Job.model_validate(api_run.job)
    assert job.status == "succeeded" and job.progress == 1.0 and job.mode == "synthetic" and job.ticker == "SPY"
    assert job.error is None and job.finished_at and job.message == f"Research complete: {api_run.run_id}"
    assert job.messages[0].kind == "success" and job.messages[0].text.startswith("SPY analysis finished in ")
    assert job.messages[0].text.endswith(f" s (run {api_run.run_id}).")
    assert not [m for m in job.messages if m.kind == "warning"], job.messages  # artifacts and store written
    assert (api_run.settings.artifact_dir / api_run.run_id / "manifest.json").exists()
    assert api_run.record.recorded_in_store


def test_identical_submission_is_served_from_cache(api_run) -> None:
    c = api_run.client
    calls = api_run.app.state.jobs.pipeline_calls
    resp = c.post("/api/runs", json={"inputs": api_run.inputs, "action": "run"})
    assert resp.status_code == 200, resp.text
    body = M.RunResponse.model_validate(resp.json())
    assert body.status == "cached" and body.run_id == api_run.run_id
    assert body.messages[0].text == (
        "Showing the stored result for these identical settings (SPY, synthetic demo data, next 5 trading days); "
        "nothing was recomputed. To recompute it, open More settings and press “Retrain models”, or “Refresh data” "
        "to download the data again first.")
    assert api_run.app.state.jobs.pipeline_calls == calls


def test_runs_index_and_run_header(api_run) -> None:
    c = api_run.client
    index = M.RunsIndex.model_validate(c.get("/api/runs").json())
    assert index.active_run_id == api_run.run_id
    assert [r.run_id for r in index.cached][0] == api_run.run_id and index.cached[0].active
    assert index.cached[0].cache_key == cache_key(api_run.result.config) and index.cached[0].horizon == 5
    history_ids = [r["run_id"] for r in index.history.rows]
    assert api_run.run_id in history_ids
    assert next(r for r in index.history.rows if r["run_id"] == api_run.run_id)["in_memory"] is True
    size = api_run.app.state.cache.max_size
    assert f"at most {size} results" in index.history.caption
    in_memory = next(c for c in index.history.columns if c.key == "in_memory")
    assert f"Only the {size} most recently used results" in in_memory.help
    # the tier is never silent where results are summarised: label (and code) and currency per row
    assert {"tier", "currency"} <= {c.key for c in index.history.columns}
    row = next(r for r in index.history.rows if r["run_id"] == api_run.run_id)
    assert row["tier"] == api_run.result.tier_info["label"] and row["tier_code"] == api_run.result.tier
    assert row["currency"] == "simulated price units"

    header = M.RunHeader.model_validate(c.get(f"/api/runs/{api_run.run_id}").json())
    result = api_run.result
    assert header.run_id == api_run.run_id and header.is_synthetic
    # Display strings are sentence case (exports and the manifest keep "SYNTHETIC DEMO DATA").
    assert header.synthetic_banner == (
        "Synthetic demo data: simulated prices, not real market data. Every number, chart and export of this run "
        f"comes from a simulator seeded with {result.config.data.synthetic_seed}; the label 'SPY' does not refer to "
        "the real security.")
    assert header.horizons == [5, 20] and header.selected_horizon == 5
    strip = rsummary.status_strip(result)
    assert header.status.model_dump() == {k: strip[k] for k in M.StatusStrip.model_fields} | {
        "data_mode": "Synthetic demo data"}
    assert strip["data_mode"] == "SYNTHETIC DEMO DATA"  # the reporting layer keeps the required label
    assert views.status_strip(as_market(result)).data_mode == "Market data"
    assert views.synthetic_banner(as_market(result)) is None
    assert header.timings == result.timings
    # The echoed inputs reproduce the run's configuration exactly.
    config, errors, _ = forms.inputs_to_config(header.inputs)
    assert errors == [] and config.config_hash() == result.config.config_hash()
    assert header.messages and header.messages[0].kind in ("success", "info")
    # A full analysis: every view, the pipeline's tier info unchanged, no listing data for synthetic prices.
    assert header.tier.model_dump() == result.tier_info and header.tier.tier == "full"
    assert header.available_views == ["overview", "forecasts", "regimes", "importance", "backtest", "notes"]
    assert (header.status.tier, header.status.tier_label) == ("full", "Full analysis")
    assert (header.status.currency, header.status.exchange, header.status.instrument_type) == (None, None, None)
    assert index.cached[0].model_label == header.status.model_label == rsummary.model_label(result)


# ---------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("view", list(VIEW_MODELS))
def test_every_view_validates(api_run, view: str) -> None:
    resp = api_run.client.get(f"/api/runs/{api_run.run_id}/{view}")
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/json")
    VIEW_MODELS[view].model_validate(resp.json())


def test_overview_view(api_run) -> None:
    result = api_run.result
    ov = M.OverviewView.model_validate(api_run.client.get(f"/api/runs/{api_run.run_id}/overview").json())
    expected = rsummary.overview_cards(result)
    assert len(ov.cards) == 7
    assert [c.key for c in ov.cards] == [c.key for c in expected]
    for card, ref in zip(ov.cards, expected, strict=True):
        assert (card.value, card.sub, card.help, card.badge, card.tone) == (ref.value, ref.sub, ref.help, ref.badge, ref.tone)
        assert card.raw == ref.raw and card.provenance == views.BADGE_PROVENANCE[ref.badge]
    assert {c.key: c.provenance for c in ov.cards}["latest_close"] == "simulated"  # synthetic run
    assert {c.key: c.provenance for c in ov.cards}["regime"] == "model_probability"
    regime_card = next(c for c in ov.cards if c.key == "regime")
    assert "not probabilities of profit" in regime_card.details["disclaimer"]
    assert ov.findings == narrative.measured_findings(result)
    groups = rsummary.warning_groups(result)
    assert [(g.group, g.items) for g in ov.warning_groups] == list(groups.items())
    assert ov.data_notes.adjustment == result.data_meta.adjustment
    assert any(result.data_meta.snapshot_hash in n for n in ov.data_notes.notes)
    assert all(n in ov.data_notes.notes for n in result.notes)
    assert ov.data_notes.quality.caption and ov.scene == "volatility_landscape"
    assert ov.charts.price.id == "price" and ov.charts.price.display == ["window", "log"]
    assert ov.charts.recent_forecast.params == {"horizon": 5} and ov.charts.recent_forecast.alt
    assert "SYNTHETIC" not in ov.charts.price.alt and "simulated (synthetic demo data)" in ov.charts.price.alt
    # Card subs are newline-separated parts (no middle-dot meta strings); help never refers to "tabs".
    for card in ov.cards:
        assert " · " not in card.sub and all(part.strip() for part in card.sub.split("\n")), card.sub
        assert not re.search(r"\btabs?\b", card.sub + card.help, re.IGNORECASE), card.key
    # The dev/holdout direction flip is a callout (and still the card's details["caveat"]).
    flip = views.card_flip_warning(result)
    oos = next(c for c in ov.cards if c.key == "oos_performance")
    assert oos.details.get("caveat") == flip
    assert [m.text for m in ov.callouts] == ([flip] if flip else [])


def test_overview_flip_caveat_is_a_callout(api_run, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "Read the out-of-sample card with care (5-session horizon). The direction differs."
    monkeypatch.setattr(views, "card_flip_warning", lambda result: text)
    ov = views.overview(api_run.result)
    assert [(m.kind, m.title, m.text) for m in ov.callouts] == [("warning", views.FLIP_CALLOUT_TITLE, text)]
    assert next(c for c in ov.cards if c.key == "oos_performance").details["caveat"] == text  # kept
    monkeypatch.setattr(views, "card_flip_warning", lambda result: None)
    ov = views.overview(api_run.result)
    assert ov.callouts == [] and "caveat" not in next(c for c in ov.cards if c.key == "oos_performance").details


def test_forecasts_view_holdout_first_and_raw_tables(api_run) -> None:
    result = api_run.result
    c = api_run.client
    fv = M.ForecastsView.model_validate(c.get(f"/api/runs/{api_run.run_id}/forecasts").json())
    ev = result.evaluations[5]
    assert fv.horizon == 5 and fv.horizons == [5, 20] and fv.horizon_note and "20-session" in fv.horizon_note
    assert fv.holdout.summary == ev.headline["summary"]
    assert fv.holdout.gjr is not None
    assert fv.holdout.gjr.model_dump() == result.gjr_holdout[5].summary
    assert fv.holdout.gjr.n == int(ev.holdout_losses.loc["ml", "n"])
    assert fv.holdout.gjr.ml_qlike == pytest.approx(ev.holdout_losses.loc["ml", "QLIKE"])
    refs = rsummary.baseline_comparisons(result, 5, "holdout")
    assert [v.sentence for v in fv.holdout.verdicts] == [r.sentence() for r in refs]
    assert [v.improvement_pct for v in fv.holdout.verdicts] == [r.improvement_pct for r in refs]
    assert [v.verdict for v in fv.holdout.verdicts] == [r.verdict for r in refs]
    assert fv.holdout.callout.kind in ("success", "info", "warning") and fv.holdout.callout.text
    losses = {r["model_key"]: r for r in fv.holdout.losses.rows}
    for model in ("ml", "hist", "ewma"):
        assert losses[model]["qlike"] == float(ev.holdout_losses.loc[model, "QLIKE"])  # raw, unrounded
        assert losses[model]["mae"] == float(ev.holdout_losses.loc[model, "MAE"])
        assert losses[model]["n"] == int(ev.holdout_losses.loc[model, "n"])
    cmp_row = fv.holdout.comparison.rows[0]
    assert cmp_row["qlike_improvement_pct"] == float(ev.holdout_comparison.loc["ml vs hist", "qlike_improvement_pct"])
    assert cmp_row["dm_pvalue_qlike"] == float(ev.holdout_comparison.loc["ml vs hist", "dm_pvalue_qlike"])
    assert {c.key: c.kind for c in fv.holdout.comparison.columns}["dm_pvalue_qlike"] == "pvalue"
    assert fv.development.note == ev.headline["dev_note"]
    assert [v.sentence for v in fv.development.verdicts] == [r.sentence() for r in rsummary.baseline_comparisons(result, 5, "dev")]
    assert len(fv.folds.table.rows) == len(ev.per_fold) and [m.value for m in fv.folds.metrics] == ["qlike", "mae", "rmse"]
    assert len(fv.years.table.rows) == len(ev.per_year)
    assert fv.years.weak_periods == [w.sentence() for w in narrative.weak_periods(result, 5)]
    latest = result.forecasts[5].latest
    assert (fv.latest.point, fv.latest.lower, fv.latest.upper) == (latest.point, latest.lower, latest.upper)
    assert fv.latest.n_cal == latest.n_cal and fv.latest.warnings == list(latest.warnings)
    assert any("never part of the historical out-of-sample evaluation" in (f.sub or "") for f in fv.latest.facts)
    assert fv.intervals.explanation and len(fv.intervals.holdout) >= 5
    gap = {c.key: c for c in fv.intervals.by_fold.columns}["coverage_minus_nominal"]
    assert gap.signed is False and gap.better is None and "Neither direction is a gain" in gap.help
    assert len(fv.refits.rows) == len(result.forecasts[5].refits)
    assert fv.model.label == MODEL_LABELS[result.config.model.model] and fv.model.qlike_convention
    assert fv.charts.forecast.params == {"horizon": 5} and "window" in fv.charts.forecast.display
    # The 20-session evaluation is available too (the backtest horizon).
    f20 = M.ForecastsView.model_validate(c.get(f"/api/runs/{api_run.run_id}/forecasts", params={"horizon": 20}).json())
    assert f20.horizon == 20 and f20.holdout.summary == result.evaluations[20].headline["summary"]
    assert f20.charts.fold_metric.params == {"horizon": 20, "metric": "qlike"}
    assert_api_error(c.get(f"/api/runs/{api_run.run_id}/forecasts", params={"horizon": 7}), 400)
    assert_api_error(c.get(f"/api/runs/{api_run.run_id}/forecasts", params={"horizon": "x"}), 400)


def test_regimes_view(api_run) -> None:
    rg = api_run.result.regimes
    rv = M.RegimesView.model_validate(api_run.client.get(f"/api/runs/{api_run.run_id}/regimes").json())
    cur = rg.current
    assert rv.current.state_id == cur["state_id"] and rv.current.probability == cur["probability"]
    assert {p.state_id: p.probability for p in rv.current.probabilities} == {
        int(k[1:]): v for k, v in cur["probabilities"].items()}
    assert rv.disclaimer.startswith("Regime membership probabilities are posterior probabilities")
    assert "RETROSPECTIVE" in rv.retrospective_label and rv.retrospective_available
    assert [s.state_id for s in rv.states] == list(range(1, rg.n_states + 1))
    assert [s.color_index for s in rv.states] == list(range(rg.n_states))
    assert len(rv.profiles.rows) == len(rg.profiles)
    assert rv.profiles.rows[0]["ann_vol"] == float(rg.profiles.iloc[0]["ann_vol"])
    assert rv.label_rules == list(rg.label_thresholds.get("rules") or [])
    assert (rv.transitions is None) == (rg.transitions is None)
    assert rv.warnings[: len(rg.warnings)] == list(rg.warnings)
    assert len(rv.warnings) == len(set(rv.warnings))
    assert len(rv.refits.rows) == len(rg.refits) and rv.method_summary
    assert rv.charts.regime_scatter.id == "regime_scatter" and rv.scene == "regime_space"
    assert rv.charts.regime_retrospective is not None and rv.charts.regime_retrospective.provenance == "retrospective"


def test_regime_consistency_note_is_listed_once(api_run) -> None:
    from src.regimes.gmm import current_consistency_note

    result = api_run.result
    rg = result.regimes
    cur = dict(rg.current)
    other = 1 if int(cur["state_id"]) != 1 else 2
    cur["walkforward_state_id"] = other
    note = current_consistency_note(cur)
    assert note  # the final fit and the walk-forward model now disagree about the last session
    changed = copy.copy(result)
    # As the pipeline does: the note is already one of the regime warnings.
    changed.regimes = dataclasses.replace(rg, current=cur, warnings=list(rg.warnings) + [note])
    rv = views.regimes(changed)
    assert rv.warnings.count(note) == 1 and rv.warnings[: len(rg.warnings)] == list(rg.warnings)
    assert len(rv.warnings) == len(set(rv.warnings))
    changed.regimes = dataclasses.replace(rg, current=cur, warnings=list(rg.warnings))  # missing upstream
    assert views.regimes(changed).warnings.count(note) == 1


def test_importance_view(api_run) -> None:
    imp = api_run.result.importance
    iv = M.ImportanceView.model_validate(api_run.client.get(f"/api/runs/{api_run.run_id}/importance").json())
    assert iv.available and iv.reason is None and iv.horizon == 5 and len(iv.facts) == 4
    assert len(iv.features.rows) == len(imp.table) and len(iv.groups.rows) == len(imp.group_table)
    assert iv.features.rows[0]["mean_increase"] == float(imp.table.iloc[0]["mean_increase"])
    assert all(lf.mean_increase > 0 for lf in iv.leading)  # only inputs whose permutation raised the loss
    assert all(c in iv.caveats for c in imp.caveats)
    assert iv.audit_note and iv.error_bar_note and iv.feature_docs.rows
    assert iv.charts.features.params == {"top_n": 15}
    # Importance is a change in forecast loss, not a gain or a loss: no signed styling, no "better".
    for table in (iv.features, iv.groups):
        cols = {c.key: c for c in table.columns}
        for key in ("mean_increase", "std_increase", "rel_increase_pct", "baseline_qlike"):
            if key in cols:
                assert cols[key].signed is False and cols[key].better is None, (table.id, key)
        assert "not a return" in cols["mean_increase"].help
    assert len(iv.caveats) == len(set(iv.caveats))


def test_backtest_view_and_trades(api_run) -> None:
    bt = api_run.result.backtest
    c = api_run.client
    bv = M.BacktestView.model_validate(c.get(f"/api/runs/{api_run.run_id}/backtest").json())
    assert [s.value for s in bv.strategies] == ["buy_hold", "vt_hist", "vt_ml"]
    # Plain display names (keys unchanged); the same names in every table, trade log and chart legend.
    display = api_charts.STRATEGY_DISPLAY_LABELS
    assert [s.label for s in bv.strategies] == [display[k] for k in ("buy_hold", "vt_hist", "vt_ml")]
    assert display["buy_hold"] == "Always invested (benchmark)"
    for table in (bv.metrics_net, bv.metrics_gross, bv.gross_vs_net, bv.risk_sizing, bv.cost_sensitivity):
        assert all(r["strategy"] == display[r["strategy_key"]] for r in table.rows), table.id
    assert [c.label for c in bv.annual_returns.columns[1:]] == [display[c.key] for c in bv.annual_returns.columns[1:]]
    end = next(f for f in bv.assumptions if f.label == "End of the test")
    assert end.value == "Closed at the last close, costs charged"
    assert end.sub == "the simulated position is closed, so final equity is net of that cost"
    assert len(bv.assumptions) == 8 and bv.interpretation == bt.assumptions["interpretation"]
    assert bv.comparison_sentence.startswith("Head-to-head on identical dates") and "**" not in bv.comparison_sentence
    level, _, lower = views.vt_head_to_head(bt)
    assert bv.comparison_level == level == ("warning" if lower else "info")
    # the negative result lives in the comparison callout (level "warning"), not duplicated in warnings
    assert not any(w.startswith("Sizing with the ML forecast gave a lower net Sharpe ratio") for w in bv.warnings)
    if level == "warning":  # lower ML-sized Sharpe over the full period and/or the holdout sub-period
        s = bv.comparison_sentence
        assert "gave a lower Sharpe ratio" in s or "Sharpe ratio was lower" in s
    assert bv.warnings == [str(w) for w in bt.warnings]
    assert len(bv.warnings) == len(set(bv.warnings))
    cols = {c.key: c for c in bv.metrics_net.columns}
    for key in ("max_drawdown", "var_95", "es_95", "turnover_annual"):  # risk levels: no normative direction
        assert cols[key].better is None and cols[key].help, key
    assert "closer to 0" in cols["max_drawdown"].help and cols["max_drawdown"].signed
    assert "positive loss fraction" in cols["var_95"].help
    assert cols["sharpe"].better == "higher" and cols["total_costs"].better == "lower"
    gross_net = {c.key: c for c in bv.gross_vs_net.columns}
    assert gross_net["max_drawdown_net"].better is None and gross_net["max_drawdown_gross"].better is None
    rows = {r["strategy_key"]: r for r in bv.metrics_net.rows}
    for s in ("buy_hold", "vt_hist", "vt_ml"):
        for metric in bt.metrics_net.columns:
            expected = bt.metrics_net.loc[s, metric]
            assert rows[s][metric] == (None if expected != expected else float(expected))
    assert (bv.metrics_holdout is None) == (bt.metrics_holdout is None or bt.metrics_holdout.empty)
    assert len(bv.annual_returns.rows) == len(bt.annual_returns)
    assert len(bv.cost_sensitivity.rows) == len(bt.cost_sensitivity)
    assert [o.value for o in bv.cost_metrics] == ["sharpe", "cagr", "total_cost"]
    assert {d.key for d in bv.metric_definitions} >= {"sharpe", "sortino", "var_95", "es_95"}
    assert "**Prices.**" in bv.conventions_md and bv.period.start == bt.assumptions["start"]
    assert bv.charts.equity.display == ["log"]  # the chart window never trims backtest charts
    for strategy in ("buy_hold", "vt_hist", "vt_ml"):
        log = M.TradeLog.model_validate(c.get(f"/api/runs/{api_run.run_id}/backtest/trades",
                                              params={"strategy": strategy}).json())
        trades = bt.net[strategy].trades
        assert log.strategy == strategy and log.label == display[strategy] and len(log.table.rows) == len(trades)
        assert log.table.caption.startswith(f"{len(trades):,} trades, including the closing trade at the last close.")
        assert log.table.rows[0]["price"] == float(trades.iloc[0]["price"])
    assert_api_error(c.get(f"/api/runs/{api_run.run_id}/backtest/trades", params={"strategy": "nope"}), 400)


def test_notes_view(api_run) -> None:
    result = api_run.result
    nv = M.NotesView.model_validate(api_run.client.get(f"/api/runs/{api_run.run_id}/notes").json())
    assert [n.question for n in nv.research_notes] == list(narrative.QUESTIONS) and len(nv.research_notes) == 8
    assert [n.answer_md for n in nv.research_notes] == [a for _, a in narrative.research_notes(result)]
    assert nv.findings == narrative.measured_findings(result)
    assert nv.hypotheses == narrative.hypotheses_and_future_work(result)
    assert all(h.startswith(("Hypothesis:", "Future work:")) for h in nv.hypotheses)
    assert [e.name for e in nv.exports] + [nv.bundle.name] == downloads.export_names(result)
    assert {"predictions_h5", "predictions_h20"} <= {e.name for e in nv.exports}
    assert all(e.filename.startswith(exports.SYNTHETIC_PREFIX) for e in nv.exports + [nv.bundle])
    assert nv.manifest.json_url == f"/api/runs/{api_run.run_id}/exports/manifest"
    facts = {f.label: f for f in nv.manifest.facts}
    assert facts["Run id"].value == api_run.run_id
    mode = facts["Data mode"]  # display text in sentence case; the manifest's own label as raw
    assert (mode.value, mode.raw) == ("Synthetic demo data", "SYNTHETIC DEMO DATA") and mode.provenance == "simulated"
    assert result.manifest["data_mode"] == "SYNTHETIC DEMO DATA"  # the manifest itself is unchanged
    # Every export carries a sentence-case description taken from src.reporting.exports.
    d = exports.FILE_DESCRIPTIONS
    desc = {e.name: e.description for e in nv.exports}
    assert all(desc.values()) and nv.bundle.description == downloads.BUNDLE_DESCRIPTION
    assert desc["predictions_h5"] == f"{d['predictions']} For the 5-session horizon."
    assert desc["latest_forecast"] == d["latest_forecast"].replace("The LATEST ", "The latest ")
    assert "LATEST" not in desc["latest_forecast"]
    for name in ("metrics", "per_fold", "per_year", "backtest_trades", "backtest_equity", "backtest_metrics",
                 "config", "manifest", "report"):
        assert desc[name] == d[name], name
    assert api_run.run_id in [r["run_id"] for r in nv.recent_runs.rows]
    assert [d.path for d in nv.docs][-1] == "README.md" and len(nv.glossary) == len(GLOSSARY)


def _strings(value):
    """Every string (keys included) of a parsed JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def test_public_payloads_show_no_server_paths(api_run, monkeypatch: pytest.MonkeyPatch) -> None:
    """Notes, the runs index and the manifest export never reveal the server's folders (user name,
    project location) or its exact OS build: the artifacts folder and the experiment store are named
    relative to the project, or by the setting's name when they live elsewhere."""
    import platform

    c, run_id = api_run.client, api_run.run_id
    secrets = {str(PROJECT_ROOT), PROJECT_ROOT.as_posix(), str(Path.home()), Path.home().as_posix(),
               str(api_run.root), api_run.root.as_posix(), platform.platform()}
    secrets = {s for s in secrets if len(s.strip("/\\")) > 3}  # e.g. a home folder of "/" names nothing
    for url in (f"/api/runs/{run_id}/notes", "/api/runs", f"/api/runs/{run_id}/exports/manifest"):
        resp = c.get(url)
        assert resp.status_code == 200, (url, resp.text)
        leaks = [(s, secret) for s in _strings(resp.json()) for secret in secrets if secret in s]
        assert leaks == [], (url, leaks)
    notes = c.get(f"/api/runs/{run_id}/notes").json()
    facts = {f["label"]: f for f in notes["manifest"]["facts"]}
    # The run's artifacts were written under a temporary folder outside the project.
    assert (api_run.settings.artifact_dir / run_id).is_dir()
    assert facts["Artifacts"]["value"] == f"<AQRT_ARTIFACT_DIR>/{run_id}"
    assert "Runs recorded in <AQRT_ARTIFACT_DIR>/experiments.sqlite, newest first." in notes["recent_runs"]["caption"]
    assert c.get(f"/api/runs/{run_id}/exports/manifest").json()["environment"]["platform"] == platform.system()
    # Inside the project the folders are shown relative to it ("artifacts/<run_id>"), as by default.
    monkeypatch.setattr(views, "PROJECT_ROOT", api_run.root.resolve())
    in_project = {f.label: f.value for f in views.manifest_facts(api_run.result, api_run.settings.artifact_dir / run_id)}
    assert in_project["Artifacts"] == f"artifacts/{run_id}"
    assert views.display_path(api_run.settings.experiment_db) == "artifacts/experiments.sqlite"
    caption = views.history_table(api_run.settings, api_run.app.state.cache).caption
    assert caption.startswith("Runs recorded in artifacts/experiments.sqlite, newest first.")


def test_glance_view(api_run) -> None:
    from src.reporting import glance as rglance

    c, result = api_run.client, api_run.result
    resp = c.get(f"/api/runs/{api_run.run_id}/glance")
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("application/json")
    gv = M.GlanceView.model_validate(resp.json())
    assert gv.horizon == 5 and gv.ticker == "SPY" and gv.is_synthetic
    assert resp.json() == json.loads(views.glance(result, 5).model_dump_json())  # served as built, nothing changed
    assert gv.model_dump() == M.GlanceView.model_validate(rglance.build_glance(result, 5).to_dict()).model_dump()
    latest = result.forecasts[5].latest
    assert (gv.outlook.forecast_vol, gv.outlook.lower, gv.outlook.upper) == (latest.point, latest.lower, latest.upper)
    assert gv.sizing.forecast_vol == result.forecasts[20].latest.point  # the backtest's 20-session forecast
    assert len(gv.caveats) <= 4 and "Synthetic demo data: simulated prices, not real market data." in gv.caveats
    for text in rglance.glance_texts(rglance.build_glance(result, 5)):
        rglance.assert_no_trading_instructions(text)
    g20 = M.GlanceView.model_validate(c.get(f"/api/runs/{api_run.run_id}/glance", params={"horizon": 20}).json())
    assert g20.horizon == 20 and g20.outlook.forecast_vol == result.forecasts[20].latest.point
    hits = api_run.app.state.payloads.hits
    assert c.get(f"/api/runs/{api_run.run_id}/glance").status_code == 200
    assert api_run.app.state.payloads.hits == hits + 1  # cached like the other views
    assert_api_error(c.get(f"/api/runs/{api_run.run_id}/glance", params={"horizon": 7}), 400)
    assert_api_error(c.get("/api/runs/nope/glance"), 404)


def test_negative_results_are_never_hidden(api_run) -> None:
    worse = with_worse_holdout(api_run.result)
    inject(api_run.app, worse)
    c = api_run.client
    try:
        fv = M.ForecastsView.model_validate(c.get(f"/api/runs/{worse.run_id}/forecasts").json())
        assert fv.holdout.callout.kind == "warning" and "did worse than" in fv.holdout.callout.text
        assert any(v.improvement_pct < 0 for v in fv.holdout.verdicts)
        ov = M.OverviewView.model_validate(c.get(f"/api/runs/{worse.run_id}/overview").json())
        oos = next(card for card in ov.cards if card.key == "oos_performance")
        assert oos.tone == "negative" and oos.raw < 0
        perf = next(g for g in ov.warning_groups if g.group == rsummary.GROUP_PERFORMANCE)
        assert any("higher than" in item for item in perf.items)
    finally:
        c.get(f"/api/runs/{api_run.run_id}")  # re-activate the real run


# ---------------------------------------------------------------------------------------
# No trading-instruction wording in any API text
# ---------------------------------------------------------------------------------------
#: Display text that is built OUTSIDE src/api and src/reporting/glance.py and copied into a view
#: verbatim, by (payload, field path). It still says "buy-and-hold" or "final exit" and has been
#: reported to its owners; test_upstream_view_texts_have_no_instruction_words tracks it.
UPSTREAM_TEXT_FIELDS: tuple[tuple[str, ...], ...] = (
    ("overview", "findings"),                   # src/reporting/narrative.py measured_findings
    ("notes", "findings"),                      # src/reporting/narrative.py measured_findings
    ("notes", "research_notes"),                # src/reporting/narrative.py research_notes
    ("notes", "exports"),                       # src/reporting/exports.py FILE_DESCRIPTIONS
    ("backtest", "conventions_md"),             # src/backtesting/comparison.py assumptions
    ("backtest", "interpretation"),             # src/backtesting/comparison.py assumptions
    ("backtest", "cost_sensitivity", "caption"),  # src/backtesting/comparison.py assumptions
)
#: Leaves that hold machine values (keys, ids, option values), not display text.
MACHINE_FIELDS = {"strategy_key", "key", "id", "value", "strategy", "run_id", "job_id", "cache_key", "name"}
IDENTIFIER = re.compile(r"[a-z0-9_]+")


def text_leaves(obj, path: tuple = ()):
    """``(path, text)`` for every string in a JSON payload."""
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from text_leaves(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from text_leaves(v, path + (i,))


def is_display_text(path: tuple, text: str) -> bool:
    if path and path[-1] in MACHINE_FIELDS and IDENTIFIER.fullmatch(text):
        return False  # e.g. strategy_key "buy_hold", table id "trades_buy_hold", option value "buy_hold"
    if path and path[-1] == "action" and "rows" in path:
        return False  # the simulated trade log's BUY / SELL records (data, shown in Detailed mode only)
    return True


def is_upstream(path: tuple) -> bool:
    return any(path[:len(p)] == p for p in UPSTREAM_TEXT_FIELDS)


def api_text_payloads(client: TestClient, run_id: str) -> dict:
    """Every JSON payload a reader sees for one run: meta, runs index, run header, every view (both
    horizons where it matters), the glance summaries and the three trade logs."""
    out = {"meta": client.get("/api/meta").json(), "runs": client.get("/api/runs").json(),
           "header": client.get(f"/api/runs/{run_id}").json()}
    for view in VIEW_MODELS:
        out[view] = client.get(f"/api/runs/{run_id}/{view}").json()
    for h in (5, 20):
        out[f"forecasts_h{h}"] = client.get(f"/api/runs/{run_id}/forecasts", params={"horizon": h}).json()
        out[f"glance_h{h}"] = client.get(f"/api/runs/{run_id}/glance", params={"horizon": h}).json()
    for strategy in api_charts.STRATEGIES:
        out[f"trades_{strategy}"] = client.get(f"/api/runs/{run_id}/backtest/trades",
                                               params={"strategy": strategy}).json()
    return out


def instruction_hits(payloads: dict, upstream: bool) -> list[tuple[tuple, list[str], str]]:
    from src.reporting.glance import find_trading_instructions

    hits = []
    for name, payload in payloads.items():
        for path, text in text_leaves(payload, (name,)):
            if not is_display_text(path, text) or is_upstream(path) != upstream:
                continue
            found = find_trading_instructions(text)
            if found:
                hits.append((path, found, text[:160]))
    return hits


def test_view_texts_have_no_trading_instruction_words(api_run) -> None:
    """Every display string of every API payload built in src/api (and the glance) passes the
    glance module's banned-phrase check: no buy / sell / hold / enter / exit wording, even where it
    only names the benchmark or the simulation's mechanics."""
    payloads = api_text_payloads(api_run.client, api_run.run_id)
    assert all(isinstance(p, dict) and "error" not in p for p in payloads.values())
    assert instruction_hits(payloads, upstream=False) == []
    # The machine keys stay unchanged; only the display names are plain.
    assert [o["value"] for o in payloads["backtest"]["strategies"]] == ["buy_hold", "vt_hist", "vt_ml"]
    for text in list(GLOSSARY.values()):
        assert not re.search(r"(?i)\b(buy|sell|hold|exit|enter)\b", text), text


def test_upstream_view_texts_have_no_advice_phrases(api_run) -> None:
    """Research prose passed through from src/reporting and src/backtesting (Detailed mode, reports,
    exports) may NAME the benchmark ("buy-and-hold"), positions ("holdings") or the simulation's exit
    cost, but must never recommend, give a direction or a price target."""
    from src.reporting.glance import find_advice_phrases

    payloads = api_text_payloads(api_run.client, api_run.run_id)
    hits = [(path, find_advice_phrases(text), text[:160])
            for name, payload in payloads.items()
            for path, text in text_leaves(payload, (name,))
            if is_display_text(path, text) and is_upstream(path) and find_advice_phrases(text)]
    assert hits == []


def test_backtest_chart_legends_use_the_plain_names(api_run) -> None:
    from src.reporting.glance import find_trading_instructions

    names = set(api_charts.STRATEGY_DISPLAY_LABELS.values())
    for chart_id in ("equity", "drawdown", "exposure", "rolling_vol", "annual_returns", "cost_sensitivity"):
        spec = api_run.client.get(f"/api/runs/{api_run.run_id}/charts/{chart_id}").json()
        legend = [t.get("name") for t in spec["data"] if t.get("name") and t.get("showlegend", True) is not False]
        strategies = [n for n in legend if n in names]
        assert len(set(strategies)) == 3, (chart_id, legend)
        for text in legend:
            assert find_trading_instructions(text) == [], (chart_id, text)


# ---------------------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------------------
def expected_chart(result, chart_id: str, fig: go.Figure) -> str:
    return api_charts.finish(fig, result, api_charts.DEFAULT_HEIGHTS.get(chart_id)).to_json()


def chart_cases(result):
    """(chart id, query params, the same figure built directly from src.visualization.charts)."""
    rg, bt = result.regimes, result.backtest
    labels = api_charts.strategy_labels(bt)  # the plain display names used by every backtest view
    start_2y = api_charts.window_start(result.last_session, "2y")
    start_1y = api_charts.window_start(result.last_session, "1y")
    wf20 = result.forecasts[20]
    pred = api_charts.slice_window(wf20.predictions, start_1y)
    hold = wf20.holdout_start if api_charts.in_range(wf20.holdout_start, pred.index) else None
    net = {k: r for k, r in bt.net.items() if k in api_charts.STRATEGIES}
    return [
        ("price", {"window": "2y", "log": "true"},
         lambda: charts.price_chart(api_charts.slice_window(result.prices, start_2y), log_scale=True,
                                    title="Simulated adjusted close" if result.is_synthetic else None,
                                    y_unit=rsummary.price_unit(result))),
        ("forecast", {"horizon": 20, "window": "1y", "baselines": "false"},
         lambda: charts.forecast_chart(pred, wf20.latest, hold, 20, show_baselines=False,
                                       coverage=result.config.model.interval_coverage)),
        ("fold_metric", {"horizon": 5, "metric": "mae"},
         lambda: charts.fold_metric_chart(result.evaluations[5].per_fold, "mae", dev_tuned=rsummary.was_tuned(result, 5))),
        ("rolling_coverage", {"segment": "dev"},
         lambda: charts.rolling_coverage_chart(result.evaluations[5].dev_intervals.rolling_coverage,
                                               result.evaluations[5].dev_intervals.nominal,
                                               window=result.evaluations[5].dev_intervals.window)),
        ("regime_probability", {"window": "2y"},
         lambda: charts.regime_probability_chart(api_charts.slice_window(rg.probabilities, start_2y), dict(rg.labels))),
        ("regime_price", {"window": "1y"},
         lambda: charts.regime_price_chart(api_charts.slice_window(result.prices, start_1y),
                                           api_charts.slice_window(rg.assignments, start_1y), dict(rg.labels),
                                           retrospective=False, y_unit=rsummary.price_unit(result))),
        ("equity", {"log": "true", "window": "1y"},  # window must NOT trim backtest charts
         lambda: charts.equity_chart({k: r.daily["equity"] for k, r in net.items()}, labels,
                                     holdout_start=bt.holdout_start, log_scale=True,
                                     y_unit=rsummary.price_unit(result))),
        ("drawdown", {}, lambda: charts.drawdown_chart({k: r.daily["equity"] for k, r in net.items()}, labels)),
        ("cost_sensitivity", {"metric": "cagr"},
         lambda: charts.cost_sensitivity_chart(bt.cost_sensitivity.reset_index(), metric="cagr", labels=labels)),
        ("importance_features", {"top_n": 5}, lambda: charts.importance_chart(result.importance.table, top_n=5)),
        ("annual_returns", {}, lambda: charts.annual_returns_chart(bt.annual_returns, labels)),
    ]


def test_charts_identical_to_builders_and_marked_synthetic(api_run) -> None:
    result = api_run.result
    c = api_run.client
    for chart_id, params, build in chart_cases(result):
        resp = c.get(f"/api/runs/{api_run.run_id}/charts/{chart_id}", params=params)
        assert resp.status_code == 200, (chart_id, resp.text)
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.text == expected_chart(result, chart_id, build()), chart_id
        spec = resp.json()
        names = [a.get("name") for a in spec["layout"].get("annotations", [])]
        assert "aqrt_synthetic_watermark" in names, chart_id
        visible = json.dumps([spec["layout"].get("title"), [t.get("name") for t in spec["data"]]])
        assert "Observed" not in visible, chart_id  # relabelled "Simulated" on synthetic runs


def test_charts_of_a_market_run_are_the_builders_output_verbatim(api_run) -> None:
    market = as_market(api_run.result)
    inject(api_run.app, market)
    c = api_run.client
    try:
        for chart_id, params, build in chart_cases(market):
            resp = c.get(f"/api/runs/{market.run_id}/charts/{chart_id}", params=params)
            assert resp.status_code == 200, (chart_id, resp.text)
            fig = build()
            if chart_id in api_charts.DEFAULT_HEIGHTS:
                fig.update_layout(height=api_charts.DEFAULT_HEIGHTS[chart_id])
            assert resp.text == fig.to_json(), chart_id
            assert "SYNTHETIC" not in resp.text
    finally:
        c.get(f"/api/runs/{api_run.run_id}")


def test_every_chart_id_is_served(api_run) -> None:
    c = api_run.client
    chart_ids = typing.get_args(M.ChartId)
    assert set(chart_ids) == set(api_charts.BUILDERS)
    for chart_id in chart_ids:
        resp = c.get(f"/api/runs/{api_run.run_id}/charts/{chart_id}")
        assert resp.status_code == 200, (chart_id, resp.text)
        fig = go.Figure(resp.json())  # valid Plotly JSON
        assert fig.layout.title.text, chart_id


def test_new_figures_use_scene_data(api_run) -> None:
    c = api_run.client
    heat = c.get(f"/api/runs/{api_run.run_id}/charts/vol_landscape_heatmap").json()
    scene = scenes.volatility_landscape(api_run.result)
    trace = go.Figure(heat).data[0]
    assert list(trace.x) == scene.dates and list(trace.y) == [f"{w} sessions" for w in scene.windows]
    scatter = go.Figure(c.get(f"/api/runs/{api_run.run_id}/charts/regime_scatter").json())
    space = scenes.regime_space(api_run.result)
    symbols = {t.marker.symbol for t in scatter.data[:-1]}
    assert symbols == {s.glyph for s in space.states if s.n and any(p.state_id == s.state_id for p in space.points)}
    assert sum(len(t.x) for t in scatter.data[:-1]) == len(space.points)
    assert scatter.data[-1].name.startswith("Last session")
    n_all = sum(s.n for s in space.states)
    shown = f"{len(space.points):,} of {n_all:,}" if len(space.points) < n_all else f"All {n_all:,}"
    assert shown in scatter.layout.title.subtitle.text.replace("<br>", " ")
    lat = scene.latest
    assert f"({lat.date})" in go.Figure(heat).layout.title.subtitle.text


_TAG = re.compile(r"<[^>]+>")


@pytest.mark.parametrize("chart_id", ["regime_scatter", "vol_landscape_heatmap", "regime_current_probabilities"])
def test_api_figures_fit_narrow_panels(api_run, chart_id: str) -> None:
    """The API's own figures (src/api/figures.py) follow the layout rules of src/visualization/charts.py:
    plotly.js never wraps text, so every title and subtitle line must fit a ~320 px panel, and no
    hand-sized margin may clip a multi-line subtitle."""
    from src.api import figures

    layout = api_run.client.get(f"/api/runs/{api_run.run_id}/charts/{chart_id}").json()["layout"]
    assert "margin" not in layout, chart_id
    assert len(_TAG.sub("", layout["title"]["text"])) <= figures.TITLE_MAX_CHARS
    lines = str(layout["title"]["subtitle"]["text"]).split("<br>")
    assert 1 <= len(lines) <= figures.SUBTITLE_MAX_LINES, lines
    for line in lines:
        assert 0 < len(_TAG.sub("", line)) <= figures.SUBTITLE_LINE_CHARS, line


def test_chart_errors(api_run) -> None:
    c = api_run.client
    base = f"/api/runs/{api_run.run_id}/charts"
    assert_api_error(c.get(f"{base}/nope"), 404)
    assert_api_error(c.get("/api/runs/unknown-run/charts/price"), 404)
    for chart_id, params in [("price", {"window": "10y"}), ("price", {"log": "maybe"}),
                             ("forecast", {"horizon": 7}), ("fold_metric", {"metric": "sharpe"}),
                             ("cost_sensitivity", {"metric": "qlike"}), ("rolling_coverage", {"segment": "all"}),
                             ("importance_features", {"top_n": 0})]:
        body = assert_api_error(c.get(f"{base}/{chart_id}", params=params), 400)
        assert body["error"]["text"], (chart_id, params)


# ---------------------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------------------
def test_volatility_landscape_scene(api_run) -> None:
    result = api_run.result
    c = api_run.client
    scene = M.VolatilityLandscapeScene.model_validate(
        c.get(f"/api/runs/{api_run.run_id}/scenes/volatility_landscape").json())
    feats = result.features.iloc[-scenes.LANDSCAPE_SESSIONS:]
    assert scene.windows == [5, 10, 20, 60] and scene.provenance == "simulated"
    assert len(scene.dates) == (len(feats) + 1) // 2 and len(scene.z) == 4
    assert scene.dates[-1] == feats.index[-1].strftime("%Y-%m-%d")  # the last session is always included
    positions = list(range(len(feats) - 1, -1, -2))[::-1]
    for i, w in enumerate(scene.windows):
        assert len(scene.z[i]) == len(scene.dates)
        for j, pos in enumerate(positions):
            expected = float(feats[f"rv_{w}"].iloc[pos])
            assert scene.z[i][j] == (None if np.isnan(expected) else expected)
            assert scene.dates[j] == feats.index[pos].strftime("%Y-%m-%d")
    latest = result.forecasts[5].latest
    assert (scene.latest.point, scene.latest.lower, scene.latest.upper, scene.latest.horizon) == (
        latest.point, latest.lower, latest.upper, 5)
    assert scene.latest.trailing == {str(w): float(result.features[f"rv_{w}"].iloc[-1]) for w in (5, 10, 20, 60)}
    assert scene.alt and scene.sampling_note
    s20 = c.get(f"/api/runs/{api_run.run_id}/scenes/volatility_landscape", params={"horizon": 20}).json()
    assert s20["latest"]["horizon"] == 20 and s20["latest"]["point"] == result.forecasts[20].latest.point


def test_regime_space_scene_uses_causal_assignments(api_run) -> None:
    result = api_run.result
    rg = result.regimes
    scene = M.RegimeSpaceScene.model_validate(
        api_run.client.get(f"/api/runs/{api_run.run_id}/scenes/regime_space").json())
    assert scene.provenance == "simulated" and [a.key for a in scene.axes] == ["x", "y", "z"]
    assert 0 < len(scene.points) <= scenes.MAX_REGIME_POINTS
    assignments = rg.assignments
    dates = [p.date for p in scene.points]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    assert dates[-1] == assignments.index[-1].strftime("%Y-%m-%d") and dates[0] == assignments.index[0].strftime("%Y-%m-%d")
    rf = result.regime_features
    for p in scene.points[:: max(len(scene.points) // 60, 1)] + [scene.points[-1]]:
        ts = np.datetime64(p.date)
        assert p.state_id == int(assignments.loc[ts])  # causal out-of-sample assignment of that session
        assert p.x == pytest.approx(math.exp(float(rf.loc[ts, "log_rv_20"])), rel=1e-14, abs=0)  # x = exp(log_rv_20)
        assert p.y == float(rf.loc[ts, "mom_60"]) and p.z == float(rf.loc[ts, "drawdown_252"])
    assert sum(s.n for s in scene.states) == len(assignments)
    assert [s.glyph for s in scene.states] == ["circle", "square", "diamond", "triangle-up"][: len(scene.states)]
    assert scene.current.state_id == rg.current["state_id"] and scene.current.probability == rg.current["probability"]
    assert scene.current.date == rg.current["date"].strftime("%Y-%m-%d")
    assert "not a probability of profit" in scene.alt
    assert_api_error(api_run.client.get(f"/api/runs/{api_run.run_id}/scenes/nope"), 404)


# ---------------------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------------------
def test_exports_are_the_reporting_bytes(api_run) -> None:
    result = api_run.result
    c = api_run.client
    producers = {s.name: (s.producer, exports.export_filename(result, s.base, s.ext), s.ext)
                 for s in downloads.export_specs(result)}
    producers["bundle"] = (exports.bundle_zip, exports.bundle_filename(result), "zip")
    assert set(producers) == set(downloads.export_names(result))
    assert {"predictions_h5", "predictions_h20", "latest_forecast", "metrics", "per_fold", "per_year",
            "backtest_trades", "backtest_equity", "backtest_metrics", "config", "manifest", "report",
            "gjr_holdout", "bundle"} == set(producers)
    for name, (producer, filename, ext) in producers.items():
        resp = c.get(f"/api/runs/{api_run.run_id}/exports/{name}")
        assert resp.status_code == 200, (name, resp.text)
        assert resp.content == producer(result), name
        assert filename.startswith("SYNTHETIC_DEMO_DATA_") and api_run.run_id in filename
        assert resp.headers["content-disposition"] == f'attachment; filename="{filename}"'
        assert resp.headers["content-type"].startswith(downloads.MEDIA_TYPES[ext]), name
    assert resp.content[:2] == b"PK"  # the bundle is a ZIP
    assert_api_error(c.get(f"/api/runs/{api_run.run_id}/exports/predictions_h7"), 404)


# ---------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------
def test_unknown_runs_jobs_and_routes_return_api_errors(api_run) -> None:
    c = api_run.client
    for url in ("/api/runs/nope", "/api/runs/nope/overview", "/api/runs/nope/forecasts", "/api/runs/nope/notes",
                "/api/runs/nope/backtest/trades", "/api/runs/nope/scenes/regime_space",
                "/api/runs/nope/exports/metrics", "/api/jobs/nope", "/api/jobs/nope/events", "/api/nothing-here"):
        body = assert_api_error(c.get(url), 404)
        assert body["error"]["title"]
    assert_api_error(c.delete("/api/runs"), 405)
    assert "is no longer loaded" in c.get("/api/runs/nope").json()["error"]["text"]


def test_unexpected_errors_are_reported_as_api_errors(api_run, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(result):
        raise RuntimeError(r"view exploded in C:\Users\someone\project")

    monkeypatch.setattr(views, "importance", boom)
    api_run.app.state.payloads.drop_run(api_run.run_id)
    client = TestClient(api_run.app, raise_server_exceptions=False)
    body = assert_api_error(client.get(f"/api/runs/{api_run.run_id}/importance"), 500)
    # Error details are off by default (the public site): a plain text, no exception, traceback or path.
    assert body["error"]["title"] == "Unexpected server error"
    assert body["error"]["text"] == UNEXPECTED_REQUEST_TEXT and body["error"]["details"] is None
    assert not any(word in s for s in _strings(body) for word in ("exploded", "Traceback", "RuntimeError", "Users"))


def test_error_details_are_shown_only_when_switched_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(cache, settings):
        raise RuntimeError("index exploded")

    monkeypatch.setattr(views, "runs_index", boom)
    for on in (False, True):
        settings = Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="synthetic",
                            error_details=on)
        client = TestClient(create_app(settings, dist_dir=tmp_path / "no_dist"), raise_server_exceptions=False)
        body = assert_api_error(client.get("/api/runs"), 500)
        if on:
            assert "RuntimeError: index exploded" in body["error"]["text"]
            assert "Traceback" in body["error"]["details"]
        else:
            assert body["error"]["text"] == UNEXPECTED_REQUEST_TEXT and body["error"]["details"] is None
    # AQRT_ERROR_DETAILS: only 1 / true / yes switch the details on.
    monkeypatch.setattr("src.settings._load_dotenv", lambda: None)
    monkeypatch.delenv("AQRT_ERROR_DETAILS", raising=False)
    assert get_settings().error_details is False
    assert Settings(cache_dir=Path("c"), artifact_dir=Path("a"), default_mode="market").error_details is False
    for value, expected in (("1", True), ("true", True), (" YES ", True), ("True", True), ("0", False),
                            ("false", False), ("on", False), ("", False), ("2", False)):
        monkeypatch.setenv("AQRT_ERROR_DETAILS", value)
        assert get_settings().error_details is expected, value


# ---------------------------------------------------------------------------------------
# Jobs with a stub pipeline: cache semantics, failures, busy rule, SSE
# ---------------------------------------------------------------------------------------
class CountingPipeline:
    """Replaces ``src.pipeline.run_research``: records every call, then returns a copy of the real
    result carrying the submitted configuration (or runs ``behaviour`` instead)."""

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
        out.run_id = f"{self.base.run_id}-stub{len(self.calls)}"
        out.manifest = {**self.base.manifest, "run_id": out.run_id, "config_hash": config.config_hash()}
        return out


def stub_app(api_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, behaviour=None, inline: bool = True,
             max_cached: int | None = None, error_details: bool = False):
    """An app whose pipeline is a counting stub installed as ``src.pipeline.run_research`` (the job
    manager looks the function up at call time)."""
    from src import pipeline as pipeline_module
    from src.api.jobs import run_inline

    stub = CountingPipeline(api_run.result, behaviour)
    monkeypatch.setattr(pipeline_module, "run_research", stub)
    settings = Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="synthetic",
                        error_details=error_details)
    app = create_app(settings, job_runner=run_inline if inline else None, dist_dir=tmp_path / "no_dist",
                     max_cached=max_cached)
    return app, TestClient(app), stub


def submit(client: TestClient, inputs: dict, action: str = "run"):
    return client.post("/api/runs", json={"inputs": inputs, "action": action})


def test_cache_semantics_run_retrain_refresh_and_lru(api_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, c, stub = stub_app(api_run, tmp_path, monkeypatch, max_cached=3)  # the smallest allowed cache
    assert app.state.cache.max_size == 3
    a = synthetic_inputs(c, synthetic_seed=11)
    first = submit(c, a)
    assert first.status_code == 202 and first.json()["status"] == "queued"
    job = wait_for_job(c, first.json()["job_id"])
    assert job["status"] == "succeeded" and len(stub.calls) == 1 and stub.calls[0]["refresh"] is False
    assert stub.calls[0]["cache"] is None  # synthetic data never use the market-data cache
    run_a = job["run_id"]

    again = submit(c, a)  # identical inputs: served from the cache, no pipeline call
    assert again.status_code == 200 and again.json()["status"] == "cached" and again.json()["run_id"] == run_a
    assert len(stub.calls) == 1

    retrain = submit(c, a, "retrain")
    assert retrain.status_code == 202
    assert wait_for_job(c, retrain.json()["job_id"])["status"] == "succeeded"
    assert len(stub.calls) == 2 and stub.calls[1]["refresh"] is False

    refresh = submit(c, a, "refresh")
    assert refresh.status_code == 202
    job = wait_for_job(c, refresh.json()["job_id"])
    assert len(stub.calls) == 3 and stub.calls[2]["refresh"] is True
    assert "regenerated the same series" in job["messages"][0]["text"]
    latest_a = job["run_id"]
    assert c.get(f"/api/runs/{run_a}").status_code == 404  # replaced by the recomputed result
    assert c.get(f"/api/runs/{latest_a}").status_code == 200

    for seed in (12, 13, 14):  # three more configurations evict the least recently used one (a)
        resp = submit(c, synthetic_inputs(c, synthetic_seed=seed))
        assert wait_for_job(c, resp.json()["job_id"])["status"] == "succeeded"
    index = M.RunsIndex.model_validate(c.get("/api/runs").json())
    assert len(index.cached) == 3 and latest_a not in [r.run_id for r in index.cached]
    assert index.cached[0].active and index.active_run_id == index.cached[0].run_id
    gone = assert_api_error(c.get(f"/api/runs/{latest_a}/overview"), 404)
    assert gone["error"]["text"] == (
        "This analysis is no longer loaded: the server keeps the 3 most recent results. It is still listed in Notes & "
        "downloads and its files are in the artifacts folder. Press Analyse with the same settings to recompute it "
        "(identical numbers).")
    assert len(stub.calls) == 6
    rerun = submit(c, a)  # evicted, so "run" computes again
    assert rerun.status_code == 202 and len(stub.calls) == 7
    wait_for_job(c, rerun.json()["job_id"])

    # Viewing an older cached run makes it the active (and most recently used) one.
    oldest = c.get("/api/runs").json()["cached"][-1]["run_id"]
    assert c.get(f"/api/runs/{oldest}").status_code == 200
    index = c.get("/api/runs").json()
    assert index["active_run_id"] == oldest and index["cached"][0]["run_id"] == oldest


def test_provider_failure_reports_advice_and_never_falls_back(api_run, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    from src.api.jobs import PROVIDER_ADVICE
    from src.data.errors import DataProviderError

    def fail(config, **kwargs):
        raise DataProviderError("Yahoo Finance could not be reached for AAPL (test).")

    app, c, stub = stub_app(api_run, tmp_path, monkeypatch, behaviour=fail)
    resp = submit(c, synthetic_inputs(c, mode="market", ticker="AAPL"))
    assert resp.status_code == 202
    job = M.Job.model_validate(wait_for_job(c, resp.json()["job_id"]))
    assert job.status == "failed" and job.run_id is None and job.message == "Research run failed"
    assert job.error.title == "The market-data provider failed"
    assert job.error.text == "Yahoo Finance could not be reached for AAPL (test)."
    assert job.error.extra == list(PROVIDER_ADVICE)
    assert "never switches to synthetic data on its own" in job.error.extra[1]
    assert "press Analyse" in job.error.extra[1] and "More settings" in job.error.extra[1]
    assert not any("Run research" in e for e in job.error.extra)  # the button is called "Analyse" now
    assert len(stub.calls) == 1 and stub.calls[0]["config"].data.mode == "market"  # no synthetic retry
    assert stub.calls[0]["cache"] is not None  # market mode uses the Parquet cache
    index = c.get("/api/runs").json()
    assert index["cached"] == [] and index["active_run_id"] is None


@pytest.mark.parametrize("exc_name, title", [
    ("TickerNotFoundError", "No data for this ticker"),
    ("InvalidTickerError", "Invalid ticker"),
    ("InsufficientHistoryError", "Not enough price history"),
    ("ResearchError", "The research run could not be completed"),
    ("RuntimeError", "Unexpected error"),
])
def test_failure_mapping(api_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_name: str, title: str) -> None:
    from src.data import errors

    exc_type = getattr(errors, exc_name, RuntimeError)

    def fail(config, **kwargs):
        raise exc_type("something specific went wrong")

    app, c, stub = stub_app(api_run, tmp_path, monkeypatch, behaviour=fail)
    job = wait_for_job(c, submit(c, synthetic_inputs(c)).json()["job_id"])
    assert job["status"] == "failed" and job["error"]["title"] == title
    if exc_name == "RuntimeError":
        # Unexpected: by default a plain text without the exception text or a traceback (the log has both).
        assert job["error"]["text"] == UNEXPECTED_RUN_TEXT and job["error"]["details"] is None
        assert "something specific went wrong" not in json.dumps(job)
    else:
        assert "something specific went wrong" in job["error"]["text"] and job["error"]["details"] is None
    if exc_name == "TickerNotFoundError":
        assert job["error"]["extra"] == ["Check the symbol. VolatilityLab never substitutes a different ticker."]


def test_unexpected_failures_show_details_only_when_switched_on(api_run, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(config, **kwargs):
        raise RuntimeError("something specific went wrong")

    app, c, stub = stub_app(api_run, tmp_path, monkeypatch, behaviour=fail, error_details=True)
    job = wait_for_job(c, submit(c, synthetic_inputs(c)).json()["job_id"])
    assert job["error"]["title"] == "Unexpected error"
    assert job["error"]["text"] == "An unexpected error stopped the research run (RuntimeError: something specific went wrong)."
    assert "Traceback" in job["error"]["details"]


def test_jobs_and_comparisons_that_cannot_start_say_so_plainly(tmp_path: Path) -> None:
    def broken_runner(task):
        raise RuntimeError(r"worker failed in C:\Users\someone\project")

    settings = Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="synthetic")
    c = TestClient(create_app(settings, job_runner=broken_runner, dist_dir=tmp_path / "no_dist"))
    resp = submit(c, synthetic_inputs(c))
    assert resp.status_code == 202, resp.text
    job = c.get(f"/api/jobs/{resp.json()['job_id']}").json()
    assert job["status"] == "failed" and job["error"]["text"] == UNEXPECTED_START_TEXT
    assert job["error"]["details"] is None
    resp = c.post("/api/watchlist", json={"tickers": ["SPY"], "inputs": synthetic_inputs(c)})
    assert resp.status_code == 202, resp.text
    batch = c.get(f"/api/watchlist/{resp.json()['batch_id']}").json()
    assert batch["status"] == "failed" and batch["message"] == UNEXPECTED_BATCH_START_TEXT
    assert not any("Users" in s or "worker failed" in s for s in _strings(job))
    assert not any("Users" in s or "worker failed" in s for s in _strings(batch))


def test_artifact_and_store_warnings_name_no_server_paths(api_run, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    # The artifacts "folder" is a file, so neither the artifacts nor the experiment store can be written.
    (tmp_path / "artifacts").write_text("not a folder", encoding="utf-8")
    app, c, stub = stub_app(api_run, tmp_path, monkeypatch)
    job = wait_for_job(c, submit(c, synthetic_inputs(c)).json()["job_id"])
    assert job["status"] == "succeeded"
    texts = [m["text"] for m in job["messages"]]
    assert ("The run finished, but its artifacts could not be written on the server. The downloads in Notes & "
            "downloads still work.") in texts
    assert "The run finished, but it could not be recorded in the experiment store." in texts
    assert not any(str(tmp_path) in s or tmp_path.as_posix() in s for s in _strings(job))


def test_failure_keeps_the_previous_run(api_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, c, stub = stub_app(api_run, tmp_path, monkeypatch)
    good = wait_for_job(c, submit(c, synthetic_inputs(c)).json()["job_id"])

    def fail(config, **kwargs):
        raise RuntimeError("boom")

    stub.behaviour = fail
    bad = wait_for_job(c, submit(c, synthetic_inputs(c, synthetic_seed=99)).json()["job_id"])
    assert bad["status"] == "failed"
    assert [m["text"] for m in bad["messages"]] == [
        "The views still show the previous analysis (SPY, synthetic demo data, next 5 trading days)."]
    assert not any(good["run_id"] in m["text"] for m in bad["messages"])  # plain words, no internal id
    assert c.get("/api/runs").json()["active_run_id"] == good["run_id"]


def blocking_behaviour(release: threading.Event, started: threading.Event, holder: dict):
    """Pipeline behaviour that reports progress, waits for ``release`` and then returns a result."""

    def slow(config, progress=None, **kwargs):
        if progress is not None:
            progress(0.5, "halfway there")
        started.set()
        assert release.wait(30)
        return holder["stub"].clone(config)

    return slow


def test_second_submission_while_running_is_busy(api_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release, started, holder = threading.Event(), threading.Event(), {}
    app, c, stub = stub_app(api_run, tmp_path, monkeypatch, behaviour=blocking_behaviour(release, started, holder),
                            inline=False)
    holder["stub"] = stub
    try:
        first = submit(c, synthetic_inputs(c))
        assert first.status_code == 202
        job_id = first.json()["job_id"]
        assert started.wait(10)
        assert c.get(f"/api/jobs/{job_id}").json()["status"] == "running"
        inputs = synthetic_inputs(c, synthetic_seed=21)
        t0 = time.perf_counter()
        second = submit(c, inputs)
        assert time.perf_counter() - t0 < 2.0  # answered at once, without waiting for the job
        assert second.status_code == 409, second.text
        body = M.RunResponse.model_validate(second.json())
        assert body.status == "busy" and body.job_id == job_id and body.messages
        assert body.messages[0].title == "An analysis is already in progress"
        assert body.messages[0].text == ("An analysis of SPY is still running (analyses run one at a time). Wait for "
                                         "it to finish, then try again. Nothing new was started.")
        assert job_id not in body.messages[0].text  # the id is in job_id, not in the plain text
        # Every action is refused while busy, including "run" of the configuration being computed.
        for action in ("run", "retrain", "refresh"):
            resp = submit(c, synthetic_inputs(c), action)
            assert resp.status_code == 409 and resp.json()["job_id"] == job_id, action
        assert len(stub.calls) == 1
    finally:
        release.set()
    assert wait_for_job(c, job_id)["status"] == "succeeded"
    third = submit(c, synthetic_inputs(c, synthetic_seed=21))
    assert third.status_code == 202
    assert wait_for_job(c, third.json()["job_id"])["status"] == "succeeded"


def test_live_server_streams_job_transitions_promptly(api_run, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Against a real uvicorn server (the TestClient buffers streams): job events arrive while the job
    is still running (no buffering, e.g. by the GZip middleware), a submission meanwhile is refused
    with 409 at once, and the transitions after the pipeline returns reach the stream promptly."""
    import httpx
    import uvicorn

    release, started, holder = threading.Event(), threading.Event(), {}
    app, c, stub = stub_app(api_run, tmp_path, monkeypatch, behaviour=blocking_behaviour(release, started, holder),
                            inline=False)
    holder["stub"] = stub
    inputs = synthetic_inputs(c)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, name="aqrt-test-uvicorn", daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15.0) as http:
            first = http.post("/api/runs", json={"inputs": inputs, "action": "run"})
            assert first.status_code == 202, first.text
            job_id = first.json()["job_id"]
            assert started.wait(10)
            events: list[tuple[float, dict]] = []
            released_at = None
            with http.stream("GET", f"/api/jobs/{job_id}/events", headers={"Accept-Encoding": "gzip"}) as resp:
                assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
                assert "content-encoding" not in resp.headers  # never compressed (compression buffers)
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    job = json.loads(line[len("data: "):])
                    events.append((time.monotonic(), job))
                    if released_at is None:
                        # The pipeline is still blocked: this event was streamed while the job runs.
                        assert job["status"] == "running" and job["message"] == "halfway there", job
                        t0 = time.perf_counter()
                        busy = http.post("/api/runs", json={"inputs": inputs, "action": "retrain"})
                        assert time.perf_counter() - t0 < 2.0
                        assert busy.status_code == 409 and busy.json()["job_id"] == job_id
                        released_at = time.monotonic()
                        release.set()
                    if job["status"] in ("succeeded", "failed"):
                        break
        assert released_at is not None and events[-1][1]["status"] == "succeeded" and events[-1][1]["run_id"]
        after = [t for t, _ in events if t > released_at]
        assert after and after[0] - released_at < 3.0, events  # the next transition arrives promptly
        statuses = [job["status"] for _, job in events]
        assert statuses == sorted(statuses, key=["queued", "running", "succeeded"].index)
    finally:
        release.set()
        server.should_exit = True
        thread.join(15)
    assert not thread.is_alive()


def parse_sse(text: str) -> tuple[list[dict], list[str]]:
    events, comments = [], []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
            elif line.startswith(":"):
                comments.append(line)
    return events, comments


def test_job_events_stream_until_the_job_finishes(api_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release, started, holder = threading.Event(), threading.Event(), {}
    app, c, stub = stub_app(api_run, tmp_path, monkeypatch, behaviour=blocking_behaviour(release, started, holder),
                            inline=False)
    holder["stub"] = stub
    job_id = submit(c, synthetic_inputs(c)).json()["job_id"]
    assert started.wait(10)
    timer = threading.Timer(0.8, release.set)
    timer.start()
    try:
        resp = c.get(f"/api/jobs/{job_id}/events")  # the test client returns once the stream has ended
    finally:
        release.set()
        timer.cancel()
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    events, _ = parse_sse(resp.text)
    assert len(events) >= 2
    for e in events:
        M.Job.model_validate(e)
    assert any(e["status"] == "running" and e["progress"] == 0.5 and e["message"] == "halfway there" for e in events)
    assert events[-1]["status"] == "succeeded" and events[-1]["run_id"]
    # A finished job streams its final state once and ends.
    events, _ = parse_sse(c.get(f"/api/jobs/{job_id}/events").text)
    assert len(events) == 1 and events[0]["status"] == "succeeded"
