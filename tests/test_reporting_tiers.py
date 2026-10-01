"""Reporting for every analysis tier (full / short-history / basic) and every listing currency.

Results come from the REAL pipeline on deterministic data (few runs, cached per module):

* ``short_result`` -- synthetic SPY from 2022-06-01 (about 1,130 sessions: a short-history analysis);
* ``basic_result`` -- synthetic NEWCO from 2025-09-01 (about 280 sessions: a basic analysis);
* ``gbp_result``   -- a market-mode basic analysis of "VOD.L" whose provider reports GBp (pence),
  served by a frame provider (the tier and currency paths of the loader and of reporting);
* the full analysis is ``tests.test_reporting.build_result(20)`` (shared, cached per session).

Components a short history may lack (regimes, importance, backtest) are removed from a copy of
the short result, so every "not included" path is exercised without extra pipeline runs. Expected
values are taken from the pipeline's own objects (``result.basic``, ``result.tier_info``,
``result.effective_config``) or recomputed here; every produced text is checked for advice and
trading-instruction language.
"""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import math
import re
import sqlite3
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ResearchConfig
from src.data.providers import MarketDataProvider, SyntheticProvider
from src.pipeline import ResearchResult, run_research
from src.reporting import exports as ex
from src.reporting import glance as G
from src.reporting import markdown as mdh
from src.reporting.artifacts import SYNTHETIC_MARKER, save_run_artifacts
from src.reporting.manifest import MANIFEST_VERSION, build_manifest
from src.reporting.narrative import (
    QUESTIONS,
    hypotheses_and_future_work,
    measured_findings,
    ml_vs_baselines_verdict,
    research_notes,
)
from src.reporting.report import BASIC_REPORT_SECTIONS, REPORT_SECTIONS, generate_markdown_report
from src.reporting.store import SUMMARY_COLUMNS, ExperimentStore
from src.reporting.summary import (
    BASIC_CARD_KEYS,
    GROUP_DATA,
    GROUP_TIER,
    NO_MODEL_LABEL,
    SHORT_CAVEAT,
    SIMPLE_ESTIMATE_LABEL,
    WARNING_GROUP_KEYS,
    classify_warning,
    overview_cards,
    plain_text_summary,
    status_strip,
    warning_groups,
)
from tests.test_reporting import _check_tables, build_result

TODAY = date(2026, 9, 29)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TYPES_TS = PROJECT_ROOT / "web" / "src" / "api" / "types.ts"
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
FULL_CARD_KEYS = ["latest_close", "latest_return", "trailing_rv", "forecast_vol", "forecast_interval", "regime",
                  "oos_performance"]
GBP_META = {"currency": "GBp", "exchange": "LSE", "instrument_type": "EQUITY",
            "exchange_timezone": "Europe/London", "trading_period_start": None, "trading_period_end": None}


# ---------------------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------------------
class FrameProvider(MarketDataProvider):
    """Market-mode provider serving fixed frames with provider metadata (like Yahoo Finance's)."""

    name = "frameprov"
    is_synthetic = False
    adjustment = "test frames"
    reports_metadata = True

    def __init__(self, frames: dict[str, pd.DataFrame], metadata: dict[str, dict]) -> None:
        self.frames = frames
        self.metadata = metadata

    def version(self) -> str:
        return "frames 1.0"

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        f = self.frames[ticker]
        f = f.loc[(f.index >= pd.Timestamp(start)) & (f.index <= pd.Timestamp(end))].copy()
        f.attrs["notes"] = []
        f.attrs["provider_metadata"] = dict(self.metadata[ticker])
        return f


def _synthetic(ticker: str, start: str, horizon: int = 20) -> ResearchResult:
    cfg = ResearchConfig(horizon=horizon).with_updates(
        data={"mode": "synthetic", "ticker": ticker, "start": start, "end": "2026-09-29"})
    return run_research(cfg, today=TODAY)


@pytest.fixture(scope="module")
def full_result() -> ResearchResult:
    return build_result(20)


@pytest.fixture(scope="module")
def short_result() -> ResearchResult:
    return _synthetic("SPY", "2022-06-01")


@pytest.fixture(scope="module")
def basic_result() -> ResearchResult:
    return _synthetic("NEWCO", "2025-09-01")


@pytest.fixture(scope="module")
def gbp_result() -> ResearchResult:
    frame = SyntheticProvider(7).fetch("VOD.L", date(2016, 1, 1), date(2026, 6, 30)).iloc[-300:]
    provider = FrameProvider({"VOD.L": frame}, {"VOD.L": GBP_META})
    cfg = ResearchConfig().with_updates(data={"mode": "market", "ticker": "VOD.L", "benchmark": None,
                                              "start": "2000-01-03", "end": "2026-06-30"})
    return run_research(cfg, provider=provider, today=TODAY)


@pytest.fixture(scope="module")
def short_missing(short_result: ResearchResult) -> ResearchResult:
    """The short result without regimes, importance and backtest (what a shorter history can lack)."""
    out = copy.copy(short_result)
    out.regimes = None
    out.importance = None
    out.backtest = None
    out.notes = [*short_result.notes,
                 "Market regimes are not included: the regime model needs 253 sessions with complete regime inputs, "
                 "and its 252-session drawdown input needs a year of history first (about 504 sessions in total); "
                 "SPY has 200 such sessions."]
    out.warnings = [*short_result.warnings,
                    "Feature importance not available: too few holdout rows for block permutation",
                    "Backtest not available in this short-history analysis: too few out-of-sample forecasts"]
    out.manifest = build_manifest(out)
    return out


def as_gbp(result: ResearchResult) -> ResearchResult:
    """Copy of a synthetic result flagged as a market run listed in GBp (for formatting paths)."""
    out = copy.copy(result)
    out.data_meta = dataclasses.replace(result.data_meta, is_synthetic=False, provider="testprovider", **GBP_META)
    out.run_id = result.run_id.replace("-SYN-", "-MKT-")
    out.manifest = build_manifest(out)
    return out


def ts_fields(interface: str) -> set[str]:
    """Field names of ``export interface <interface>`` in web/src/api/types.ts (the contract)."""
    text = TYPES_TS.read_text(encoding="utf-8")
    m = re.search(r"export interface " + re.escape(interface) + r"\b[^{]*\{(.*?)\n\}", text, re.S)
    assert m, interface
    return set(re.findall(r"^\s{2}(\w+)\??:", m.group(1), re.M))


def all_texts(result: ResearchResult) -> list[str]:
    """Every reader-facing string reporting produces for a run (cards, notes, report, glance, ...)."""
    out: list[str] = []
    for c in overview_cards(result):
        out += [c.label, c.value, c.sub, c.help]
    out += [status_strip(result)["latest_model_note"]]
    out += [w for items in warning_groups(result).values() for w in items]
    out += [a for _, a in research_notes(result)]
    out += measured_findings(result) + hypotheses_and_future_work(result)
    out += [plain_text_summary(result), generate_markdown_report(result), ex.readme_text(result)]
    out += G.glance_texts(G.build_glance(result))
    return out


# ---------------------------------------------------------------------------------------
# Money in the listing currency
# ---------------------------------------------------------------------------------------
def test_money_uses_the_currency_code_and_pence_wording() -> None:
    assert mdh.fmt_money(1234.5, "USD") == "$1,234.50" and mdh.fmt_money(-3.2, "USD") == "-$3.20"
    assert mdh.fmt_money(122.7, "GBp") == "122.70 pence" and mdh.fmt_money(122.7, "GBp", short=True) == "122.70p"
    assert mdh.fmt_money(122.7, "GBX") == "122.70 pence"
    assert mdh.fmt_money(5.5, "EUR") == "5.50 EUR" and mdh.fmt_money(2845.4, "JPY") == "2,845 JPY"
    assert mdh.fmt_money(10.0, "ZAc") == "10.00 South African cents" and mdh.fmt_money(10, "ZAc", short=True) == "10.00 ZAc"
    assert mdh.fmt_money(10.0, "GBP") == "10.00 GBP"          # pounds are not pence: case matters
    assert mdh.fmt_money(7.0, None) == "7.00 in unknown currency units" and mdh.fmt_money(7.0, None, short=True) == "7.00"
    assert mdh.fmt_money(7.0, "USD", synthetic=True) == "7.00 in simulated price units"
    assert mdh.fmt_money(float("nan"), "USD") == mdh.NA
    for code in ("GBp", "EUR", "JPY", "INR", "ZAc", None):
        assert "$" not in mdh.fmt_money(99.0, code) and "$" not in mdh.fmt_money(99.0, code, short=True)
    assert mdh.currency_label("GBp") == "GBp (British pence, 1/100 of a pound)"
    assert mdh.currency_label("USD") == "USD" and mdh.currency_label("INR") == "INR"
    assert mdh.currency_label(None) == "not reported by the provider"
    assert mdh.currency_label("USD", synthetic=True) == "simulated price units"


# ---------------------------------------------------------------------------------------
# The pipeline runs used here
# ---------------------------------------------------------------------------------------
def test_fixture_tiers(full_result, short_result, basic_result, gbp_result) -> None:
    assert (full_result.tier, short_result.tier, basic_result.tier, gbp_result.tier) == (
        "full", "short", "basic", "basic")
    assert gbp_result.data_meta.currency == "GBp" and gbp_result.data_meta.exchange == "LSE"
    assert not gbp_result.is_synthetic and basic_result.is_synthetic
    assert short_result.regimes is not None and short_result.backtest is not None


# ---------------------------------------------------------------------------------------
# Manifest and experiment store
# ---------------------------------------------------------------------------------------
def test_manifest_basic(basic_result, gbp_result) -> None:
    for r in (basic_result, gbp_result):
        m = r.manifest
        json.dumps(m, allow_nan=False)
        b = r.basic
        assert m["manifest_version"] == MANIFEST_VERSION == "1.1"
        assert m["tier"] == "basic" and m["tier_label"] == "Basic analysis" and m["tier_info"] == r.tier_info
        assert m["forecasts"] == {} and m["regimes"] is None and m["importance"] is None and m["backtest"] is None
        assert m["effective_config"] is None and m["effective_config_hash"] == r.config.config_hash()
        assert m["config"] == r.config.to_dict() and m["config_hash"] == r.config.config_hash()
        assert set(m["not_included"]) == {"forecasts", "forecast_intervals", "out_of_sample_evaluation", "regimes",
                                          "importance", "backtest"}
        assert m["features"]["names"] == [] and m["features"]["warmup_sessions"] is None
        mb = m["basic"]
        assert mb["ewma_vol"] == b.ewma_vol and mb["hist_vol"] == b.hist_vol and mb["last_close"] == b.last_close
        assert mb["typical_move_pct"] == b.typical_move_pct and mb["typical_moves"] == {
            str(k): v for k, v in b.typical_moves.items()}
        assert mb["realized_vol"] == {str(k): v for k, v in b.realized_vol.items()}
        assert mb["ewma_percentile"] == b.ewma_percentile and mb["median_vol"] == b.median_vol
        assert mb["vol_history"]["n"] == len(b.vol_history)
        assert "not tested" in m["research_question"].lower()
    assert gbp_result.manifest["data"]["currency"] == "GBp" and gbp_result.manifest["basic"]["currency"] == "GBp"
    assert gbp_result.manifest["data"]["exchange"] == "LSE"
    assert gbp_result.manifest["data"]["instrument_type"] == "EQUITY"
    assert basic_result.manifest["data"]["currency"] is None and basic_result.manifest["basic"]["currency"] is None


def test_manifest_short_records_the_profile(short_result) -> None:
    m = short_result.manifest
    eff = short_result.effective_config
    assert m["tier"] == "short" and m["tier_info"] == short_result.tier_info
    assert m["effective_config"] == eff.to_dict() and m["effective_config_hash"] == eff.config_hash()
    assert ResearchConfig.from_dict(m["effective_config"]) == eff
    assert m["config"] == short_result.config.to_dict() and m["config_hash"] == short_result.config.config_hash()
    assert m["features"]["warmup_sessions"] == eff.features.warmup == 60      # the warm-up the models used
    assert m["basic"] is None and m["not_included"] == {}
    assert "short-history" in m["research_question"]


def test_manifest_full_is_unchanged_apart_from_additions(full_result) -> None:
    m = full_result.manifest
    assert m["tier"] == "full" and m["effective_config"] is None and m["basic"] is None and m["not_included"] == {}
    assert m["effective_config_hash"] == m["config_hash"] == full_result.config.config_hash()
    assert m["features"]["warmup_sessions"] == full_result.config.features.warmup
    assert m["research_question"].endswith("than simple historical-volatility and EWMA baselines?")
    assert m["regimes"]["n_states"] == full_result.regimes.n_states and m["backtest"]["start"]


def test_manifest_short_without_components(short_missing) -> None:
    m = short_missing.manifest
    json.dumps(m, allow_nan=False)
    assert m["regimes"] is None and m["importance"] is None and m["backtest"] is None
    assert "Market regimes are not included" in m["not_included"]["regimes"]
    assert m["not_included"]["backtest"].startswith("Backtest not available")
    assert m["not_included"]["importance"].startswith("Feature importance not available")


def test_store_records_tier_and_currency(tmp_path, full_result, short_result, gbp_result) -> None:
    store = ExperimentStore(tmp_path / "exp.sqlite")
    for r in (full_result, short_result, gbp_result):
        store.record_run(r.manifest)
    runs = store.list_runs().set_index("run_id")
    assert runs.loc[full_result.run_id, "tier"] == "full" and runs.loc[short_result.run_id, "tier"] == "short"
    assert runs.loc[gbp_result.run_id, "tier"] == "basic" and runs.loc[gbp_result.run_id, "currency"] == "GBp"
    assert pd.isna(runs.loc[gbp_result.run_id, "model"])                    # a basic analysis fits no model
    assert pd.isna(runs.loc[gbp_result.run_id, "holdout_qlike_ml"])
    assert store.get_manifest(gbp_result.run_id)["basic"]["ewma_vol"] == gbp_result.basic.ewma_vol


def test_store_migrates_a_version_1_database(tmp_path, full_result) -> None:
    path = tmp_path / "old.sqlite"
    old_cols = [c for c in SUMMARY_COLUMNS if c not in ("tier", "currency")]
    with sqlite3.connect(path) as conn:
        conn.execute(f"CREATE TABLE runs ({', '.join(c + ' TEXT' for c in old_cols)}, manifest_json TEXT)")
        conn.execute("INSERT INTO runs (run_id, created_at, ticker) VALUES ('old-run', '2026-01-01T00:00:00Z', 'SPY')")
    conn.close()
    store = ExperimentStore(path)                   # adds the new columns in place
    store.record_run(full_result.manifest)
    runs = store.list_runs().set_index("run_id")
    assert runs.loc["old-run", "tier"] == "full" and runs.loc[full_result.run_id, "tier"] == "full"
    with sqlite3.connect(path) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(runs)")]
    conn.close()
    assert {"tier", "currency"} <= set(cols)


# ---------------------------------------------------------------------------------------
# Status strip, cards, warning groups, plain-text summary
# ---------------------------------------------------------------------------------------
def test_status_strip_matches_the_contract_for_every_tier(full_result, short_result, basic_result,
                                                          gbp_result) -> None:
    fields = ts_fields("StatusStrip")
    for r in (full_result, short_result, basic_result, gbp_result):
        s = status_strip(r)
        assert set(s) == fields, set(s) ^ fields
        assert s["tier"] == r.tier and s["tier_label"] == r.tier_info["label"]
    b = status_strip(basic_result)
    assert b["training_cutoff"] is None and b["calibration_start"] is None and b["holdout_start"] is None
    assert b["model_label"] == NO_MODEL_LABEL and "no machine-learning model" in b["latest_model_note"]
    assert b["currency"] is None and b["exchange"] is None               # synthetic: no listing
    g = status_strip(gbp_result)
    assert (g["currency"], g["exchange"], g["instrument_type"]) == ("GBp", "LSE", "EQUITY")
    assert "less reliable" in status_strip(short_result)["latest_model_note"]
    assert "Short-history" not in status_strip(full_result)["latest_model_note"]


def test_basic_cards_are_what_can_be_computed(basic_result, gbp_result) -> None:
    for r in (basic_result, gbp_result):
        cards = {c.key: c for c in overview_cards(r)}
        b = r.basic
        assert list(cards) == list(BASIC_CARD_KEYS)
        expected_badge = "SIMULATED" if r.is_synthetic else "OBSERVED"
        assert {c.badge for c in cards.values()} == {expected_badge}             # nothing labelled FORECAST
        assert cards["latest_close"].raw == b.last_close == float(r.prices["raw_close"].iloc[-1])
        assert cards["latest_return"].raw == pytest.approx(b.latest_return, rel=1e-12)
        assert cards["trailing_rv"].raw == b.realized_vol[20]
        assert cards["trailing_rv"].details["windows"] == {str(k): v for k, v in b.realized_vol.items()}
        assert cards["simple_estimate"].raw == b.ewma_vol
        assert cards["simple_estimate"].value == f"{b.ewma_vol * 100:.1f}%"
        assert "not a tested forecast" in cards["simple_estimate"].sub
        assert cards["simple_estimate"].details["source_label"] == SIMPLE_ESTIMATE_LABEL
        assert cards["typical_move"].raw == b.typical_move_pct
        assert cards["typical_move"].value == f"±{b.typical_move_pct * 100:.1f}%"
        assert cards["typical_move"].raw == pytest.approx(b.ewma_vol * math.sqrt(20 / 252), rel=1e-12)
        assert cards["vs_history"].raw == b.ewma_percentile
        assert cards["vs_history"].value == G.VOL_LEVEL_LABELS[G.classify_vol_level(b.ewma_percentile)]
        assert f"{math.floor(b.ewma_percentile)}% of {len(b.vol_history):,} readings" in cards["vs_history"].sub
    gbp = {c.key: c for c in overview_cards(gbp_result)}
    close = gbp_result.basic.last_close
    assert gbp["latest_close"].value == f"{close:,.2f}p" and gbp["latest_close"].details["currency"] == "GBp"
    assert "Price in GBp (British pence, 1/100 of a pound)" in gbp["latest_close"].sub.split("\n")
    assert f"±{abs(gbp_result.basic.typical_move_price):,.2f} pence" in gbp["typical_move"].sub
    syn = {c.key: c for c in overview_cards(basic_result)}
    assert syn["latest_close"].value == f"{basic_result.basic.last_close:,.2f}"      # simulated units, no symbol
    assert "simulated price units" in syn["typical_move"].sub


def test_short_cards_carry_the_caveat_and_explain_missing_components(short_result, short_missing) -> None:
    cards = {c.key: c for c in overview_cards(short_result)}
    assert list(cards) == FULL_CARD_KEYS
    assert f"{SHORT_CAVEAT} (short history)" in cards["oos_performance"].sub.split("\n")
    assert "less reliable" in cards["oos_performance"].help and SHORT_CAVEAT in cards["forecast_vol"].help
    missing = {c.key: c for c in overview_cards(short_missing)}
    assert missing["regime"].value == "Not included" and missing["regime"].raw is None
    assert "Market regimes are not included" in missing["regime"].help


def test_full_cards_keep_their_values(full_result) -> None:
    cards = {c.key: c for c in overview_cards(full_result)}
    assert list(cards) == FULL_CARD_KEYS
    assert SHORT_CAVEAT not in cards["oos_performance"].sub
    close = float(full_result.prices["raw_close"].iloc[-1])
    assert cards["latest_close"].value == f"{close:,.2f}"                  # synthetic: no currency symbol
    usd = {c.key: c for c in overview_cards(_with_currency(full_result, "USD"))}
    assert usd["latest_close"].value == f"${close:,.2f}"
    gbp = {c.key: c for c in overview_cards(as_gbp(full_result))}
    assert gbp["latest_close"].value == f"{close:,.2f}p"


def _with_currency(result: ResearchResult, currency: str) -> ResearchResult:
    out = copy.copy(result)
    out.data_meta = dataclasses.replace(result.data_meta, is_synthetic=False, currency=currency)
    return out


def test_warning_groups_per_tier(full_result, short_result, basic_result, short_missing) -> None:
    for r in (full_result, short_result, basic_result, short_missing):
        groups = warning_groups(r)
        assert tuple(groups) == WARNING_GROUP_KEYS and WARNING_GROUP_KEYS[0] == GROUP_TIER
        flat = [w for items in groups.values() for w in items]
        assert len(flat) == len(set(flat))
        for w in r.warnings:
            assert flat.count(w) == 1, w
    assert warning_groups(full_result)[GROUP_TIER] == []
    short_tier = warning_groups(short_result)[GROUP_TIER]
    assert len(short_tier) == 1 and short_tier[0].startswith("Short-history analysis: SPY has")
    assert "less reliable" in short_tier[0]
    basic_tier = warning_groups(basic_result)[GROUP_TIER]
    assert basic_tier[0].startswith("Basic analysis: no machine-learning model could be tested honestly")
    assert any("Market regimes are not included" in w for w in warning_groups(short_missing)[GROUP_TIER])
    # volume, tier and listing-currency notes land in the right groups
    assert classify_warning("Volume data are missing for ZVOL.L, so volume-based inputs were left out (x).") == GROUP_DATA
    assert classify_warning("Full analysis not possible with these data: rv_60 missing") == GROUP_TIER
    assert classify_warning("Model inputs: volume_z_20 has no values") == GROUP_TIER
    # a cached run's note ("... Sessions completed after that time are not included ...") is not a
    # missing analysis component: a full analysis loaded from the cache keeps an empty tier group
    cached = copy.copy(full_result)
    cached.notes = [*full_result.notes, "Loaded from the local cache; originally downloaded at 2026-09-30T00:00:00+00:00 "
                    "(UTC). Sessions completed after that time are not included - use 'Refresh data' to download again."]
    assert warning_groups(cached)[GROUP_TIER] == []
    assert "**Not included.**" not in dict(research_notes(cached))["What are the limitations?"]
    noted = copy.copy(basic_result)
    note = "The provider did not report the listing currency of NEWCO, so prices are shown without a currency."
    noted.data_meta = dataclasses.replace(basic_result.data_meta, notes=[*basic_result.data_meta.notes, note])
    assert note in warning_groups(noted)[GROUP_DATA]


def test_plain_text_summary_per_tier(full_result, short_result, basic_result, gbp_result, short_missing) -> None:
    full = plain_text_summary(full_result)
    assert "Analysis tier: Full analysis | Prices: simulated price units" in full
    short = plain_text_summary(short_result)
    assert "Analysis tier: Short-history analysis" in short and "SHORT-HISTORY ANALYSIS (less reliable" in short
    basic = plain_text_summary(basic_result)
    b = basic_result.basic
    assert "BASIC ANALYSIS - no machine-learning model" in basic and "Latest forecast" not in basic
    assert f"EWMA (lambda 0.94) {b.ewma_vol * 100:.1f}%" in basic and "Not included:" in basic
    gbp = plain_text_summary(gbp_result)
    assert "Currency: GBp (British pence, 1/100 of a pound); exchange: LSE; type: EQUITY" in gbp
    assert f"{gbp_result.basic.last_close:,.2f} pence" in gbp and "$" not in gbp
    missing = plain_text_summary(short_missing)
    assert "Regime: not included" in missing and "Backtest: not available" in missing


# ---------------------------------------------------------------------------------------
# Research notes, findings, hypotheses
# ---------------------------------------------------------------------------------------
def test_basic_research_notes_say_what_was_not_tested(basic_result) -> None:
    notes = research_notes(basic_result)
    assert [q for q, _ in notes] == list(QUESTIONS)
    answers = dict(notes)
    assert answers["Did ML beat simple baselines?"].startswith("Not tested: basic analysis — no machine-learning model")
    assert "558" in answers["Did ML beat simple baselines?"]
    assert answers["In which periods did it struggle?"].startswith("Not tested:")
    assert answers["How sensitive were results to costs?"].startswith("Not tested:")
    assert ml_vs_baselines_verdict(basic_result) == "Not tested"
    b = basic_result.basic
    assert f"{b.ewma_vol * 100:.1f}%" in answers["What exactly is being predicted?"]
    assert "Nothing is forecast by a tested model" in answers["What exactly is being predicted?"]
    assert all(len(a.strip()) > 80 for _, a in notes)


def test_basic_findings_are_measured(basic_result, gbp_result) -> None:
    for r in (basic_result, gbp_result):
        findings = measured_findings(r)
        assert findings and all(DATE_RE.search(f) and re.search(r"\d+\.\d+|\d{2,}", f) for f in findings)
        b = r.basic
        assert any(f"EWMA (λ = 0.94) {b.ewma_vol * 100:.1f}%" in f for f in findings)
        assert any(f"±{b.typical_move_pct * 100:.1f}%" in f for f in findings)
        assert all(h.startswith("Future work: ") for h in hypotheses_and_future_work(r))
    assert any("pence" in f for f in measured_findings(gbp_result))
    assert all(f.startswith("[SYNTHETIC DEMO DATA] ") for f in measured_findings(basic_result))


def test_short_notes_and_findings_carry_the_caveat(short_result) -> None:
    answers = dict(research_notes(short_result))
    beat = answers["Did ML beat simple baselines?"]
    assert beat.split(" ")[0].rstrip(",") in {"Yes", "Partly", "No"}
    assert f"**{SHORT_CAVEAT}.**" in beat
    assert "Short history" in answers["What are the limitations?"]
    assert "dist_ma_200" in answers["Why were these features and models selected?"]
    assert "**Tuning on development data only.**" not in answers["How was leakage prevented?"]   # tune=False
    findings = measured_findings(short_result)
    assert findings[0].startswith("[SYNTHETIC DEMO DATA] Short-history analysis of")
    assert any(h.startswith("Future work: rerun as a full analysis") for h in hypotheses_and_future_work(short_result))


def test_short_notes_without_components(short_missing) -> None:
    answers = dict(research_notes(short_missing))
    assert answers["How sensitive were results to costs?"].startswith("Not tested:")
    assert "Not included in this analysis" in answers["How was leakage prevented?"]
    assert "Regime identity drift" not in answers["What are the limitations?"]
    findings = measured_findings(short_missing)
    assert not any("Simulated backtest" in f or "regime-model fits" in f for f in findings)
    hypotheses_and_future_work(short_missing)       # must not fail without a backtest


# ---------------------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------------------
def _headings(md: str, sections) -> None:
    positions = [md.index(f"## {i}. {name}") for i, name in enumerate(sections, start=1)]
    assert positions == sorted(positions)


def test_report_states_the_tier_at_the_top(full_result, short_result, basic_result) -> None:
    for r, head in ((full_result, "> **Analysis tier: Full analysis.**"),
                    (short_result, "> **Analysis tier: Short-history analysis (less reliable: fewer test points).**"),
                    (basic_result, "> **Analysis tier: Basic analysis (no machine-learning model).**")):
        md = generate_markdown_report(r)
        assert head in md and md.index(head) < md.index("## 1. Run metadata")
        assert r.tier_info["explanation"] in md
        assert "| Analysis tier | " + r.tier_info["label"] + " |" in md
        _check_tables(md)
    # the next-tier hint: these synthetic histories start at the chosen start date, so more data exist
    # and the honest advice is an earlier start date (not "more months of trading history")
    for r in (short_result, basic_result):
        md = generate_markdown_report(r)
        assert "An earlier start date would allow" in md and "more month" not in md
    assert "more month" not in generate_markdown_report(full_result)


def test_short_report(short_result, short_missing) -> None:
    md = generate_markdown_report(short_result)
    assert md.split("\n")[2].startswith("# SYNTHETIC DEMO DATA — VolatilityLab research report: SPY (20-session horizon, "
                                        "short-history analysis)")
    _headings(md, REPORT_SECTIONS)
    assert "**Short-history profile (less reliable: fewer test points).**" in md
    assert "minimum training 252 rows (configured 504)" in md
    assert "Tuning.** Off" in md                                   # the profile's setting, not the user's
    assert "Money values (capital, costs) are in simulated price units." in md
    missing = generate_markdown_report(short_missing)
    _headings(missing, REPORT_SECTIONS)
    _check_tables(missing)
    assert "## 7. Market regimes\n\nNot included in this short-history analysis. Market regimes are not included" in missing
    assert "## 9. Backtest\n\nNot available in this short-history analysis" in missing


def test_basic_report(basic_result, gbp_result) -> None:
    md = generate_markdown_report(basic_result)
    lines = [ln for ln in md.split("\n") if ln.strip()]
    assert "SYNTHETIC DEMO DATA" in lines[0] and "SYNTHETIC DEMO DATA" in lines[-1]
    _headings(md, BASIC_REPORT_SECTIONS)
    headings = re.findall(r"^## \d+\. (.+)$", md, re.M)
    assert headings == list(BASIC_REPORT_SECTIONS)                 # no forecast / regime / importance / backtest
    assert "Holdout losses" not in md and "Latest forecast" not in md
    b = basic_result.basic
    assert f"| EWMA (λ = 0.94) | {b.ewma_vol * 100:.1f}% | SIMPLE ESTIMATE |" in md
    assert "Not tested: basic analysis" in md and "## 7. Not included, and why" in md
    assert "| 20 sessions (selected) |" in md
    _check_tables(md)
    gmd = generate_markdown_report(gbp_result)
    _check_tables(gmd)
    assert gmd.split("\n", 1)[0] == "# VolatilityLab research report: VOD.L (basic analysis, 20-session horizon)"
    assert "| Listing currency | GBp (British pence, 1/100 of a pound) |" in gmd and "| Exchange | LSE |" in gmd
    assert "pence" in gmd and "$" not in gmd


def test_report_backtest_money_uses_the_listing_currency(full_result) -> None:
    usd = generate_markdown_report(_with_currency(full_result, "USD"))
    gbp = generate_markdown_report(as_gbp(full_result))
    costs = full_result.backtest.metrics_net.loc["vt_ml", "total_costs"]
    assert full_result.backtest.metrics_display["net"].loc["vt_ml", "total_costs"] in usd   # "$..." for USD
    assert f"{costs:,.2f}p" in gbp and "Money values (capital, costs) are in the listing currency: GBp" in gbp
    assert "$" not in gbp


# ---------------------------------------------------------------------------------------
# Exports and artifacts
# ---------------------------------------------------------------------------------------
def test_basic_exports(basic_result, gbp_result) -> None:
    files = ex.export_files(basic_result)
    bases = ["basic_analysis", "basic_summary", "price_summary", "config", "manifest", "report"]
    assert list(files) == [ex.export_filename(basic_result, b, e) for b, e in zip(
        bases, ["csv", "json", "csv", "json", "json", "md"])]
    b = basic_result.basic
    data = ex.basic_analysis_csv(basic_result)
    head = data.decode("utf-8").split("\n")
    assert head[0] == ex.SYNTHETIC_CSV_LINE and head[1] == f"# run_id={basic_result.run_id}"
    assert "analysis_tier=basic" in head[2] and "currency=simulated price units" in head[2]
    assert head[3].startswith("# BASIC ANALYSIS — no machine-learning model")
    back = ex.read_export_csv(data)
    assert len(back) == len(b.estimates)
    for col in b.estimates.columns:                                   # bit-identical round trip
        np.testing.assert_array_equal(back[col].to_numpy(dtype=float), b.estimates[col].to_numpy(dtype=float))
    for h, move in b.typical_moves.items():
        assert back[f"typical_move_h{h}"].iloc[-1] == pytest.approx(move, rel=1e-15)
    ret = back["simple_return"].iloc[-1]
    assert ret == pytest.approx(b.latest_return, rel=1e-12)
    summary = json.loads(ex.basic_summary_json(gbp_result))
    gb = gbp_result.basic
    assert summary["analysis_tier"] == gbp_result.tier_info and summary["data_mode"] == "market"
    assert (summary["currency"], summary["last_close"], summary["ewma_vol"]) == ("GBp", gb.last_close, gb.ewma_vol)
    assert summary["typical_moves"] == {str(k): v for k, v in gb.typical_moves.items()}
    assert summary["source_label"] == SIMPLE_ESTIMATE_LABEL
    ps = ex.read_export_csv(ex.price_summary_csv(gbp_result)).set_index("measure")
    assert float(ps.loc["last_reported_close", "value"]) == gb.last_close
    assert ps.loc["last_reported_close", "unit"] == "GBp" and int(float(ps.loc["sessions", "value"])) == gb.n_sessions


def test_basic_bundle_readme_explains_what_is_left_out(basic_result) -> None:
    data = ex.bundle_zip(basic_result)
    zf = zipfile.ZipFile(io.BytesIO(data))
    files = ex.export_files(basic_result)
    assert zf.namelist() == ["README.txt", *files] and ex.bundle_zip(basic_result) == data
    readme = zf.read("README.txt").decode("utf-8")
    assert "Analysis tier: Basic analysis" in readme and "Not included in this bundle, and why:" in readme
    assert "Out-of-sample predictions, the latest model forecast, model-comparison metrics" in readme
    assert "Backtest files: a basic analysis has no backtest" in readme
    assert "Backtest files contain SIMULATED results" not in readme
    missing = ex.unavailable_exports(basic_result)
    assert set(missing) >= {"predictions", *ex.MODEL_EXPORT_BASES, *ex.BACKTEST_EXPORT_BASES}


def test_unavailable_exports_raise_a_plain_error(basic_result, short_missing, full_result) -> None:
    for fn in (ex.predictions_csv, ex.latest_forecast_json, ex.metrics_csv, ex.per_fold_csv, ex.per_year_csv,
               ex.trades_csv, ex.equity_csv, ex.backtest_metrics_csv):
        with pytest.raises(ex.ExportUnavailableError, match="basic analysis has no model"):
            fn(basic_result)
    for fn in (ex.trades_csv, ex.equity_csv, ex.backtest_metrics_csv):
        with pytest.raises(ex.ExportUnavailableError, match="has no backtest"):
            fn(short_missing)
    with pytest.raises(ex.ExportUnavailableError):
        ex.basic_analysis_csv(full_result)
    assert set(ex.unavailable_exports(full_result)) == set(ex.BASIC_EXPORT_BASES)


def test_short_exports(short_result, short_missing) -> None:
    names = list(ex.export_files(short_result))
    assert any("backtest_trades" in n for n in names) and any("predictions_h20" in n for n in names)
    head = ex.metrics_csv(short_result).decode("utf-8").split("\n")
    assert "analysis_tier=short" in head[2] and head[3].startswith("# SHORT-HISTORY ANALYSIS")
    cfg = json.loads(ex.config_json(short_result))
    assert ResearchConfig.from_dict(cfg["config"]) == short_result.config
    assert ResearchConfig.from_dict(cfg["effective_config"]) == short_result.effective_config
    assert cfg["effective_config_hash"] == short_result.effective_config.config_hash()
    assert cfg["analysis_tier"]["tier"] == "short"
    missing_names = list(ex.export_files(short_missing))
    assert not any("backtest" in n for n in missing_names)
    readme = ex.readme_text(short_missing)
    assert "Backtest files: this short-history analysis has no backtest" in readme
    assert "SHORT-HISTORY ANALYSIS: less reliable: fewer test points." in readme


def test_full_exports_keep_their_files(full_result) -> None:
    head = ex.metrics_csv(full_result).decode("utf-8").split("\n")
    assert "analysis_tier=full" in head[2] and head[3].startswith("# Model-comparison metrics")
    assert "effective_config" not in json.loads(ex.config_json(full_result))
    readme = ex.readme_text(full_result)
    assert "Analysis tier: Full analysis" in readme and "Not included in this bundle" not in readme


def test_artifacts_per_tier(tmp_path, basic_result, short_missing) -> None:
    d = save_run_artifacts(basic_result, tmp_path, include_bundle=True)
    names = {p.name for p in d.iterdir()}
    assert names == {"basic_analysis.parquet", "basic_summary.json", "manifest.json", "report.md", SYNTHETIC_MARKER,
                     ex.bundle_filename(basic_result)}
    frame = pd.read_parquet(d / "basic_analysis.parquet")
    assert frame.attrs.get("analysis_tier") == "basic" and frame.attrs.get("data_mode") == "SYNTHETIC DEMO DATA"
    assert json.loads((d / "manifest.json").read_text(encoding="utf-8"))["tier"] == "basic"
    d2 = save_run_artifacts(short_missing, tmp_path / "short")
    names2 = {p.name for p in d2.iterdir()}
    assert "predictions_h20.parquet" in names2 and "latest_forecasts.json" in names2
    assert not {"regime_probabilities.parquet", "backtest_equity.parquet", "backtest_trades.parquet"} & names2


# ---------------------------------------------------------------------------------------
# At a glance
# ---------------------------------------------------------------------------------------
def test_glance_matches_the_contract(full_result, short_result, basic_result) -> None:
    for r in (full_result, short_result, basic_result):
        d = G.build_glance(r).to_dict()
        assert set(d) == ts_fields("GlanceView")
        for key, interface in (("outlook", "GlanceOutlook"), ("expected_move", "GlanceExpectedMove"),
                               ("regime", "GlanceRegime"), ("evidence", "GlanceEvidence"),
                               ("sizing", "GlanceSizing")):
            assert set(d[key]) == ts_fields(interface), (key, set(d[key]) ^ ts_fields(interface))
        assert d["tier"] == r.tier


def test_glance_basic(basic_result, gbp_result) -> None:
    for r in (basic_result, gbp_result):
        b = r.basic
        g = G.build_glance(r)
        o, m, s = g.outlook, g.expected_move, g.sizing
        assert (o.source, o.source_label) == ("ewma", SIMPLE_ESTIMATE_LABEL)
        assert o.forecast_vol == b.ewma_vol and (o.lower, o.upper, o.coverage) == (None, None, None)
        assert o.forecast_percentile == b.ewma_percentile and o.trailing_percentile == b.rv20_percentile
        rv = b.vol_history.to_numpy()
        assert o.forecast_percentile == 100.0 * np.mean(rv < b.ewma_vol)          # the glance definition
        assert o.trailing_vol_20 == b.realized_vol[20] and o.long_run_median_vol == float(np.median(rv))
        assert o.level == G.classify_vol_level(b.ewma_percentile) and o.history_start == b.vol_history_start.strftime(
            "%Y-%m-%d")
        for h in (5, 20):
            mh = G.build_expected_move(r, h)
            assert mh.sigma_pct == pytest.approx(b.typical_moves[h], rel=1e-12)
            assert (mh.low_pct, mh.high_pct, mh.price_low, mh.price_high) == (None, None, None, None)
            assert mh.price_basis == b.last_close and mh.price_move == pytest.approx(b.last_close * mh.sigma_pct)
        assert "based on the simple EWMA estimate" in m.sentence and "not its direction" in m.caveat
        assert g.evidence.grade == "unavailable" and g.evidence.label == "Not available"
        assert "No machine-learning model could be tested honestly" in g.evidence.sentence
        assert "558" in " ".join(g.evidence.details)
        assert g.regime.state_id is None and g.regime.probability is None and "not part of a basic" in g.regime.plain
        assert s.forecast_vol is None and s.ml_weight is None and s.hist_vol == b.hist_vol
        assert s.hist_weight == min(r.config.backtest.target_vol / b.hist_vol, r.config.backtest.max_weight)
        assert "no backtest" in s.backtest_sentence
        assert g.caveats[0].startswith("Basic analysis: with only") and len(g.caveats) <= 4
        assert "Basic analysis: no model could be tested" in g.headline and g.tier == "basic"
        with pytest.raises(KeyError):
            G.build_glance(r, 7)
    g = G.build_glance(gbp_result)
    assert g.currency == "GBp" and "pence" in g.expected_move.sentence and "$" not in g.expected_move.sentence
    assert G.build_glance(basic_result).currency is None
    assert "simulated price units" in G.build_glance(basic_result).expected_move.sentence


def test_glance_short(short_result, short_missing) -> None:
    g = G.build_glance(short_result)
    assert g.tier == "short" and g.outlook.source == "ml"
    assert "test points" in g.evidence.sentence and "less reliable" in g.evidence.sentence
    assert g.caveats[0].startswith("Short-history analysis: SPY has") and len(g.caveats) <= 4
    assert G.EVIDENCE_CAVEATS[g.evidence.grade] in g.caveats[0]
    assert "Synthetic demo data: simulated prices, not real market data." in g.caveats     # still labelled
    assert g.headline.endswith("Short-history analysis: fewer test points, so less reliable.")
    gm = G.build_glance(short_missing)
    assert gm.regime.state_id is None and "not included" in gm.regime.plain
    assert "no backtest" in gm.sizing.backtest_sentence and gm.sizing.ml_weight is not None


def test_glance_full_currency(full_result) -> None:
    g = G.build_glance(full_result)
    assert g.tier == "full" and g.currency is None and g.outlook.source == "ml"
    assert not g.caveats[0].startswith("Short") and "Short-history" not in g.headline
    usd = G.build_glance(_with_currency(full_result, "USD"))
    assert usd.currency == "USD" and "$" in usd.expected_move.sentence
    gbp = G.build_glance(as_gbp(full_result))
    assert "pence" in gbp.expected_move.sentence and "$" not in gbp.expected_move.sentence


# ---------------------------------------------------------------------------------------
# No advice, no trading instructions, in any tier
# ---------------------------------------------------------------------------------------
def test_no_advice_or_trading_language_in_any_tier(full_result, short_result, basic_result, gbp_result,
                                                   short_missing) -> None:
    for r in (full_result, short_result, basic_result, gbp_result, short_missing):
        for text in all_texts(r):
            assert G.find_advice_phrases(text) == [], (r.tier, G.find_advice_phrases(text), text[:200])
        for text in G.glance_texts(G.build_glance(r)):
            G.assert_no_trading_instructions(text)
        assert G.find_advice_phrases(r.tier_info["explanation"]) == []
    # texts the API shows outside the research prose (cards, status strip, warning groups) take the
    # stricter list in every tier
    for r in (full_result, short_result, basic_result, gbp_result, short_missing):
        strict = [status_strip(r)["latest_model_note"], status_strip(r)["tier_label"]]
        strict += [t for c in overview_cards(r) for t in (c.label, c.value, c.sub, c.help)]
        strict += [w for items in warning_groups(r).values() for w in items]
        for text in strict:
            assert G.find_trading_instructions(text) == [], (r.tier, G.find_trading_instructions(text), text[:200])
    # a basic analysis has no backtest, so even the stricter list applies to everything it writes
    for r in (basic_result, gbp_result):
        for text in all_texts(r):
            assert G.find_trading_instructions(text) == [], (G.find_trading_instructions(text), text[:200])


# ---------------------------------------------------------------------------------------
# Currency decimals, backtest money, the next-tier hint and other honesty notes
# ---------------------------------------------------------------------------------------
def test_money_uses_each_currencys_own_decimals() -> None:
    """JPY (and KRW, ...) have no minor unit and KWD (BHD, ...) has three decimals, as the frontend's
    Intl formatting shows them; USD, pence and synthetic amounts keep two decimals."""
    assert mdh.fmt_money(2920.0, "JPY") == "2,920 JPY" and mdh.fmt_money(252.7, "JPY") == "253 JPY"
    assert mdh.fmt_money(123.89, "KRW", short=True) == "124 KRW"
    assert mdh.fmt_money(1.25, "KWD") == "1.250 KWD" and mdh.fmt_money(0.4567, "BHD") == "0.457 BHD"
    assert mdh.fmt_money(1234.5, "USD") == "$1,234.50" and mdh.fmt_money(122.7, "GBp", short=True) == "122.70p"
    assert mdh.fmt_money(2920.0, "JPY", synthetic=True) == "2,920.00 in simulated price units"
    assert mdh.fmt_money(2920.0, "JPY", dp=2) == "2,920.00 JPY"                   # an explicit dp wins
    assert mdh.money_digits("JPY") == 0 and mdh.money_digits("KWD") == 3 and mdh.money_digits("EUR") == 2


def test_jpy_cards_and_glance_have_no_decimals(gbp_result) -> None:
    jpy = _with_currency(gbp_result, "JPY")
    card = next(c for c in overview_cards(jpy) if c.key == "latest_close")
    close = float(jpy.prices["raw_close"].iloc[-1])
    assert card.value == f"{close:,.0f} JPY"
    g = G.build_glance(jpy)
    m = re.search(r"about ±([\d,.]+) JPY", g.expected_move.sentence)
    assert m and "." not in m.group(1)


def test_backtest_metrics_export_writes_money_in_the_listing_currency(full_result) -> None:
    def display(result) -> list[str]:
        frame = ex.backtest_metrics_frame(result)
        return list(frame.loc[frame["metric"] == "total_costs", "display"])

    disp = full_result.backtest.metrics_display
    expected_usd = [disp[s].loc[k, "total_costs"] for s in ("net", "gross", "holdout")
                    if disp.get(s) is not None for k in disp[s].index]
    assert display(_with_currency(full_result, "USD")) == expected_usd           # USD: the "$..." strings, unchanged
    assert expected_usd and all(v.startswith("$") for v in expected_usd)
    for result in (as_gbp(full_result), full_result, _with_currency(full_result, "JPY")):
        cells = display(result)
        assert cells and not any("$" in v for v in cells), cells
    assert all(v.endswith("p") for v in display(as_gbp(full_result)))
    body = ex.read_export_csv(ex.backtest_metrics_csv(as_gbp(full_result)))
    money = body.loc[body["metric"] == "total_costs", "display"].astype(str)
    assert len(money) and not money.str.contains("$", regex=False).any()


def test_next_tier_hint_says_earlier_start_date_when_the_range_limits_the_history(short_result, basic_result,
                                                                                 gbp_result) -> None:
    from src.reporting.summary import limited_by_start_date, next_tier_hint

    for r, what in ((short_result, "the full analysis"),
                    (basic_result, "a short-history analysis with a tested model")):
        assert limited_by_start_date(r)
        hint = next_tier_hint(r)
        assert hint.startswith(f"An earlier start date would allow {what}")
        assert r.data_meta.requested_start in hint and "more month" not in hint
        assert "counted from the chosen start date" in r.tier_info["explanation"]
        texts = [plain_text_summary(r), *research_notes(r), *hypotheses_and_future_work(r)]
        assert not any("more months of trading history" in t for t in texts)
        assert any("An earlier start date would allow" in t for t in texts)
    # the listing itself is short (requested from 2000, data from 2025): more history is the advice
    assert not limited_by_start_date(gbp_result)
    assert re.match(r"About \d+ more months? of trading history", next_tier_hint(gbp_result))
    assert "counted from the chosen start date" not in gbp_result.tier_info["explanation"]


def _with_latest(result: ResearchResult, **changes) -> ResearchResult:
    out = copy.copy(result)
    out.forecasts = dict(result.forecasts)
    h = int(result.config.horizon)
    wf = copy.copy(result.forecasts[h])
    wf.latest = dataclasses.replace(result.forecasts[h].latest, **changes)
    out.forecasts[h] = wf
    return out


def test_a_point_forecast_outside_its_own_range_is_explained(short_result) -> None:
    from src.reporting.summary import POINT_OUTSIDE_RANGE_NOTE

    inside = _with_latest(short_result, point=0.20, lower=0.15, upper=0.30)
    outside = _with_latest(short_result, point=0.306, lower=0.169, upper=0.296)   # 30.6 % against 16.9-29.6 %
    assert short_result.forecast.latest is not outside.forecast.latest
    assert POINT_OUTSIDE_RANGE_NOTE not in G.build_outlook(inside).sentence
    sentence = G.build_outlook(outside).sentence
    assert sentence.endswith(POINT_OUTSIDE_RANGE_NOTE)
    assert G.find_trading_instructions(sentence) == []
    card_in = next(c for c in overview_cards(inside) if c.key == "forecast_interval")
    card_out = next(c for c in overview_cards(outside) if c.key == "forecast_interval")
    assert POINT_OUTSIDE_RANGE_NOTE not in card_in.help and "point_outside_range" not in card_in.details
    assert POINT_OUTSIDE_RANGE_NOTE in card_out.help and card_out.details["point_outside_range"] is True
    assert card_out.details["warnings"][0] == POINT_OUTSIDE_RANGE_NOTE and card_out.tone == "warning"


def test_large_moves_state_the_asymmetric_price_range(basic_result) -> None:
    """A 3x leveraged product at 260.6 % a year: one log-sd of 0.734 over 20 days is +108 % / -52 % in price."""
    from src.reporting.summary import asymmetric_move_bounds, asymmetric_move_note

    assert asymmetric_move_note(0.25) is None and asymmetric_move_note(0.10) is None
    up, down = asymmetric_move_bounds(0.734)
    assert up == pytest.approx(math.exp(0.734) - 1) and down == pytest.approx(1 - math.exp(-0.734))
    assert asymmetric_move_note(0.734) == ("For a move this large the range is not symmetric in price: one "
                                           "standard deviation is about +108% / −52%.")
    b = basic_result.basic
    sigma = 2.606 * math.sqrt(20 / 252)
    wild = copy.copy(basic_result)
    wild.basic = dataclasses.replace(b, ewma_vol=2.606, typical_move_pct=sigma,
                                     typical_move_price=b.last_close * sigma,
                                     typical_moves={**b.typical_moves, 20: sigma})
    move = G.build_glance(wild).expected_move
    assert move.sigma_pct == pytest.approx(0.734, abs=1e-3)
    assert "+108" in move.caveat and "−52" in move.caveat and "not symmetric in price" in move.caveat
    assert G.find_trading_instructions(move.caveat) == []
    card = next(c for c in overview_cards(wild) if c.key == "typical_move")
    assert "Not symmetric in price: about +108% / −52%" in card.sub and "not symmetric" in card.help
    assert "not symmetric" not in G.build_glance(basic_result).expected_move.caveat


def test_the_one_security_caveat_names_the_instrument(full_result, gbp_result) -> None:
    def last_caveat(result) -> str:
        return G.build_glance(result).caveats[-1]

    assert G.security_noun(full_result) == "one security"                  # synthetic: no instrument type
    etf = copy.copy(full_result)
    etf.data_meta = dataclasses.replace(full_result.data_meta, is_synthetic=False, currency="USD",
                                        instrument_type="ETF")
    assert last_caveat(etf).startswith("This looks at one ETF on its own")
    etf.data_meta = dataclasses.replace(etf.data_meta, instrument_type="MUTUALFUND")
    assert last_caveat(etf).startswith("This looks at one fund on its own")
    assert "one stock" in " ".join(G.build_glance(gbp_result).caveats)      # EQUITY
