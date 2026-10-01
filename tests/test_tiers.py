"""Analysis tiers: full / short-history / basic (src.pipeline.plan_analysis and run_research).

* The tier decision at its boundaries (1300 / 558 / 63 usable sessions with the default
  configuration), including the requirement numbers reported in ``tier_info``.
* The short profile: derived configuration, feature subset (no lookback > 60, warm-up 60,
  tune off) and causal walk-forward outputs (appending later data never changes earlier
  short-tier forecasts, the same style as tests/test_pipeline_leakage_e2e.py). The check covers
  histories of at least about 621 sessions, where the calibration window is the full 126 rows
  (both runs here have far more). Between 558 and about 620 sessions the window is shortened to
  fit the total history, so the refit schedule, and with it earlier forecasts, can change when
  sessions are appended (no forecast ever uses data after its refit date); that band is pinned in
  tests/test_listing_robustness.py and documented in docs/methodology.md section 14.
* The basic analysis: hand-checked values on a small deterministic price path.
* The volume group is dropped only when the provider's volume is unusable.
* Fewer than 63 sessions: a plain InsufficientHistoryError.

The full tier itself is pinned bit for bit by tests/test_full_tier_golden.py.
"""

from __future__ import annotations

import math
import re
import statistics
from datetime import date

import numpy as np
import pandas as pd
import pytest

import src.reporting.manifest as manifest_mod
from src.config import (
    BACKTEST_HORIZON,
    BASIC_MIN_SESSIONS,
    TIER_LABELS,
    ResearchConfig,
)
from src.data.errors import InsufficientHistoryError
from src.data.providers import MarketDataProvider, SyntheticProvider
from src.data.quality import clean_and_validate
from src.features.engineering import FEATURE_SPECS, build_features, feature_names
from src.features.targets import log_returns
from src.models.walkforward import minimum_history_rows
from src.pipeline import (
    VOLUME_FEATURES,
    BasicAnalysis,
    ResearchResult,
    compute_basic_analysis,
    plan_analysis,
    run_research,
    short_profile_config,
    short_profile_feature_names,
    tier_requirements,
)

TODAY = date(2026, 9, 29)
END = "2026-06-30"
ADVICE = re.compile(r"\b(buy|sell|hold|should|price target|go long|go short)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
class FrameProvider(MarketDataProvider):
    """Market-mode provider serving fixed frames (the tier tests need exact session counts)."""

    name = "frameprov"
    is_synthetic = False
    adjustment = "test frames"

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = frames
        self.calls: list[str] = []

    def version(self) -> str:
        return "frames 1.0"

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append(ticker)
        f = self.frames[ticker]
        f = f.loc[(f.index >= pd.Timestamp(start)) & (f.index <= pd.Timestamp(end))].copy()
        f.attrs["notes"] = []
        return f


@pytest.fixture(scope="module")
def long_frame() -> pd.DataFrame:
    """About 2,700 clean synthetic sessions (2016-01-01 .. 2026-06-30)."""
    return SyntheticProvider(7).fetch("SPY", date(2016, 1, 1), date(2026, 6, 30))


@pytest.fixture
def stub_manifest(monkeypatch):
    """The manifest (src/reporting) is tested elsewhere; these tests check the pipeline's numbers."""
    monkeypatch.setattr(manifest_mod, "build_manifest", lambda result: {"stub": True, "tier": result.tier})


def _market_config(**data) -> ResearchConfig:
    base = {"mode": "market", "ticker": "SPY", "benchmark": None, "start": "2000-01-03", "end": END}
    base.update(data)
    return ResearchConfig().with_updates(data=base)


def _plan(frame: pd.DataFrame, cfg: ResearchConfig | None = None):
    clean, _ = clean_and_validate(frame, "SPY", BASIC_MIN_SESSIONS)
    feats = build_features(clean, None, include_benchmark=False)
    return plan_analysis(clean, feats, cfg or ResearchConfig())


# ---------------------------------------------------------------------------------------
# Requirements and the tier decision
# ---------------------------------------------------------------------------------------
def test_default_requirements_are_1300_558_63() -> None:
    cfg = ResearchConfig()
    short = short_profile_config(cfg)
    # hand check of the short requirement: 60-session warm-up + 252 training + 19 purge + 63
    # calibration + 19 purge + 125 labelled evaluation rows + 20 final unlabelled rows
    assert minimum_history_rows(20, short.model) == 252 + 19 + 63 + 19 + 125 + 20 == 498
    assert tier_requirements(cfg) == {"full": 1300, "short": 60 + 498, "basic": 63}
    assert tier_requirements(ResearchConfig(horizon=5)) == {"full": 1300, "short": 558, "basic": 63}


def test_requirements_follow_the_users_config() -> None:
    # min_sessions below the walk-forward need: the full requirement is the walk-forward's
    cfg = ResearchConfig().with_updates(data={"min_sessions": 300})
    full_rows = minimum_history_rows(20, cfg.model)
    assert full_rows == 504 + 19 + 126 + 19 + 230 + 20 == 918
    assert tier_requirements(cfg)["full"] == 252 + 918
    # a larger minimum training size raises the full requirement but the short profile caps it
    cfg2 = ResearchConfig().with_updates(model={"min_train_size": 800}, data={"min_sessions": 1500})
    req = tier_requirements(cfg2)
    assert req["full"] == max(1500, 252 + minimum_history_rows(20, cfg2.model))
    assert req["short"] == 558


@pytest.mark.parametrize(
    ("sessions", "tier"),
    [(1300, "full"), (1299, "short"), (558, "short"), (557, "basic"), (63, "basic")],
)
def test_tier_decision_at_the_boundaries(long_frame: pd.DataFrame, sessions: int, tier: str) -> None:
    plan = _plan(long_frame.iloc[-sessions:])
    assert plan.tier == tier
    assert plan.sessions == sessions
    assert plan.first_session == long_frame.index[-sessions].strftime("%Y-%m-%d")
    assert plan.requirements == {"full": 1300, "short": 558, "basic": 63}
    assert plan.volume_dropped is False           # normal data keep every feature
    if tier == "full":
        assert plan.effective_config == ResearchConfig()
        assert list(plan.feature_names) == feature_names(True)
    elif tier == "short":
        assert plan.effective_config == short_profile_config(ResearchConfig())
        assert list(plan.feature_names) == short_profile_feature_names(True)
    else:
        assert plan.feature_names == ()


def test_run_research_boundaries_and_tier_info(long_frame: pd.DataFrame, stub_manifest) -> None:
    frames = {"B557": long_frame.iloc[-557:], "S558": long_frame.iloc[-558:]}
    provider = FrameProvider(frames)
    basic = run_research(_market_config(ticker="B557"), provider=provider, today=TODAY)
    short = run_research(_market_config(ticker="S558"), provider=provider, today=TODAY)

    assert basic.tier == "basic" and short.tier == "short"
    for r, n, label in ((basic, 557, "Basic analysis"), (short, 558, "Short-history analysis")):
        info = r.tier_info
        assert set(info) == {"tier", "label", "sessions", "first_session", "explanation", "requirements"}
        assert info["tier"] == r.tier and info["label"] == label == TIER_LABELS[r.tier]
        assert info["sessions"] == n == len(r.prices)
        assert info["first_session"] == r.prices.index[0].strftime("%Y-%m-%d")
        assert info["requirements"] == {"full": 1300, "short": 558, "basic": 63}
        assert not ADVICE.search(info["explanation"]), info["explanation"]
        assert r.config == _market_config(ticker=r.ticker)      # the user's config is kept as is
    assert "No machine-learning model could be tested honestly with 557 sessions" in basic.tier_info["explanation"]
    assert "a tested model needs about 558" in basic.tier_info["explanation"]
    assert "less reliable" in short.tier_info["explanation"]
    assert "1,300" in short.tier_info["explanation"]

    # basic: no model components at all
    assert basic.forecasts == {} and basic.evaluations == {}
    assert basic.regimes is None and basic.importance is None and basic.backtest is None
    assert isinstance(basic.basic, BasicAnalysis) and basic.has_model is False
    assert basic.effective_config == basic.config
    with pytest.raises(KeyError):
        _ = basic.forecast
    # short: a model with the short profile; its config is recorded separately
    assert short.basic is None and short.has_model
    assert short.effective_config == short_profile_config(short.config)
    assert set(short.forecasts) == set(short.config.horizons)


def test_fewer_than_63_sessions_is_a_plain_error(long_frame: pd.DataFrame, stub_manifest) -> None:
    provider = FrameProvider({"NEWCO": long_frame.iloc[-62:]})
    with pytest.raises(InsufficientHistoryError) as info:
        run_research(_market_config(ticker="NEWCO"), provider=provider, today=TODAY)
    msg = str(info.value)
    first = long_frame.index[-62].strftime("%Y-%m-%d")
    for fragment in ("NEWCO", "only 62 usable daily sessions", f"from {first}", "at least 63 sessions",
                     "about 3 months", "newly listed", "try again later", "even a basic analysis"):
        assert fragment in msg, (fragment, msg)
    assert (info.value.n_available, info.value.n_required) == (62, 63)  # type: ignore[attr-defined]
    # 63 sessions are enough for a basic analysis
    provider.frames["NEWCO"] = long_frame.iloc[-63:]
    r = run_research(_market_config(ticker="NEWCO"), provider=provider, today=TODAY)
    assert r.tier == "basic" and len(r.prices) == 63


# ---------------------------------------------------------------------------------------
# Short profile
# ---------------------------------------------------------------------------------------
def test_short_profile_config_is_derived_from_the_users_config() -> None:
    user = ResearchConfig(horizon=5)
    s = short_profile_config(user)
    assert (s.model.min_train_size, s.model.calibration_size, s.model.min_calibration_size,
            s.model.min_holdout_size, s.model.n_dev_folds, s.model.tune) == (252, 126, 63, 63, 2, False)
    assert s.features.warmup == 60
    assert s.regime.min_train_size == 252
    # everything else is the user's
    assert (s.model.model, s.model.refit_every, s.model.holdout_fraction, s.model.interval_coverage,
            s.model.random_seed) == (user.model.model, user.model.refit_every, user.model.holdout_fraction,
                                     user.model.interval_coverage, user.model.random_seed)
    assert s.horizon == 5 and s.horizons == user.horizons
    assert (s.data, s.backtest, s.importance) == (user.data, user.backtest, user.importance)
    assert s.features.include_benchmark_features == user.features.include_benchmark_features
    # min(user, cap): smaller user values are kept
    small = ResearchConfig().with_updates(model={"min_train_size": 200, "calibration_size": 100,
                                                 "min_calibration_size": 50, "min_holdout_size": 40,
                                                 "n_dev_folds": 1}, regime={"min_train_size": 150})
    s2 = short_profile_config(small)
    assert (s2.model.min_train_size, s2.model.calibration_size, s2.model.min_calibration_size,
            s2.model.min_holdout_size, s2.model.n_dev_folds, s2.regime.min_train_size) == (200, 100, 50, 40, 1, 150)
    # deterministic
    assert short_profile_config(user) == short_profile_config(user)


def test_short_profile_feature_subset() -> None:
    names = short_profile_feature_names(True)
    assert names, "empty feature subset"
    assert all(FEATURE_SPECS[n].lookback <= 60 for n in names)
    dropped = [n for n in feature_names(True) if n not in names]
    assert dropped == [n for n in FEATURE_SPECS if FEATURE_SPECS[n].lookback > 60]
    assert {"dist_ma_200", "drawdown_252"} <= set(dropped)
    assert names == [n for n in feature_names(True) if n in names]          # display order kept
    assert "corr_bench_60" in names and "rv_60" in names and "mom_60" in names


# ---------------------------------------------------------------------------------------
# Short tier: valid, causal walk-forward outputs
# ---------------------------------------------------------------------------------------
SHORT_START = "2022-01-01"
FORECAST_COLUMNS = ["pred_ml", "lower", "upper", "pred_hist", "pred_ewma", "refit_date"]


def _short_config(end: str) -> ResearchConfig:
    return ResearchConfig(horizon=5).with_updates(
        data={"mode": "synthetic", "ticker": "SPY", "benchmark": "SPY", "start": SHORT_START, "end": end,
              "synthetic_seed": 7})


@pytest.fixture(scope="module")
def short_b() -> ResearchResult:
    return run_research(_short_config(END), today=TODAY)


@pytest.fixture(scope="module")
def short_d1(short_b: ResearchResult) -> pd.Timestamp:
    """Latest refit date of B's 20-session schedule with at least 100 sessions after it."""
    idx = short_b.features.index
    refits = pd.DatetimeIndex(short_b.forecasts[BACKTEST_HORIZON].refits["refit_date"])
    pos = idx.get_indexer(refits)
    ok = (pos >= 0) & (pos <= len(idx) - 1 - 100)
    assert ok.any()
    return refits[ok][-1]


@pytest.fixture(scope="module")
def short_a(short_d1: pd.Timestamp) -> ResearchResult:
    return run_research(_short_config(short_d1.date().isoformat()), today=TODAY)


@pytest.mark.slow
def test_short_tier_outputs_are_valid(short_b: ResearchResult) -> None:
    r = short_b
    assert r.tier == "short" and 558 <= len(r.prices) < 1300
    eff = r.effective_config
    assert eff.features.warmup == 60 and eff.model.tune is False
    # modelling frame: warm-up 60, only features with lookback <= 60
    assert r.features.index[0] == r.prices.index[60]
    assert all(FEATURE_SPECS[c].lookback <= 60 for c in r.features.columns)
    assert not {"dist_ma_200", "drawdown_252"} & set(r.features.columns)
    assert r.features.notna().all(axis=1).iloc[0]
    for h, wf in r.forecasts.items():
        assert wf.tuning is None
        assert set(wf.feature_names) <= set(short_profile_feature_names(True))
        assert wf.calibration_size == 126
        oos = wf.predictions
        assert oos.index.min() >= r.features.index[0]
        # calibrated intervals: point * exp(q_lo .. q_hi) from the companion model's residuals, so
        # they need not contain the point, but they are positive and ordered
        assert (oos["pred_ml"] > 0).all() and (oos["lower"] > 0).all()
        assert (oos["lower"] <= oos["upper"]).all()
        assert (oos["segment"] == "holdout").sum() >= 63
        # every forecast is made at or after its refit date, and every training label of the
        # point model was observable at the refit (the walk-forward's own no-overlap check ran)
        assert (pd.DatetimeIndex(oos["refit_date"]) <= oos.index).all()
        assert math.isfinite(wf.latest.point) and 0 < wf.latest.lower <= wf.latest.upper
        ev = r.evaluations[h]
        assert len(ev.holdout_losses) > 0
    assert r.backtest is not None
    assert r.tier_info["tier"] == "short"


@pytest.mark.slow
def test_short_tier_forecasts_do_not_change_when_data_are_appended(short_a: ResearchResult,
                                                                   short_b: ResearchResult,
                                                                   short_d1: pd.Timestamp) -> None:
    """Causality of the short tier for histories of at least about 621 sessions (full 126-row
    calibration window, so the refit schedule does not depend on the total history)."""
    a, b, d1 = short_a, short_b, short_d1
    assert len(a.prices) >= 621 and len(b.prices) >= 621
    assert a.tier == b.tier == "short"
    assert a.last_session == d1 < b.last_session
    pd.testing.assert_frame_equal(a.prices, b.prices.loc[:d1], check_exact=True)
    pd.testing.assert_frame_equal(a.features, b.features.loc[:d1], check_exact=True)
    for h in a.forecasts:
        wa, wb = a.forecasts[h], b.forecasts[h]
        assert wa.calibration_size == wb.calibration_size == 126
        pa = wa.predictions[FORECAST_COLUMNS]
        pb = wb.predictions.loc[pa.index, FORECAST_COLUMNS]
        assert len(pa) > 0 and pa.index.max() == d1
        pd.testing.assert_frame_equal(pa, pb, check_exact=True)
    # D1 is a refit date of B's 20-session schedule: A's latest forecast (made at D1 with the labels
    # observable at D1) must be B's historical forecast for D1
    la, row = a.forecasts[BACKTEST_HORIZON].latest, b.forecasts[BACKTEST_HORIZON].predictions.loc[d1]
    assert (la.point, la.lower, la.upper) == (row["pred_ml"], row["lower"], row["upper"])
    # both runs have enough complete regime-feature rows (>= 253 after the 252-session drawdown window)
    assert a.regimes is not None and b.regimes is not None
    pa = a.regimes.probabilities
    pd.testing.assert_frame_equal(pa, b.regimes.probabilities.loc[pa.index], check_exact=True)


# ---------------------------------------------------------------------------------------
# Basic analysis: hand-checked values
# ---------------------------------------------------------------------------------------
def _hand_path() -> tuple[pd.DataFrame, list[float]]:
    """71 sessions: 40 returns of +-1 %, 29 of +-2 %, then +3 %."""
    r = [0.01 if i % 2 == 0 else -0.01 for i in range(40)]
    r += [0.02 if i % 2 == 0 else -0.02 for i in range(29)]
    r += [0.03]
    close = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    idx = pd.bdate_range("2026-01-05", periods=len(close), name="date")
    frame = pd.DataFrame({
        "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
        "volume": 1e6 + np.arange(len(close)), "raw_close": close * 2.0, "adj_factor": 0.5,
        "dividends": 0.0, "splits": 0.0,
    }, index=idx)
    return frame, r


def test_basic_analysis_matches_hand_computation() -> None:
    prices, r = _hand_path()
    clean, _ = clean_and_validate(prices, "HAND", BASIC_MIN_SESSIONS)
    returns = log_returns(clean["close"]).rename("log_return")
    feats = build_features(clean, None, include_benchmark=False)
    cfg = ResearchConfig()  # horizon 20, hist window 20, EWMA lambda 0.94 initialised on 20 returns
    b = compute_basic_analysis(clean, returns, feats, cfg)

    def rv(window: int, end: int) -> float:  # end = index into r (0-based return list)
        return math.sqrt(252 / window * sum(x * x for x in r[end - window + 1: end + 1]))

    assert b.n_sessions == 71 and b.horizon == 20
    assert b.last_close == pytest.approx(2.0 * clean["close"].iloc[-1], rel=1e-15)   # provider close, not adjusted
    assert b.latest_return == pytest.approx(math.exp(0.03) - 1.0, rel=1e-12)
    assert b.latest_log_return == pytest.approx(0.03, rel=1e-12)
    # trailing RMS volatility at the last session
    assert b.realized_vol[5] == pytest.approx(math.sqrt(252 / 5 * (4 * 0.0004 + 0.0009)), rel=1e-10)
    assert b.realized_vol[10] == pytest.approx(math.sqrt(252 / 10 * (9 * 0.0004 + 0.0009)), rel=1e-10)
    assert b.realized_vol[20] == pytest.approx(math.sqrt(252 / 20 * (19 * 0.0004 + 0.0009)), rel=1e-10)
    assert b.realized_vol[60] == pytest.approx(math.sqrt(252 / 60 * (30 * 0.0001 + 29 * 0.0004 + 0.0009)), rel=1e-10)
    assert b.hist_vol == pytest.approx(b.realized_vol[20], rel=1e-12) and b.hist_vol_window == 20
    # EWMA: s2 = mean of the first 20 squared returns (1e-4), unchanged through return 40, then 29
    # updates towards 4e-4 and one with 9e-4
    s2 = 1e-4
    for x in r[20:]:
        s2 = 0.94 * s2 + 0.06 * x * x
    assert s2 == pytest.approx(0.94 * (4e-4 - 3e-4 * 0.94 ** 29) + 0.06 * 9e-4, rel=1e-12)
    ewma = math.sqrt(252 * s2)
    assert b.ewma_vol == pytest.approx(ewma, rel=1e-10)
    assert (b.ewma_lambda, b.ewma_init_window) == (0.94, 20)
    # typical move over the horizon from the EWMA estimate
    assert b.typical_move_pct == pytest.approx(ewma * math.sqrt(20 / 252), rel=1e-10)
    assert b.typical_moves[5] == pytest.approx(ewma * math.sqrt(5 / 252), rel=1e-10)
    assert b.typical_moves[20] == b.typical_move_pct
    assert b.typical_move_price == pytest.approx(b.last_close * b.typical_move_pct, rel=1e-12)
    # own-history comparison: every rv_20 value (sessions 20..70)
    hand_history = [rv(20, end) for end in range(19, 70)]
    assert len(b.vol_history) == 51 and b.vol_history_start == clean.index[20]
    np.testing.assert_allclose(b.vol_history.to_numpy(), hand_history, rtol=1e-10)
    assert b.rv20_percentile == pytest.approx(100 * 50 / 51)        # the last reading is the highest
    assert b.ewma_percentile == pytest.approx(100 * 39 / 51)        # 21 calm + 18 rising readings below
    assert b.ewma_percentile == pytest.approx(100 * np.mean(np.array(hand_history) < ewma))
    assert b.median_vol == pytest.approx(statistics.median(hand_history), rel=1e-10)
    assert b.median_vol == pytest.approx(0.21, rel=1e-10)            # sqrt(12.6 * 0.0035)
    assert "51 readings" in b.vol_history_note and "short history" in b.vol_history_note
    # landscape frame from the first session with rv_60; no feature with a lookback > 60
    assert b.features.index[0] == clean.index[60] and b.features["rv_60"].notna().all()
    assert all(FEATURE_SPECS[c].lookback <= 60 for c in b.features.columns)
    # daily estimates equal the canonical estimators
    est = b.estimates
    assert list(est.columns) == ["close", "raw_close", "log_return", "rv_5", "rv_10", "rv_20", "rv_60",
                                 "hist_vol", "ewma_vol"]
    for col in ("rv_5", "rv_10", "rv_20", "rv_60"):
        pd.testing.assert_series_equal(est[col], feats[col], check_names=False)
    assert est["ewma_vol"].iloc[-1] == b.ewma_vol
    assert all(not ADVICE.search(n) for n in b.notes)


def test_basic_analysis_is_causal(long_frame: pd.DataFrame) -> None:
    """Truncating the history leaves every earlier daily estimate unchanged."""
    full, _ = clean_and_validate(long_frame.iloc[-400:], "SPY", BASIC_MIN_SESSIONS)
    cut = full.iloc[:300]
    b_full = compute_basic_analysis(full, log_returns(full["close"]).rename("log_return"),
                                    build_features(full, None, include_benchmark=False), ResearchConfig())
    b_cut = compute_basic_analysis(cut, log_returns(cut["close"]).rename("log_return"),
                                   build_features(cut, None, include_benchmark=False), ResearchConfig())
    pd.testing.assert_frame_equal(b_cut.estimates, b_full.estimates.loc[: cut.index[-1]], check_exact=True)
    assert b_cut.ewma_vol == b_full.estimates["ewma_vol"].loc[cut.index[-1]]


# ---------------------------------------------------------------------------------------
# Volume group
# ---------------------------------------------------------------------------------------
def test_volume_group_is_dropped_only_when_unusable(long_frame: pd.DataFrame) -> None:
    zero = long_frame.copy()
    zero["volume"] = 0.0
    plan = _plan(zero)
    assert plan.tier == "full" and plan.volume_dropped
    assert not set(VOLUME_FEATURES) & set(plan.feature_names)
    assert set(plan.feature_names) == set(feature_names(True)) - set(VOLUME_FEATURES)
    plan_short = _plan(zero.iloc[-800:])
    assert plan_short.tier == "short" and plan_short.volume_dropped
    # normal data: nothing dropped
    assert _plan(long_frame).volume_dropped is False
    # zero volume only early on (before the warm-up ends) is not "unusable": kept
    early = long_frame.copy()
    early.iloc[:200, early.columns.get_loc("volume")] = 0.0
    plan_early = _plan(early)
    assert plan_early.volume_dropped is False and set(VOLUME_FEATURES) <= set(plan_early.feature_names)


@pytest.mark.slow
def test_zero_volume_ticker_runs_without_volume_inputs(long_frame: pd.DataFrame, stub_manifest) -> None:
    zero = long_frame.iloc[-800:].copy()
    zero["volume"] = 0.0
    r = run_research(_market_config(ticker="ZVOL.L"), provider=FrameProvider({"ZVOL.L": zero}), today=TODAY)
    assert r.tier == "short"
    assert "Volume data are missing for ZVOL.L, so volume-based inputs were left out" in " ".join(r.warnings)
    assert not set(VOLUME_FEATURES) & set(r.features.columns)
    for wf in r.forecasts.values():
        assert not set(VOLUME_FEATURES) & set(wf.feature_names)
    assert "volume-based inputs were left out" in r.tier_info["explanation"]


# ---------------------------------------------------------------------------------------
# Network smoke test: a real short-history ETF
# ---------------------------------------------------------------------------------------
@pytest.mark.network
@pytest.mark.slow
def test_real_short_history_etf_is_a_short_analysis(tmp_path, stub_manifest) -> None:
    from src.data.cache import ParquetCache

    cfg = ResearchConfig().with_updates(data={"mode": "market", "ticker": "IBIT", "benchmark": None,
                                              "start": "2016-01-01", "end": "2026-09-29"})
    r = run_research(cfg, cache=ParquetCache(tmp_path), today=TODAY)
    assert r.tier == "short", r.tier_info
    assert 558 <= r.tier_info["sessions"] < 1300
    assert r.tier_info["first_session"] >= "2024-01-11"       # IBIT began trading on 2024-01-11
    assert r.data_meta.currency == "USD" and r.data_meta.instrument_type == "ETF"
    assert r.forecasts and r.effective_config.model.tune is False


def test_short_tier_regimes_need_enough_complete_rows(long_frame: pd.DataFrame) -> None:
    from src.features.engineering import build_regime_features
    from src.pipeline import _short_regimes

    eff = short_profile_config(ResearchConfig())
    prices = long_frame.iloc[-500:]            # drawdown_252 complete from row 251 -> 249 complete rows
    notes: list[str] = []
    warnings: list[str] = []
    missing: list[str] = []
    out = _short_regimes(build_regime_features(prices), eff, "NEWCO", notes, warnings, missing)
    assert out is None
    assert any("Market regimes are not included" in n and "253" in n and "504" in n for n in notes), notes
    assert missing == ["market regimes (need about 504 sessions)"]
    ok = _short_regimes(build_regime_features(long_frame.iloc[-560:]), eff, "SPY", [], [], [])
    assert ok is not None and ok.n_states == eff.regime.n_states
