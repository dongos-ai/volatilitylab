"""System-level tests of :func:`src.pipeline.run_research` on SYNTHETIC DEMO DATA.

These tests exercise the whole pipeline (data -> features -> walk-forward forecasts ->
evaluation -> regimes -> importance -> backtest -> manifest) exactly as the app and the CLI
call it. They check:

1. completeness of the :class:`~src.pipeline.ResearchResult` and its manifest;
2. bit-for-bit reproducibility of two runs with the same configuration;
3. (see ``test_pipeline_leakage_e2e.py`` for the extend-the-data no-look-ahead test);
4. the backtest consumes only historical out-of-sample 20-session forecasts;
5. the latest forecast and every historical forecast respect label observability;
6. provider failures are raised, never replaced by synthetic data, and a provider that does
   not match the configured data mode is rejected;
7. insufficient history fails early with available vs required session counts;
8. benchmark handling (benchmark == ticker, a synthetic benchmark, no benchmark, and a
   benchmark that cannot be loaded);
9. every evaluation compares the models on identical timestamps;
10. volatility values are annualised decimals.

Every full run takes a few seconds, so results are module-scoped fixtures shared by the
tests. ``today`` and ``end`` are fixed so the tests do not depend on the calendar date.
"""

from __future__ import annotations

import dataclasses
import json
import math
import platform
import re
from collections.abc import Iterable
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn

from src.backtesting.comparison import STRATEGY_KEYS, StrategyComparison
from src.backtesting.engine import BacktestResult
from src.config import BACKTEST_HORIZON, TRADING_DAYS, ResearchConfig
from src.data.errors import DataProviderError, InsufficientHistoryError, ResearchError
from src.data.loader import DataMeta, compute_snapshot_hash, load_market_data
from src.data.providers import MarketDataProvider, SyntheticProvider, YFinanceProvider
from src.evaluation.importance import ImportanceResult
from src.evaluation.losses import qlike_losses
from src.evaluation.metrics import MODEL_COLUMNS, EvaluationSummary
from src.features.engineering import BENCHMARK_FEATURES, build_features, modelling_start
from src.models.walkforward import PREDICTION_COLUMNS, WalkForwardResult, minimum_history_rows
from src.pipeline import ResearchResult, run_research
from src.regimes.gmm import RegimeResult
from src.reporting.manifest import SYNTHETIC_MODE_LABEL

TODAY = date(2026, 9, 29)
END = "2026-06-30"
SYNTHETIC_SEED = 7

#: Wall-clock / environment fields that legitimately differ between two identical runs.
#: ``retrieved_at`` is the generation time of the (never cached) synthetic data; ``timings`` /
#: ``timings_s`` are durations (plus the job count); ``code_version`` hashes ``src/``, which other
#: work may edit between the two runs.
VOLATILE_MANIFEST_KEYS: frozenset[str] = frozenset(
    {"run_id", "created_at", "retrieved_at", "timings", "timings_s", "code_version"}
)
#: WalkForwardResult fields that are not data: fitted estimator objects and durations.
WALKFORWARD_NON_DATA_FIELDS: frozenset[str] = frozenset({"models", "latest_model", "timings"})

HEX64 = re.compile(r"[0-9a-f]{64}")
HEX16 = re.compile(r"[0-9a-f]{16}")


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def synthetic_config(ticker: str = "SPY", benchmark: str | None = "SPY", horizon: int = 20,
                     start: str = "2016-01-01", end: str = END, min_sessions: int | None = None,
                     **model: Any) -> ResearchConfig:
    """Synthetic-mode configuration with a fixed end date (``model`` updates ModelConfig)."""
    data: dict[str, Any] = {"mode": "synthetic", "ticker": ticker, "benchmark": benchmark,
                            "start": start, "end": end, "synthetic_seed": SYNTHETIC_SEED}
    if min_sessions is not None:
        data["min_sessions"] = min_sessions
    cfg = ResearchConfig(horizon=horizon).with_updates(data=data)
    return cfg.with_updates(model=model) if model else cfg


def market_config(ticker: str = "SPY", benchmark: str | None = "SPY", **model: Any) -> ResearchConfig:
    cfg = synthetic_config(ticker, benchmark, **model)
    return cfg.with_updates(data={"mode": "market"})


def assert_identical(a: Any, b: Any, path: str = "value") -> None:
    """Recursive exact equality for frames, series, dataclasses, containers and floats (NaN == NaN)."""
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True, obj=path)
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b, check_exact=True, obj=path)
    elif isinstance(a, pd.Index):
        pd.testing.assert_index_equal(a, b, exact=True, obj=path)
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), f"{path}: {type(a).__name__} != {type(b).__name__}"
        for f in dataclasses.fields(a):
            assert_identical(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    elif isinstance(a, dict):
        assert isinstance(b, dict), f"{path}: dict vs {type(b).__name__}"
        assert set(a) == set(b), f"{path}: keys differ: {set(a) ^ set(b)}"
        for key in a:
            assert_identical(a[key], b[key], f"{path}[{key!r}]")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_identical(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(a, (float, np.floating)) and not isinstance(a, bool):
        assert isinstance(b, (float, np.floating)), f"{path}: {a!r} vs {b!r}"
        assert (math.isnan(a) and math.isnan(b)) or a == b, f"{path}: {a!r} != {b!r}"
    elif a is pd.NaT or b is pd.NaT:
        assert a is b, f"{path}: {a!r} != {b!r}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def strip_keys(obj: Any, keys: Iterable[str]) -> Any:
    """Copy of a JSON-like object without the given dict keys (at any depth)."""
    keys = frozenset(keys)
    if isinstance(obj, dict):
        return {k: strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [strip_keys(v, keys) for v in obj]
    return obj


def positions(index: pd.DatetimeIndex, dates: Iterable[pd.Timestamp]) -> np.ndarray:
    pos = index.get_indexer(pd.DatetimeIndex(list(dates)))
    assert (pos >= 0).all(), "a date is not a modelling session"
    return pos


def forward_realized_vol_reference(returns: pd.Series, h: int) -> pd.Series:
    """Independent reference: sigma_(t,h) = sqrt(252/h * sum_{i=1..h} r_(t+i)^2)."""
    return np.sqrt(TRADING_DAYS / h * (returns**2).rolling(h).sum().shift(-h))


# ---------------------------------------------------------------------------------------
# Full runs (module scope: each takes a few seconds)
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cfg_h5() -> ResearchConfig:
    """AAPL with a synthetic QQQ benchmark, displayed horizon 5 (so 5 AND 20 are computed), tuning on."""
    return synthetic_config("AAPL", "QQQ", horizon=5)


@pytest.fixture(scope="module")
def result_h5(cfg_h5: ResearchConfig) -> ResearchResult:
    return run_research(cfg_h5, today=TODAY)


@pytest.fixture(scope="module")
def result_h5_repeat(cfg_h5: ResearchConfig) -> ResearchResult:
    return run_research(cfg_h5, today=TODAY)


@pytest.fixture(scope="module")
def result_spy() -> ResearchResult:
    """The default ticker/benchmark pair (SPY/SPY), h=20, no tuning."""
    return run_research(synthetic_config("SPY", "SPY", horizon=20, tune=False), today=TODAY)


@pytest.fixture(scope="module")
def result_no_bench() -> ResearchResult:
    """AAPL without a benchmark, h=20, no tuning."""
    return run_research(synthetic_config("AAPL", None, horizon=20, tune=False), today=TODAY)


RESULTS = ["result_h5", "result_spy"]


# ---------------------------------------------------------------------------------------
# 1. Completeness
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
def test_synthetic_run_returns_complete_result(result_h5: ResearchResult, cfg_h5: ResearchConfig) -> None:
    r = result_h5
    assert isinstance(r, ResearchResult)
    assert r.config == cfg_h5
    assert r.is_synthetic is True and r.data_meta.is_synthetic is True
    assert r.ticker == "AAPL" and r.horizon == 5
    assert f"-AAPL-h5-SYN-{cfg_h5.config_hash()[:8]}" in r.run_id
    assert any(SYNTHETIC_MODE_LABEL in n for n in r.notes), "synthetic data must be labelled in the notes"

    # prices / returns / features
    assert isinstance(r.prices, pd.DataFrame) and len(r.prices) == r.data_meta.n_rows > 0
    assert {"open", "high", "low", "close", "volume"} <= set(r.prices.columns)
    assert r.prices.index.is_monotonic_increasing and r.prices.index.is_unique
    assert r.prices.index[-1] <= pd.Timestamp(END)
    assert r.returns.index.equals(r.prices.index)
    assert isinstance(r.features, pd.DataFrame) and len(r.features) > 0
    assert r.features.index.isin(r.prices.index).all()
    assert r.features.index[-1] == r.prices.index[-1] == r.last_session
    tail = r.prices.index[r.prices.index.get_loc(r.features.index[0]):]
    assert r.features.index.equals(tail), "modelling rows must be one contiguous block up to the last session"

    # forecasts and evaluations for every horizon the configuration needs
    assert cfg_h5.horizons == (5, BACKTEST_HORIZON)
    assert set(r.forecasts) == set(cfg_h5.horizons) == set(r.evaluations)
    for h in cfg_h5.horizons:
        wf = r.forecasts[h]
        assert isinstance(wf, WalkForwardResult) and wf.horizon == h
        assert list(wf.predictions.columns) == PREDICTION_COLUMNS
        assert len(wf.predictions) > 0 and len(wf.refits) > 0
        assert {"dev", "gap", "holdout", "unlabeled"} == set(wf.predictions["segment"])
        assert wf.tuning is not None, "tuning is on in this configuration"
        assert wf.latest.horizon == h and wf.latest_model is not None
        ev = r.evaluations[h]
        assert isinstance(ev, EvaluationSummary) and ev.horizon == h
        for key in ("beats_hist", "beats_ewma", "verdict_vs_hist", "verdict_vs_ewma",
                    "dm_pvalue_vs_hist", "dm_pvalue_vs_ewma", "summary", "dev_note"):
            assert key in ev.headline, f"headline lacks {key!r}"
    assert r.forecast is r.forecasts[5] and r.evaluation is r.evaluations[5]

    # regimes
    reg = r.regimes
    assert isinstance(reg, RegimeResult) and len(reg.probabilities) > 0
    assert list(reg.probabilities.columns) == [f"S{k}" for k in range(1, reg.n_states + 1)]
    np.testing.assert_allclose(reg.probabilities.sum(axis=1), 1.0, atol=1e-9)
    assert reg.probabilities.index.isin(r.prices.index).all()
    assert reg.retrospective is not None and reg.retrospective.attrs.get("retrospective") is True

    # importance for the SELECTED horizon's holdout
    imp = r.importance
    assert isinstance(imp, ImportanceResult) and imp.segment == "holdout"
    assert imp.start == r.evaluations[5].headline["holdout_start"]
    assert imp.n_eval == r.evaluations[5].headline["n_holdout"]
    assert set(imp.table["feature"]) == set(r.forecasts[5].feature_names)

    # backtest
    bt = r.backtest
    assert isinstance(bt, StrategyComparison)
    for section in (bt.net, bt.gross):
        assert set(section) == set(STRATEGY_KEYS)
        for res in section.values():
            assert isinstance(res, BacktestResult) and len(res.daily) > 1
            assert "exposure" in res.daily.columns
    assert list(bt.metrics_net.index) == list(STRATEGY_KEYS)

    # manifest
    assert isinstance(r.manifest, dict) and r.manifest
    assert r.manifest["run_id"] == r.run_id


@pytest.mark.slow
def test_manifest_records_provenance(result_h5: ResearchResult) -> None:
    r = result_h5
    m = r.manifest
    json.dumps(m, allow_nan=False)  # strictly JSON-serialisable
    assert m["data_mode"] == SYNTHETIC_MODE_LABEL == "SYNTHETIC DEMO DATA"

    data = m["data"]
    assert data["is_synthetic"] is True and data["ticker"] == "AAPL"
    assert HEX64.fullmatch(data["snapshot_sha256"])
    assert data["snapshot_sha256"] == r.data_meta.snapshot_hash == compute_snapshot_hash(r.prices)
    assert data["n_sessions"] == len(r.prices)
    assert data["first_date"] == r.prices.index[0].date().isoformat()
    assert data["last_date"] == r.prices.index[-1].date().isoformat()
    assert data["benchmark"]["ticker"] == "QQQ"
    assert data["benchmark"]["snapshot_sha256"] == compute_snapshot_hash(r.benchmark_prices)
    assert data["benchmark_features_used"] is True

    assert HEX16.fullmatch(m["config_hash"]) and m["config_hash"] == r.config.config_hash()
    assert m["config"] == r.config.to_dict()
    assert ResearchConfig.from_dict(m["config"]) == r.config, "the run must be reproducible from its manifest"
    assert m["random_seeds"]["synthetic_data"] == SYNTHETIC_SEED

    env = m["environment"]
    assert env["python"] == platform.python_version()
    assert env["pandas"] == pd.__version__
    assert env["numpy"] == np.__version__
    assert env["scikit-learn"] == sklearn.__version__

    code = m["code_version"]
    assert HEX64.fullmatch(code["source_sha256"])
    assert "git_commit" in code

    assert set(m["forecasts"]) == {"5", "20"}
    for h in (5, 20):
        fm, wf = m["forecasts"][str(h)], r.forecasts[h]
        assert fm["calibration_size"] == wf.calibration_size
        assert fm["oos_start"] == wf.oos_start.date().isoformat()
        assert fm["holdout_start"] == wf.holdout_start.date().isoformat()
        assert fm["latest_forecast"]["date"] == r.last_session.date().isoformat()
        assert fm["point_model_training"] == wf.point_model_training
    assert m["importance"]["segment"] == "holdout"
    assert m["backtest"]["start"] == r.backtest.start.date().isoformat()


# ---------------------------------------------------------------------------------------
# 2. Reproducibility
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("h", [5, 20])
def test_repeated_runs_give_identical_forecasts(result_h5: ResearchResult, result_h5_repeat: ResearchResult,
                                                h: int) -> None:
    a, b = result_h5.forecasts[h], result_h5_repeat.forecasts[h]
    for f in dataclasses.fields(WalkForwardResult):
        if f.name not in WALKFORWARD_NON_DATA_FIELDS:
            assert_identical(getattr(a, f.name), getattr(b, f.name), f"forecasts[{h}].{f.name}")
    assert list(a.models) == list(b.models)


@pytest.mark.slow
def test_repeated_runs_give_identical_downstream_results(result_h5: ResearchResult,
                                                         result_h5_repeat: ResearchResult) -> None:
    a, b = result_h5, result_h5_repeat
    assert_identical(a.evaluations, b.evaluations, "evaluations")
    assert_identical(a.regimes, b.regimes, "regimes")
    assert_identical(a.importance, b.importance, "importance")
    assert_identical(a.backtest, b.backtest, "backtest")
    for key in STRATEGY_KEYS:  # explicit, so a failure names the equity curve / trade list
        pd.testing.assert_series_equal(a.backtest.net[key].daily["equity"], b.backtest.net[key].daily["equity"],
                                       check_exact=True)
        pd.testing.assert_frame_equal(a.backtest.net[key].trades, b.backtest.net[key].trades, check_exact=True)


@pytest.mark.slow
def test_repeated_runs_give_identical_data_and_manifest(result_h5: ResearchResult,
                                                        result_h5_repeat: ResearchResult) -> None:
    a, b = result_h5, result_h5_repeat
    assert a.data_meta.snapshot_hash == b.data_meta.snapshot_hash
    assert a.benchmark_meta.snapshot_hash == b.benchmark_meta.snapshot_hash
    for meta_a, meta_b in ((a.data_meta, b.data_meta), (a.benchmark_meta, b.benchmark_meta)):
        assert isinstance(meta_a, DataMeta)
        assert_identical(strip_keys(dataclasses.asdict(meta_a), {"retrieved_at"}),
                         strip_keys(dataclasses.asdict(meta_b), {"retrieved_at"}), "data_meta")
    # every other ResearchResult field (compared individually above or wall-clock) must be identical
    skip = {"run_id", "created_at", "timings", "manifest", "forecasts", "data_meta", "benchmark_meta",
            "evaluations", "regimes", "importance", "backtest"}
    for f in dataclasses.fields(ResearchResult):
        if f.name not in skip:
            assert_identical(getattr(a, f.name), getattr(b, f.name), f.name)
    # the run id differs only in its creation timestamp
    assert a.run_id.split("-", 1)[1] == b.run_id.split("-", 1)[1]
    assert strip_keys(a.manifest, VOLATILE_MANIFEST_KEYS) == strip_keys(b.manifest, VOLATILE_MANIFEST_KEYS)


# ---------------------------------------------------------------------------------------
# 4. The backtest consumes only historical out-of-sample forecasts
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("name", RESULTS)
def test_backtest_consumes_only_historical_oos_forecasts(request: pytest.FixtureRequest, name: str) -> None:
    r: ResearchResult = request.getfixturevalue(name)
    wf = r.forecasts[BACKTEST_HORIZON]
    pred = wf.predictions
    bt, cfg = r.backtest, r.config.backtest
    assert bt.start == wf.oos_start, "the backtest must start at the first out-of-sample forecast"
    assert bt.end == r.last_session

    for key, column in (("vt_ml", "pred_ml"), ("vt_hist", "pred_hist")):
        daily = bt.net[key].daily
        assert daily.index.equals(r.prices.loc[bt.start:].index)
        signal = daily["signal_weight"].to_numpy(dtype=float)
        assert np.isnan(signal[0]), "day 0 has no executable signal"
        executed = np.isfinite(signal[1:])
        # the target applied at the open of row i was decided at the close of row i-1
        decided = daily.index[:-1][executed]
        assert len(decided) == len(daily) - 1
        assert decided.isin(pred.index).all(), "every signal date must carry a walk-forward forecast"
        assert decided.min() >= wf.oos_start
        assert decided.max() < wf.latest.date, "the target decided at the final close is never executed"
        expected = np.clip(cfg.target_vol / pred.loc[decided, column].to_numpy(dtype=float), 0.0, cfg.max_weight)
        np.testing.assert_allclose(signal[1:][executed], expected, rtol=1e-12, atol=0.0,
                                   err_msg=f"{key} weights must come from the historical {column} forecasts")
        trades = bt.net[key].trades
        assert len(trades) > 0
        assert trades["date"].min() > wf.oos_start, "no trade can precede the first OOS forecast's next open"

    # The latest forecast is kept apart from the historical series: the pred_ml value stored for
    # the last session comes from the walk-forward model of its block, not from the latest model.
    last = wf.latest.date
    assert last == r.last_session == pred.index[-1]
    last_refit = wf.refits.iloc[-1]
    assert pred.loc[last, "refit_date"] == last_refit["refit_date"]
    X_last = r.features.loc[[last], wf.feature_names]
    assert wf.models[last_refit["refit_date"]].predict(X_last)[0] == pred.loc[last, "pred_ml"]
    assert wf.latest_model.predict(X_last)[0] == wf.latest.point
    if last_refit["refit_date"] < last:
        assert wf.latest.train_end > last_refit["train_end"]


# ---------------------------------------------------------------------------------------
# 5. Latest forecast vs history: nothing is fitted on labels that were not yet observable
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("name", RESULTS)
def test_latest_and_historical_forecasts_respect_label_observability(request: pytest.FixtureRequest,
                                                                     name: str) -> None:
    r: ResearchResult = request.getfixturevalue(name)
    idx = r.features.index
    last = r.last_session
    assert last == idx[-1]
    for h, wf in r.forecasts.items():
        latest = wf.latest
        assert latest.date == last
        assert latest.train_end < last
        assert latest.train_end_label_date <= last
        p_train_end, p_label, p_cal_start, p_cal_end, p_cal_model_end = positions(
            idx, [latest.train_end, latest.train_end_label_date, latest.cal_start, latest.cal_end,
                  latest.cal_model_train_end])
        assert p_label == p_train_end + h, "the label of row p is observable at the close of p + h"
        assert p_cal_end + h <= len(idx) - 1
        assert p_cal_model_end + h <= p_cal_start, "companion model must be purged from its calibration rows"
        if wf.point_model_training == "all_observable":
            assert latest.train_end_label_date == last, "the point model uses every label observable today"

        pred = wf.predictions
        assert pred.index.is_monotonic_increasing and pred.index.is_unique
        assert pred.index[0] == wf.oos_start and pred.index[-1] == last
        assert (pred["refit_date"] <= pred.index).all(), "a forecast came from a model fitted after its date"

        refits = wf.refits
        p_refit = positions(idx, refits["refit_date"])
        assert (positions(idx, refits["train_end"]) + h <= p_refit).all()
        assert (positions(idx, refits["cal_end"]) + h <= p_refit).all()
        assert (positions(idx, refits["cal_model_train_end"]) + h <= positions(idx, refits["cal_start"])).all()
        assert (refits["predict_start"] == refits["refit_date"]).all()
        assert set(wf.models) == set(refits["refit_date"])

        # provenance: every historical forecast is reproduced by the model fitted at its refit date
        X = r.features.loc[:, wf.feature_names]
        for refit_date, block in pred.groupby("refit_date"):
            np.testing.assert_array_equal(wf.models[refit_date].predict(X.loc[block.index]),
                                          block["pred_ml"].to_numpy(dtype=float),
                                          err_msg=f"h={h}: forecasts of the block starting {refit_date}")

        # labels: exactly h sessions ahead, missing for the last h rows, equal to the definition
        labelled = pred["y_true"].notna().to_numpy()
        assert labelled[: len(pred) - h].all() and not labelled[len(pred) - h:].any()
        lab = pred.loc[labelled]
        assert (positions(idx, lab["label_date"]) - positions(idx, lab.index) == h).all()
        assert pred.loc[~labelled, "label_date"].isna().all()
        reference = forward_realized_vol_reference(r.returns, h).reindex(lab.index)
        np.testing.assert_allclose(lab["y_true"], reference, rtol=1e-10, atol=0.0)

    # causal regime history: every session is scored by a fit whose training ended before it
    fit_dates = r.regimes.fit_dates
    assert fit_dates is not None
    assert (fit_dates.to_numpy() < fit_dates.index.to_numpy()).all()


# ---------------------------------------------------------------------------------------
# 6. Provider failures and data-mode mismatches
# ---------------------------------------------------------------------------------------
class _RaisingMarketProvider(MarketDataProvider):
    """Market-data test double whose every fetch raises ``exc``."""

    name = "raising-market-test-provider"
    is_synthetic = False

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls: list[str] = []

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append(ticker)
        raise self.exc


class _RecordingSyntheticProvider(SyntheticProvider):
    def __init__(self, seed: int = SYNTHETIC_SEED) -> None:
        super().__init__(seed)
        self.calls: list[str] = []

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append(ticker)
        return super().fetch(ticker, start, end)


class _MarketProviderWithBrokenBenchmark(MarketDataProvider):
    """Market-mode test double: simulated bars for every symbol except ``broken``, which fails."""

    name = "market-test-provider"
    is_synthetic = False

    def __init__(self, broken: str) -> None:
        self.broken = broken
        self.calls: list[str] = []
        self._simulator = SyntheticProvider(SYNTHETIC_SEED)

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append(ticker)
        if ticker == self.broken:
            raise DataProviderError(f"simulated outage while loading {ticker}")
        return self._simulator.fetch(ticker, start, end)


@pytest.fixture
def forbid_synthetic_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if anything generates synthetic prices (a silent fallback)."""
    def forbidden(*_args: Any, **_kwargs: Any) -> pd.DataFrame:
        raise AssertionError("synthetic data were generated during a market-mode run")

    monkeypatch.setattr(SyntheticProvider, "fetch", forbidden)
    monkeypatch.setattr("src.data.providers.generate_synthetic_ohlcv", forbidden)


def test_provider_error_is_raised_not_replaced(forbid_synthetic_data: None) -> None:
    provider = _RaisingMarketProvider(DataProviderError("simulated outage: rate limited"))
    with pytest.raises(DataProviderError, match="simulated outage: rate limited"):
        run_research(market_config(), provider=provider, today=TODAY)
    assert provider.calls == ["SPY"]


def test_unexpected_provider_exception_is_wrapped(forbid_synthetic_data: None) -> None:
    provider = _RaisingMarketProvider(ConnectionError("network unreachable"))
    with pytest.raises(DataProviderError) as info:
        run_research(market_config(), provider=provider, today=TODAY)
    assert "network unreachable" in str(info.value)
    assert "no substitute data" in str(info.value).lower()
    assert isinstance(info.value.__cause__, ConnectionError)


def test_default_market_provider_failure_is_raised(monkeypatch: pytest.MonkeyPatch,
                                                   forbid_synthetic_data: None) -> None:
    """``provider=None`` in market mode uses Yahoo Finance; its failure must surface (no network here)."""
    calls: list[str] = []

    def failing_fetch(self: YFinanceProvider, ticker: str, start: date, end: date) -> pd.DataFrame:
        calls.append(ticker)
        raise DataProviderError("simulated Yahoo Finance outage")

    monkeypatch.setattr(YFinanceProvider, "fetch", failing_fetch)
    with pytest.raises(DataProviderError, match="simulated Yahoo Finance outage"):
        run_research(market_config(), today=TODAY)
    assert calls == ["SPY"]


def test_synthetic_provider_is_rejected_in_market_mode() -> None:
    provider = _RecordingSyntheticProvider()
    with pytest.raises(ResearchError) as info:
        run_research(market_config(), provider=provider, today=TODAY)
    assert not isinstance(info.value, DataProviderError)
    assert "market" in str(info.value) and "synthetic" in str(info.value)
    assert provider.calls == [], "nothing may be loaded from a provider that does not match the mode"


def test_market_provider_is_rejected_in_synthetic_mode() -> None:
    provider = _RaisingMarketProvider(AssertionError("fetch must not be called"))
    with pytest.raises(ResearchError) as info:
        run_research(synthetic_config(), provider=provider, today=TODAY)
    assert not isinstance(info.value, DataProviderError)
    assert "synthetic" in str(info.value)
    assert provider.calls == []


@pytest.mark.slow
def test_benchmark_failure_continues_without_benchmark_features() -> None:
    """A benchmark that cannot be loaded is dropped with a warning, never replaced by another symbol."""
    provider = _MarketProviderWithBrokenBenchmark(broken="QQQ")
    cfg = market_config("AAPL", "QQQ", tune=False)
    result = run_research(cfg, provider=provider, today=TODAY)
    assert provider.calls == ["AAPL", "QQQ"]
    assert result.is_synthetic is False and result.manifest["data_mode"] == "market"
    assert result.benchmark_features_used is False
    assert result.benchmark_prices is None and result.benchmark_meta is None
    assert not set(BENCHMARK_FEATURES) & set(result.features.columns)
    assert any("QQQ" in w and "without benchmark features" in w.lower() for w in result.warnings)
    assert result.manifest["data"]["benchmark"] is None


# ---------------------------------------------------------------------------------------
# 7. Insufficient history
# ---------------------------------------------------------------------------------------
def _numbers(message: str) -> set[int]:
    return {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", message)}


class _LateListingProvider(MarketDataProvider):
    """Market-mode test double: simulated bars that begin only on ``listed`` (a new listing)."""

    name = "late-listing-test-provider"
    is_synthetic = False

    def __init__(self, listed: date) -> None:
        self.listed = listed
        self._simulator = SyntheticProvider(SYNTHETIC_SEED)

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        return self._simulator.fetch(ticker, max(start, self.listed), end)


def test_history_below_the_basic_floor_fails_with_available_and_required_sessions() -> None:
    """Fewer than 63 usable sessions (BASIC_MIN_SESSIONS): no analysis at all, with a plain message."""
    listed, end = date(2026, 5, 1), date(2026, 6, 30)
    cfg = market_config(benchmark=None).with_updates(data={"start": "2025-01-01", "end": end.isoformat()})
    with pytest.raises(InsufficientHistoryError) as info:
        run_research(cfg, provider=_LateListingProvider(listed), today=TODAY)
    available = len(SyntheticProvider(SYNTHETIC_SEED).fetch("SPY", listed, end))
    required = 63
    assert available < required
    msg = str(info.value)
    assert {available, required} <= _numbers(msg), msg
    assert "newly listed" in msg and "try again later" in msg
    assert getattr(info.value, "n_available", available) == available
    assert getattr(info.value, "n_required", required) == required


def test_short_history_runs_the_short_tier_with_available_and_required_sessions() -> None:
    """About three years of history: not enough for the full protocol, so a short-history analysis."""
    start, end = date(2023, 7, 1), date(2026, 6, 30)
    cfg = synthetic_config(start=start.isoformat(), end=end.isoformat())
    result = run_research(cfg, today=TODAY)
    available = len(SyntheticProvider(SYNTHETIC_SEED).fetch("SPY", start, end))
    required = cfg.data.min_sessions
    assert available < required
    assert result.tier == "short"
    info = result.tier_info
    assert info["sessions"] == available and info["requirements"]["full"] == required
    assert {available, required} <= _numbers(info["explanation"]), info["explanation"]
    assert result.config == cfg and result.effective_config.model.tune is False


def test_full_tier_needs_the_walk_forward_requirement_not_only_min_sessions() -> None:
    """With the session floor lowered, the walk-forward requirement still decides the full tier."""
    start, end = "2023-07-01", "2026-06-30"
    cfg = synthetic_config(start=start, end=end, min_sessions=300)
    prices, _, _ = load_market_data("SPY", start, end, SyntheticProvider(SYNTHETIC_SEED),
                                    min_sessions=300, today=TODAY)
    features = build_features(prices, None, include_benchmark=False)
    available = len(prices) - modelling_start(features, cfg.features.warmup)
    required = minimum_history_rows(BACKTEST_HORIZON, cfg.model)
    assert 0 < available < required
    result = run_research(cfg, today=TODAY)
    assert result.tier == "short"
    assert result.tier_info["requirements"]["full"] == modelling_start(features, cfg.features.warmup) + required
    assert f"{result.tier_info['requirements']['full']:,}" in result.tier_info["explanation"]


# ---------------------------------------------------------------------------------------
# 8. Benchmark handling
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
def test_benchmark_equal_to_ticker_is_omitted_with_a_note(result_spy: ResearchResult) -> None:
    r = result_spy
    assert r.config.data.ticker == r.config.data.benchmark == "SPY"
    assert r.benchmark_features_used is False
    assert r.benchmark_prices is None and r.benchmark_meta is None
    assert not set(BENCHMARK_FEATURES) & set(r.features.columns)
    for wf in r.forecasts.values():
        assert not set(BENCHMARK_FEATURES) & set(wf.feature_names)
    assert any("benchmark" in n.lower() and "SPY" in n for n in r.notes), r.notes
    assert r.manifest["data"]["benchmark"] is None
    assert r.manifest["data"]["benchmark_features_used"] is False


@pytest.mark.slow
def test_synthetic_benchmark_features_are_built_from_the_benchmark(result_h5: ResearchResult) -> None:
    r = result_h5
    assert r.benchmark_features_used is True
    assert r.benchmark_meta is not None and r.benchmark_meta.ticker == "QQQ" and r.benchmark_meta.is_synthetic
    assert set(BENCHMARK_FEATURES) <= set(r.features.columns)
    for wf in r.forecasts.values():
        assert set(BENCHMARK_FEATURES) <= set(wf.feature_names)
    # the benchmark really is the synthetic QQQ series (not a substitute) ...
    direct = SyntheticProvider(SYNTHETIC_SEED).fetch("QQQ", date(2016, 1, 1), date(2026, 6, 30))
    np.testing.assert_array_equal(r.benchmark_prices["close"].to_numpy(),
                                  direct["close"].reindex(r.benchmark_prices.index).to_numpy())
    # ... and bench_mom_20 = ln(B_t / B_(t-20)) on the stock's sessions
    bench_close = r.benchmark_prices["close"].reindex(r.prices.index)
    expected = np.log(bench_close / bench_close.shift(20)).reindex(r.features.index)
    np.testing.assert_allclose(r.features["bench_mom_20"], expected, rtol=1e-10, atol=1e-12)
    assert not np.allclose(r.features["bench_mom_20"], r.features["mom_20"], equal_nan=True)
    assert r.features[BENCHMARK_FEATURES].notna().mean().min() > 0.95


@pytest.mark.slow
def test_no_benchmark_means_no_benchmark_features(result_no_bench: ResearchResult,
                                                   result_h5: ResearchResult) -> None:
    r = result_no_bench
    assert r.config.data.benchmark is None
    assert r.benchmark_features_used is False and r.benchmark_prices is None
    assert not set(BENCHMARK_FEATURES) & set(r.features.columns)
    assert any("benchmark" in n.lower() and "disabled" in n.lower() for n in r.notes), r.notes
    # the stock's own features (and the modelling start) do not depend on the benchmark
    pd.testing.assert_frame_equal(r.features, result_h5.features.drop(columns=BENCHMARK_FEATURES),
                                  check_exact=True)


# ---------------------------------------------------------------------------------------
# 9. Identical timestamps for every model comparison
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("name", RESULTS)
def test_models_are_compared_on_identical_timestamps(request: pytest.FixtureRequest, name: str) -> None:
    r: ResearchResult = request.getfixturevalue(name)
    for h, ev in r.evaluations.items():
        pred = r.forecasts[h].predictions
        counts = {}
        for segment, table in (("holdout", ev.holdout_losses), ("dev", ev.dev_losses)):
            assert list(table.index) == list(MODEL_COLUMNS)
            assert table["n"].nunique() == 1, f"h={h} {segment}: models scored on different row counts"
            assert table["start"].nunique() == 1 and table["end"].nunique() == 1
            rows = pred.loc[pred["segment"] == segment]
            values = rows[["y_true", *MODEL_COLUMNS.values()]].to_numpy(dtype=float)
            common = np.isfinite(values).all(axis=1)
            n = int(table["n"].iloc[0])
            assert n == int(common.sum()) > 0
            assert table["start"].iloc[0] == rows.index[common][0].date().isoformat()
            assert table["end"].iloc[0] == rows.index[common][-1].date().isoformat()
            y = rows["y_true"].to_numpy(dtype=float)[common]
            for model, column in MODEL_COLUMNS.items():
                expected = float(np.mean(qlike_losses(y, rows[column].to_numpy(dtype=float)[common])))
                assert table.loc[model, "QLIKE"] == pytest.approx(expected, rel=1e-12)
            counts[segment] = n
        assert (ev.holdout_comparison["n"] == counts["holdout"]).all()
        assert (ev.dev_comparison["n"] == counts["dev"]).all()
        assert ev.headline["n_holdout"] == counts["holdout"]


# ---------------------------------------------------------------------------------------
# 10. Units: volatilities are annualised decimals
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("name", RESULTS)
def test_volatility_values_are_annualised_decimals(request: pytest.FixtureRequest, name: str) -> None:
    r: ResearchResult = request.getfixturevalue(name)
    for h, wf in r.forecasts.items():
        pred = wf.predictions
        for column in ("y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper"):
            values = pred[column].dropna()
            assert len(values) > 0 and (values > 0).all(), f"h={h} {column}"
            assert 0.03 < float(values.median()) < 1.5, f"h={h} {column} median {values.median()}"
        assert pred[["pred_ml", "pred_hist", "pred_ewma", "lower", "upper"]].notna().all().all()
        assert (pred["lower"] <= pred["upper"]).all()
        # annualised with 252 sessions: comparable with the realised std of daily returns * sqrt(252)
        realised = float(r.returns.loc[pred.index].std() * math.sqrt(TRADING_DAYS))
        assert 0.5 < float(pred["pred_hist"].median()) / realised < 2.0
        latest = wf.latest
        for label, value in (("point", latest.point), ("lower", latest.lower), ("upper", latest.upper),
                             ("hist_vol", latest.hist_vol), ("ewma_vol", latest.ewma_vol)):
            assert 0.01 < value < 3.0, f"h={h} latest.{label} = {value}"
        assert latest.lower <= latest.upper
    for column in ("rv_20", "rv_60", "ewma_vol"):
        assert 0.03 < float(r.features[column].median()) < 1.5, column
    sizing = r.backtest.risk_sizing
    assert sizing is not None
    assert (sizing["target_vol"] == r.config.backtest.target_vol).all()
    assert ((sizing["realized_vol"] > 0.01) & (sizing["realized_vol"] < 1.5)).all()
