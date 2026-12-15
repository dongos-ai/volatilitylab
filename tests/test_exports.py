"""Tests for downloadable exports (CSV / JSON / Markdown / ZIP) and the on-disk run artifacts.

Uses the real synthetic pipeline results cached by ``tests.test_reporting.build_result``.
"""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.config import ResearchConfig
from src.pipeline import ResearchResult
from src.reporting import exports as ex
from src.reporting.artifacts import SYNTHETIC_MARKER, save_run_artifacts
from tests.test_reporting import as_market, build_result

SYN_LINE = "# SYNTHETIC DEMO DATA — simulated prices, not real market data"
CSV_FUNCS = (ex.metrics_csv, ex.per_fold_csv, ex.per_year_csv, ex.trades_csv, ex.equity_csv,
             ex.backtest_metrics_csv)


@pytest.fixture(scope="module")
def result5() -> ResearchResult:
    return build_result(5)


@pytest.fixture(scope="module")
def result20() -> ResearchResult:
    return build_result(20)


def _lines(data: bytes) -> list[str]:
    return data.decode("utf-8").split("\n")


# ---------------------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------------------
def test_filenames_prefixed_for_synthetic_and_contain_run_id(result20: ResearchResult) -> None:
    name = ex.export_filename(result20, "predictions_h20", ".csv")
    assert name == f"SYNTHETIC_DEMO_DATA_predictions_h20_{result20.run_id}.csv"
    market = as_market(result20)
    mname = ex.export_filename(market, "predictions_h20", "csv")
    assert mname == f"predictions_h20_{market.run_id}.csv" and not mname.startswith("SYNTHETIC")
    weird = as_market(result20)
    weird.run_id = "run with/odd:chars"
    assert ex.export_filename(weird, "x", "csv") == "x_run_with_odd_chars.csv"


@pytest.mark.parametrize("fn", CSV_FUNCS + (ex.predictions_csv,))
def test_csv_header_lines(result20: ResearchResult, fn) -> None:
    lines = _lines(fn(result20))
    assert lines[0] == SYN_LINE
    assert lines[1] == f"# run_id={result20.run_id}"
    mlines = _lines(fn(as_market(result20)))
    assert mlines[0] == f"# run_id={as_market(result20).run_id}"
    assert not any("SYNTHETIC DEMO DATA —" in ln for ln in mlines[:5])


def test_json_exports_carry_data_mode(result20: ResearchResult) -> None:
    for fn in (ex.latest_forecast_json, ex.config_json, ex.manifest_json):
        obj = json.loads(fn(result20))
        assert obj["data_mode"] == "SYNTHETIC DEMO DATA", fn.__name__
        assert obj["run_id"] == result20.run_id
        mobj = json.loads(fn(as_market(result20)))
        assert mobj["data_mode"] == "market", fn.__name__


# ---------------------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------------------
def test_predictions_csv_round_trip_equals_frame(result5: ResearchResult) -> None:
    for h in (5, 20):
        original = result5.forecasts[h].predictions
        back = ex.read_export_csv(ex.predictions_csv(result5, h))
        assert list(back.columns) == ["date", "y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper",
                                      "segment", "fold", "refit_date", "label_date", "in_interval"]
        assert len(back) == len(original)
        assert (pd.to_datetime(back["date"]).to_numpy() == original.index.to_numpy()).all()
        for col in ("y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper", "in_interval"):
            np.testing.assert_array_equal(back[col].to_numpy(dtype=float), original[col].to_numpy(dtype=float))
        for col in ("refit_date", "label_date"):
            got = pd.to_datetime(back[col])
            exp = pd.Series(original[col].to_numpy())
            assert (got.isna().to_numpy() == exp.isna().to_numpy()).all()
            assert (got[exp.notna().to_numpy()].to_numpy() == exp[exp.notna()].to_numpy()).all()
        for col in ("segment", "fold"):
            assert back[col].fillna("").astype(str).tolist() == original[col].astype(str).tolist()
        assert (back["segment"] == "unlabeled").sum() == h and back.loc[back["segment"] == "unlabeled", "y_true"].isna().all()


def test_latest_forecast_json_is_separate_and_complete(result5: ResearchResult) -> None:
    obj = json.loads(ex.latest_forecast_json(result5))
    assert obj["kind"].startswith("LATEST FORECAST")
    assert [f["horizon_sessions"] for f in obj["latest_forecasts"]] == [5, 20]
    for item in obj["latest_forecasts"]:
        lf = result5.forecasts[item["horizon_sessions"]].latest
        assert item["point_forecast_vol"] == lf.point
        assert item["interval_lower_vol"] == lf.lower and item["interval_upper_vol"] == lf.upper
        assert item["train_end"] == lf.train_end.strftime("%Y-%m-%d")
        assert item["n_calibration"] == lf.n_cal
    single = json.loads(ex.latest_forecast_json(result5, 20))
    assert len(single["latest_forecasts"]) == 1
    with pytest.raises(KeyError):
        ex.latest_forecast_json(result5, 7)


def test_metrics_csv_matches_evaluation_tables(result5: ResearchResult) -> None:
    df = ex.read_export_csv(ex.metrics_csv(result5))
    assert set(df["horizon"]) == {5, 20} and set(df["segment"]) == {"dev", "holdout"}
    loss = df[df["row_type"] == "loss"]
    cmp = df[df["row_type"] == "comparison"]
    assert len(loss) == 2 * 2 * 3 and len(cmp) == 2 * 2 * 2
    for h, ev in result5.evaluations.items():
        for seg, lt, ct in (("dev", ev.dev_losses, ev.dev_comparison), ("holdout", ev.holdout_losses, ev.holdout_comparison)):
            for model in ("ml", "hist", "ewma"):
                row = loss[(loss["horizon"] == h) & (loss["segment"] == seg) & (loss["model"] == model)].iloc[0]
                for m in ("MAE", "RMSE", "QLIKE"):
                    assert row[m] == lt.loc[model, m]
                assert row["n"] == lt.loc[model, "n"] and row["start"] == lt.loc[model, "start"]
            for base in ("hist", "ewma"):
                row = cmp[(cmp["horizon"] == h) & (cmp["segment"] == seg) & (cmp["baseline"] == base)].iloc[0]
                ref = ct.loc[f"ml vs {base}"]
                assert row["qlike_improvement_pct"] == ref["qlike_improvement_pct"]
                assert row["dm_pvalue_qlike"] == ref["dm_pvalue_qlike"]
                assert row["verdict"] == ref["verdict"]


def test_per_fold_and_per_year_csv(result5: ResearchResult) -> None:
    pf = ex.read_export_csv(ex.per_fold_csv(result5))
    for h, ev in result5.evaluations.items():
        sub = pf[pf["horizon"] == h].set_index("fold")
        assert list(sub.index) == list(ev.per_fold.index)
        np.testing.assert_array_equal(sub["qlike_ml"].to_numpy(), ev.per_fold["qlike_ml"].to_numpy())
        hold = ev.holdout_intervals.by_fold
        assert sub.loc["H", "interval_coverage"] == hold.loc["H", "realized_coverage"]
    py = ex.read_export_csv(ex.per_year_csv(result5))
    for h, ev in result5.evaluations.items():
        sub = py[py["horizon"] == h].set_index("year")
        assert list(sub.index) == list(ev.per_year.index)
        np.testing.assert_array_equal(sub["ml_vs_best_baseline_pct"].to_numpy(),
                                      ev.per_year["ml_vs_best_baseline_pct"].to_numpy())


def test_trades_and_equity_csv(result20: ResearchResult) -> None:
    bt = result20.backtest
    trades = ex.read_export_csv(ex.trades_csv(result20))
    assert len(trades) == sum(len(bt.net[k].trades) for k in ("buy_hold", "vt_hist", "vt_ml"))
    for key in ("buy_hold", "vt_hist", "vt_ml"):
        sub = trades[trades["strategy"] == key]
        np.testing.assert_array_equal(sub["cost"].to_numpy(), bt.net[key].trades["cost"].to_numpy())
        assert sub["action"].iloc[-1] == "LIQUIDATE"          # forced final exit is in the log
    eq = ex.read_export_csv(ex.equity_csv(result20))
    assert len(eq) == len(bt.net["vt_ml"].daily)
    for key in ("buy_hold", "vt_hist", "vt_ml"):
        np.testing.assert_array_equal(eq[f"{key}_equity_net"].to_numpy(), bt.net[key].daily["equity"].to_numpy())
        np.testing.assert_array_equal(eq[f"{key}_equity_gross"].to_numpy(), bt.gross[key].daily["equity"].to_numpy())
        # exposure uses the pre-liquidation weight (the 'weight' column is 0 on the final row)
        np.testing.assert_array_equal(eq[f"{key}_exposure"].to_numpy(), bt.net[key].daily["exposure"].to_numpy())
    assert eq["vt_ml_exposure"].iloc[-1] > 0 and bt.net["vt_ml"].daily["weight"].iloc[-1] == 0
    hold = pd.to_datetime(eq["date"]) >= bt.holdout_start
    assert (eq["in_forecast_holdout"].astype(bool) == hold).all()


def test_backtest_metrics_csv(result20: ResearchResult) -> None:
    bt = result20.backtest
    df = ex.read_export_csv(ex.backtest_metrics_csv(result20))
    net = df[(df["section"] == "net") & (df["metric"] == "sharpe")].set_index("strategy")["value"]
    for key in ("buy_hold", "vt_hist", "vt_ml"):
        assert net[key] == pytest.approx(float(bt.metrics_net.loc[key, "sharpe"]), rel=1e-15)
    cs = df[df["section"] == "cost_sensitivity"]
    assert set(cs["cost_bps"]) == {float(b) for b in result20.config.backtest.cost_sensitivity_bps}
    ann = df[df["section"] == "annual_return"]
    assert set(ann["year"]) == set(bt.annual_returns.index)


def test_config_json_rebuilds_identical_config(result20: ResearchResult) -> None:
    obj = json.loads(ex.config_json(result20))
    rebuilt = ResearchConfig.from_dict(obj["config"])
    assert rebuilt == result20.config
    assert obj["config_hash"] == rebuilt.config_hash() == result20.config.config_hash()


def test_manifest_serialises_missing_timestamps_as_null() -> None:
    from src.reporting.manifest import _jsonable

    assert _jsonable(pd.NaT) is None
    assert _jsonable({"a": pd.NaT, "b": [pd.Timestamp("2024-01-02"), pd.NaT]}) == {"a": None, "b": ["2024-01-02", None]}


def test_report_md_bytes(result20: ResearchResult) -> None:
    text = ex.report_md(result20).decode("utf-8")
    assert text.startswith("> **SYNTHETIC DEMO DATA")


# ---------------------------------------------------------------------------------------
# Bundle and artifacts
# ---------------------------------------------------------------------------------------
def test_bundle_zip_contents(result5: ResearchResult) -> None:
    data = ex.bundle_zip(result5)
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = zf.namelist()
    expected_bases = ["predictions_h5", "predictions_h20", "latest_forecast", "metrics", "per_fold", "per_year",
                      "backtest_trades", "backtest_equity", "backtest_metrics", "config", "manifest", "report"]
    files = ex.export_files(result5)
    assert names == ["README.txt", *files]
    for base in expected_bases:
        assert any(n.startswith(f"SYNTHETIC_DEMO_DATA_{base}_{result5.run_id}.") for n in names), base
    for name, payload in files.items():
        assert zf.read(name) == payload, name
    readme = zf.read("README.txt").decode("utf-8")
    assert readme.startswith("SYNTHETIC DEMO DATA")
    assert "\nVolatilityLab - export bundle\n" in readme
    for name in files:
        assert name in readme
    assert zf.testzip() is None
    assert ex.bundle_zip(result5) == data          # deterministic bytes
    mnames = zipfile.ZipFile(io.BytesIO(ex.bundle_zip(as_market(result5)))).namelist()
    assert not any(n.startswith("SYNTHETIC") for n in mnames)
    assert "SYNTHETIC DEMO DATA" not in zipfile.ZipFile(io.BytesIO(ex.bundle_zip(as_market(result5)))).read(
        "README.txt").decode("utf-8").split("\n")[0]


def test_save_run_artifacts(tmp_path, result5: ResearchResult) -> None:
    directory = save_run_artifacts(result5, tmp_path, include_bundle=True)
    assert directory == tmp_path / result5.run_id
    names = {p.name for p in directory.iterdir()}
    for required in ("predictions_h5.parquet", "predictions_h20.parquet", "latest_forecasts.json",
                     "regime_probabilities.parquet", "backtest_equity.parquet", "backtest_trades.parquet",
                     "manifest.json", "report.md", SYNTHETIC_MARKER, ex.bundle_filename(result5)):
        assert required in names, required
    back = pd.read_parquet(directory / "predictions_h20.parquet")
    pd.testing.assert_frame_equal(back, ex.predictions_frame(result5, 20), check_index_type=False)
    assert back.attrs.get("data_mode") == "SYNTHETIC DEMO DATA"
    regimes = pd.read_parquet(directory / "regime_probabilities.parquet")
    k = result5.regimes.n_states
    np.testing.assert_allclose(regimes[[f"S{i}" for i in range(1, k + 1)]].sum(axis=1), 1.0, atol=1e-9)
    assert (regimes["state"].to_numpy() == result5.regimes.assignments.to_numpy()).all()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_mode"] == "SYNTHETIC DEMO DATA" and manifest["run_id"] == result5.run_id
    assert (directory / "report.md").read_text(encoding="utf-8").startswith("> **SYNTHETIC DEMO DATA")
    assert "SYNTHETIC DEMO DATA" in (directory / SYNTHETIC_MARKER).read_text(encoding="utf-8")
    trades = pd.read_parquet(directory / "backtest_trades.parquet")
    assert len(trades) == len(ex.trades_frame(result5))


def test_market_artifacts_have_no_synthetic_marker(tmp_path, result20: ResearchResult) -> None:
    market = as_market(result20)
    directory = save_run_artifacts(market, tmp_path)
    assert not (directory / SYNTHETIC_MARKER).exists()
    assert not any(p.suffix == ".zip" for p in directory.iterdir())
    assert json.loads((directory / "latest_forecasts.json").read_text(encoding="utf-8"))["data_mode"] == "market"


def test_gjr_comparison_is_separate_from_baseline_exports_and_reconciles(result5, tmp_path):
    from src.reporting.artifacts import save_run_artifacts

    data = ex.gjr_holdout_csv(result5)
    assert data.decode("utf-8").startswith(SYN_LINE)
    table = ex.read_export_csv(data)
    folder = save_run_artifacts(result5, tmp_path)
    parquet = pd.read_parquet(folder / "gjr_holdout.parquet")
    assert set(table.horizon) == {5, 20}
    assert len(parquet) == len(table)
    assert "GJR-GARCH" in (folder / "report.md").read_text(encoding="utf-8")
    for h in (5, 20):
        test = table[table.horizon == h]
        summary = result5.manifest["forecasts"][str(h)]["gjr_holdout"]
        assert summary == result5.gjr_holdout[h].summary
        assert summary["n"] == len(test)
        assert summary["delta"] == pytest.approx((test.qlike_gjr - test.qlike_ml).mean())
        assert (test.refit_date <= test.date).all() and (test.label_date > test.date).all()
        assert (test.n_returns <= 2520).all()
        assert test.pred_gjr.min() > 0
        assert test.pred_ml.tolist() == pytest.approx(list(parquet[parquet.horizon == h].pred_ml))
