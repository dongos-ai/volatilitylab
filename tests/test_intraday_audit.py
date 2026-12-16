"""Numerical and adversarial fixtures for the standalone intraday reanalysis."""

import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from scripts import audit_intraday as audit


def test_circular_samples_match_explicit_dates_with_gaps_and_tail():
    x = np.array([[0.1, 3], [np.nan, np.nan], [-2, 0], [2, 2], [8, -1]])
    rng = np.random.default_rng(19)
    expected = []
    for _ in range(301):
        a, b = rng.integers(5, size=2)
        expected.append(np.nanmean(x[[a, (a + 1) % 5, (a + 2) % 5, b, (b + 1) % 5]], axis=0))
    np.testing.assert_allclose(audit.draw_means(x, 3, 301, 19), expected)


def test_holm_preserves_original_order_ties_and_monotonicity():
    adjusted = audit.holm([0.018, 0.012, 0.6, 0.018, 0.012])
    np.testing.assert_allclose(adjusted, [0.06, 0.06, 0.6, 0.06, 0.06])
    np.testing.assert_allclose(audit.holm([0.55, 0.9, 0.04]), [1, 1, 0.12])


@pytest.mark.parametrize("damage", ["gap", "missing_day", "horizon", "score", "date", "negative", "infinity"])
def test_reject_damaged_calendar(damage):
    d = pd.read_csv(audit.EVIDENCE / "daily.csv.gz")
    if damage == "gap":
        d.loc[0, "included"] = False
        d.loc[0, list(audit.MODELS)] = np.nan
    elif damage == "missing_day":
        d = d.iloc[1:]
    elif damage == "horizon":
        d.loc[0, "horizon"] = 2
    elif damage == "score":
        d.loc[0, "jump"] = np.nan
    elif damage == "date":
        d.loc[0, "date"] = d.loc[1, "date"]
    elif damage == "negative":
        d.loc[0, "jump"] = -1
    else:
        d.loc[0, "jump"] = np.inf
    with pytest.raises(ValueError):
        audit.calendars(d)


def test_replay_published_daily_scores_and_reject_changed_inference():
    d = pd.read_csv(audit.EVIDENCE / "daily.csv.gz", float_precision="round_trip")
    summary = json.loads((audit.EVIDENCE / "summary.json").read_text())
    daily = audit.calendars(d)
    result = audit.audit_daily(daily, summary)
    assert len(result) == 4
    assert all(item["adjusted_p"] >= item["p"] for item in result)
    primary = summary["periods"]["primary"]
    primary["panels"]["1"]["contrasts"]["jump"]["blocks"][0]["p"] = -1
    with pytest.raises(ValueError, match="jump"):
        audit.audit_daily(daily, summary)


def test_reject_checksum_mismatch_before_parsing(tmp_path):
    path = tmp_path / "quotes.zip"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest"):
        audit.checked_bytes(path, "0" * 64)


@pytest.mark.parametrize("unit", [1000, 1000000])
def test_zip_parsing_respects_timestamp_precision_and_rejects_duplicate_minute(tmp_path, unit):
    year = 2024 if unit == 1000 else 2025
    month = pd.Timestamp(f"{year}-01-01", tz="UTC")
    start = int(month.timestamp()) * unit
    path = tmp_path / f"TEST-1m-{year}-01.zip"
    row = f"{start},0,0,0,5,0,{start + 60 * unit - 1},8,2,0,6,0\n"
    for n in [1, 2]:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(path.with_suffix(".csv").name, n * row)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if n == 1:
            stamps, bars, nshort = audit.read_month(path, digest, month)
            assert nshort == 0 and stamps[0] == int(month.timestamp()) // 60
            np.testing.assert_array_equal(bars, [[5, 8, 6, 2]])
        else:
            with pytest.raises(ValueError, match="clock"):
                audit.read_month(path, digest, month)


def test_impulse_and_nonshock_rotate_by_27_minutes():
    r = np.zeros((2, 60))
    r[0, [0, 1, 28, 29]] = (10, -2, 1, -1)
    value = np.ones_like(r)
    result = audit.impulses(r, value, value)
    w = 100 / 106
    p = 10 / (10 + np.sqrt(106 / 60))
    np.testing.assert_allclose(result[0], [w, w * p, 0.2 * w, w * p, 0.2 * w * p])
    np.testing.assert_array_equal(result[1], 0)


def test_target_omits_embargo_and_breaks_at_any_missing_hour():
    v = np.array([999, 300, 1, 3, np.nan, 9, 6.0])
    result = audit.future(v, 2)
    np.testing.assert_allclose(result / 8760, [2, np.nan, np.nan, 7.5, np.nan, np.nan, np.nan])


def test_gradient_certifies_intercept_and_slopes_and_rechecks_scaling():
    x = np.array([[-1.0], [1.0], [-1.0], [1.0]])
    y = np.array([3.0, 2.0, 1.0, 2.0])
    model = {"center": [0], "scale": [1], "slopes": [0], "intercept": np.log(2), "gradient": 0}
    a, b, norm = audit.certify(x, y, model, "test")
    assert norm == pytest.approx(0)
    np.testing.assert_allclose(np.exp(a + x @ b), 2)
    for key, bad in [("intercept", 0), ("slopes", [0.1]), ("scale", [2]), ("center", [-1])]:
        with pytest.raises(ValueError, match="test"):
            audit.certify(x, y, {**model, key: bad}, "test")


@pytest.mark.parametrize("h", [1, 6])
def test_mature_ratios_count_elapsed_hours_and_keep_valid_forecasts(h):
    y = np.array([4, 2, np.nan, 2, 3, 7, 1, 6, 9, np.nan, 3, 1.0])
    point = np.array([1, 2, 1, 2, 1, np.nan, 1, 1, 1, 1, 1, 1])
    q = audit.calibrate(y, point, h, window=3, minimum=2)
    for i in range(len(y)):
        ratios = [y[j] / point[j] for j in range(len(y)) if i - 3 < j + h + 1 <= i]
        if np.isfinite(ratios).sum() >= 2:
            expected = np.sqrt(point[i] * np.nanquantile(ratios, audit.PROBS))
            np.testing.assert_allclose(q[i], expected)
        else:
            assert np.isnan(q[i]).all()


def test_profile_recovery_of_known_slope_and_intercept_with_collinearity():
    # Set up a paired design with two identical regressors and one constant.
    # For b=(.3,.3,0) the correct ratio is 1 + .01*.3 times the signed regressor.
    x = np.array([-1.0, 1.0] * 40)
    inputs = np.column_stack((x, x, np.ones(len(x))))
    ratio = 1 + 0.003 * x
    y = ratio * np.exp(0.1 + 0.6 * x)
    a, b = audit.profile_fit(inputs, y)
    assert a == pytest.approx(0.1, abs=1e-11)
    np.testing.assert_allclose(b, [0.3, 0.3, 0], atol=1e-11)


def test_robust_profile_scale_equivariance_and_stationarity():
    rng = np.random.default_rng(661)
    x = rng.normal(size=(1600, 6))
    y = np.exp(0.7 * x[:, 2] + 0.2 * rng.standard_t(5, len(x)))
    y[100] *= 500
    a, b = audit.profile_fit(x, y)
    ratio = y / np.exp(a + x @ b)
    assert ratio.mean() == pytest.approx(1, abs=1e-12)
    np.testing.assert_allclose((x.T @ (1 - ratio)) / len(y) + 0.01 * x.var(axis=0) * b, 0, atol=2e-12)
    a2, b2 = audit.profile_fit(x, 10 * y)
    np.testing.assert_allclose(a2, a + np.log(10), atol=1e-11)
    np.testing.assert_allclose(b2, b, atol=1e-11)


def constant_panel(folder, h=6):
    # 1,000 forecast rows give at least 960 mature observations for a short tail.
    cutoff = pd.date_range(audit.FIRST - 4608 * audit.HOUR, periods=5608, freq="h")
    origins = cutoff[-1000:]
    x = np.zeros((len(cutoff), 18))
    v = np.full(len(cutoff), 1 / 8760)
    labels = [k + "_" + q for k in audit.RATIOS for q in audit.PROB_COLS]
    panel = pd.DataFrame(1.0, index=origins, columns=audit.MODELS)
    panel["fit"] = pd.date_range("2022-10-30", periods=7, freq="168h", tz="UTC")[
        (64 + np.arange(len(origins))) // 168
    ]
    panel["y"] = panel["y5"] = 1.0
    panel.loc[origins[-h - 1] :, ["y", "y5"]] = np.nan
    panel["state"] = "ordinary"
    panel[labels] = 1.0
    panel.loc[: origins[959 + h], labels] = np.nan
    info = []
    for t in panel.fit.unique():
        last = t - (h + 1) * audit.HOUR
        info.append(
            {
                "first_origin": (last - 4319 * audit.HOUR).isoformat(),
                "latest_origin": last.isoformat(),
                "latest_label": t.isoformat(),
                "count": 4320,
                "cutoff": t.isoformat(),
                "horizon": h,
                "models": {
                    k: {
                        "intercept": 0.0,
                        "iterations": 0,
                        "center": [0] * n,
                        "scale": [1] * n,
                        "slopes": [0] * n,
                        "gradient": 0.0,
                    }
                    for k, n in zip(audit.MODELS[1:], (8, 11, 16, 17, 17), strict=True)
                },
            }
        )
    panel.to_parquet(folder / "sample.parquet")
    (folder / "sample.json").write_text(json.dumps(info))
    return ("sample", h, cutoff, x, v, v.copy())


def test_raw_and_panel_audit_rebuild_identical_forecasts(tmp_path):
    args = constant_panel(tmp_path)
    raw, raw_stats = audit.reconstruct(None, *args)
    stored, stats = audit.reconstruct(tmp_path, *args)
    pd.testing.assert_frame_equal(raw, stored)
    assert stats["max_refit_log_error"] < 1e-14
    assert raw_stats == {"fits": 35, "origin_rows": 1000, "forecasts": 6000, "quantiles": 34 * 7 * 7}
    assert stored.iloc[-1].reversal == 1
    assert np.isnan(stored.iloc[-1].y)


@pytest.mark.parametrize(
    "bad", ["gradient", "label", "count", "fit", "trailing", "y", "y5", "jump_q95", "state", "calendar"]
)
def test_reject_inconsistent_fit_and_reported_forecasts(tmp_path, bad):
    args = constant_panel(tmp_path)
    data = tmp_path / "sample.parquet"
    meta = tmp_path / "sample.json"
    ledger = json.loads(meta.read_text())
    panel = pd.read_parquet(data)
    if bad == "gradient":
        ledger[-1]["models"]["jump"]["slopes"][0] = 0.5
    elif bad == "label":
        ledger[0]["latest_label"] = ledger[1]["latest_label"]
    elif bad == "count":
        ledger[0]["count"] -= 1
    elif bad == "fit":
        panel.loc[panel.index[0], "fit"] += audit.HOUR
    elif bad == "state":
        panel.loc[panel.index[0], "state"] = "high"
    elif bad == "calendar":
        panel = panel.iloc[1:]
    else:
        panel.loc[panel.index[-20], bad] = 2.0
    panel.to_parquet(data)
    meta.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="sample"):
        audit.reconstruct(tmp_path, *args)


def test_diagnostics_count_finite_elements_and_fail_on_mask_or_tolerance_changes():
    errors = audit.Comparisons()
    errors.check("a", [np.nan, 0.0, 3.0], [np.nan, 1.0, 3.0], "run", atol=1.0, rtol=0.0)
    errors.check("a", -1.0, -1.0, "run", atol=1.0, rtol=0.0)
    assert errors.metrics == {"a": {"atol": 1.0, "rtol": 0.0, "n": 3, "max_abs": 1.0}}
    with pytest.raises(ValueError, match="tolerance"):
        errors.check("a", 1.0, 1.0, "run")
    with pytest.raises(ValueError, match="gap pattern"):
        errors.check("b", 2.0, np.nan, "run")
    with pytest.raises(ValueError, match="run"):
        errors.check("b", np.inf, np.inf, "run")
    with pytest.raises(ValueError, match="run"):
        errors.check("b", [1.0], 1.0, "run")
    with pytest.raises(ValueError, match="run"):
        errors.check("b", 1.0, np.nextafter(1.0, 2.0), "run", atol=0, rtol=0)


def test_nonshock_independent_response_handles_missing_hours_and_flat_minutes():
    r = np.zeros((3, 60))
    r[0, 54:56] = [10, -2]
    r[1, 55] = 10
    r[2, [0, 3]] = [np.nan, 100]
    cash = np.ones_like(r)
    cash[0, 54] = 0.0
    out = audit.impulses(r, cash, cash)
    np.testing.assert_allclose(out[0], [100 / 104, 0, 20 / 104, 0, 0])
    np.testing.assert_array_equal(out[1:], 0)


def test_iterative_rank_matches_naive_recompute_with_ties_and_gaps():
    x = np.random.default_rng(191).integers(5, size=300).astype(float)
    x[::3] = np.nan
    x[100:130] = np.nan
    actual = audit.ranked(x, 25, 14, audit.PROBS)
    expected = np.full_like(actual, np.nan)
    for i in range(len(x)):
        values = x[max(0, i - 24) : i + 1]
        if np.isfinite(values).sum() >= 14:
            expected[i] = np.nanquantile(values, audit.PROBS)
    np.testing.assert_allclose(actual, expected)
