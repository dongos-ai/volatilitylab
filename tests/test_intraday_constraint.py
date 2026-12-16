"""Check signs, blocked inference, serving refits, period boundaries and evidence integrity."""

import shutil

import numpy as np
import pandas as pd
import pytest

from scripts.constraint import main
from src.intraday import constraint as study
from src.intraday import encode
from src.intraday.constraint_model import METHODS
from src.intraday.features import HOUR
from src.intraday.walk import ANCHOR


def test_paired_draws_match_direct_date_indexing_and_two_step_holm():
    result = study.verify()
    public = result["periods"]["primary"]
    data = study.read_day(study.PUBLIC)
    d = data.loc[data.date < "2025-10-01"].groupby("date")[list(METHODS)].mean()
    mask = d.notna().all(axis=1).to_numpy()
    diff = d[["controls", "har"]].to_numpy() - d[["restricted"]].to_numpy()
    reference = np.nanmean(diff, axis=0)
    n = len(d)
    rng = np.random.default_rng(197407)
    sampled = np.empty((99_999, 2))
    for start in range(0, len(sampled), 256):
        part = sampled[start : start + 256]
        block = rng.integers(n, size=(len(part), -(-n // 14)))
        indices = ((block[:, :, None] + np.arange(14)) % n).reshape(len(part), -1)[:, :n]
        weight = mask[indices].sum(axis=1)
        for j in range(2):
            part[:, j] = np.nan_to_num(diff[:, j])[indices].sum(axis=1) / weight
    p = ((abs(sampled - reference) >= abs(reference)).sum(axis=0) + 1) / 100_000
    raw = p.argsort()
    first, second = raw
    expected = {first: min(1, 2 * p[first]), second: min(1, max(2 * p[first], p[second]))}
    bounds = 2 * reference - np.quantile(sampled, [0.9875, 0.0125], axis=0)
    for i, k in enumerate(("controls", "har")):
        test = public["tests"][k]
        assert test["delta"] == pytest.approx(reference[i], abs=1e-12)
        assert test["p"] == p[i] and test["holm"] == expected[i]
        np.testing.assert_allclose([test["lo"], test["hi"]], bounds[:, i], atol=1e-12, rtol=0)
    assert public["tests"]["controls"]["improved"]
    # Intervals have a fixed level. Holm uses the full remaining alpha on the second step.
    harsh = public["tests"]["har"]
    assert harsh["delta"] < 0 < harsh["hi"] and harsh["holm"] < 0.05 and not harsh["improved"]
    assert "tests" not in result["periods"]["stress"] and "tests" not in result["avax"]


def test_final_origins_cannot_cross_september_or_use_other_target_filters():
    origins = pd.date_range("2025-09-28", periods=24 * 5, freq="h", tz="UTC") - HOUR
    f = pd.DataFrame(1.0, index=origins, columns=[*METHODS, "y"])
    f["y5"] = np.nan
    f["q10"] = np.nan
    f.iloc[48, 3] = 9.0
    scored = study._daily(f, "2025-09-28", "2025-10-01")
    np.testing.assert_array_equal(scored[:2], 0)
    assert np.isnan(scored[2]).all()
    f.iloc[5, 1] = np.nan
    assert np.isnan(study._daily(f, "2025-09-28", "2025-10-01")[0]).all()


def test_worst_week_ignores_incomplete_buckets_and_breaks_ties_by_earliest():
    dates = pd.date_range(ANCHOR, periods=25, freq="D")
    values = np.ones((25, 3))
    values[7:14] = 20
    values[7] = np.nan
    values[21:] = 100
    values[14:21, 1] = 5
    weeks = study._weeks(dates, values)
    assert weeks["har"]["start"] == "2023-01-15"
    assert weeks["controls"]["start"] == weeks["restricted"]["start"] == "2023-01-01"
    # Only the named week is omitted. Other partial weeks stay in the comparison.
    assert weeks["controls"]["without"]["means"]["controls"] == pytest.approx(np.nanmean(values[7:, 0]))


def test_distinct_serving_windows_and_pre_event_market_signs():
    public = study.read_json(study.PUBLIC / "summary.json")
    data = study.read_day(study.PUBLIC)
    active = data.loc[data.included == 1]
    for name, part in public["periods"].items():
        sl = active[(active.date >= part["start"]) & (active.date < part["end_exclusive"])]
        hours = pd.to_datetime(sl.date.unique(), utc=True).repeat(24) + pd.to_timedelta(
            np.tile(np.arange(24), part["days"]), unit="h"
        )
        left = hours - HOUR
        sundays = left - pd.to_timedelta((left.dayofweek + 1) % 7, unit="D")
        selected = set(sundays.strftime("%Y-%m-%d"))
        records = [f[d] for f in public["fits"].values() for d in selected]
        assert len(records) == part["kkt"]["windows"]
        assert sum(r["controls"] < 0 for r in records) == part["kkt"]["boundary"]
        for asset, z in sl.groupby("asset"):
            rest = sl[sl.asset != asset]
            for method in ("har", "controls"):
                assert part["omit_market"][asset]["delta"][method] == pytest.approx(
                    (rest[method] - rest.restricted).mean()
                )
            if name == "primary":
                assert z.controls.mean() > z.restricted.mean() > z.har.mean()
        if name == "stress":
            following = sl.date.between("2025-10-12", "2025-10-18")
            delta = sl.controls - sl.restricted
            assert (delta[following].sum() / delta.sum()) * 100 == pytest.approx(104.10, abs=0.005)


@pytest.mark.parametrize(
    "fault",
    ["gradient", "future", "delta", "sign", "missing", "week", "stress", "boundary", "posthoc", "extra"],
)
def test_resealing_a_fabricated_claim_cannot_make_it_valid(tmp_path, fault):
    for p in study.PUBLIC.iterdir():
        shutil.copyfile(p, tmp_path / p.name)
    path = tmp_path / "summary.json"
    report = study.read_json(path)
    main_panel = report["periods"]["primary"]
    records = report["fits"][study.ASSETS[0]]
    if fault == "gradient":
        next(iter(records.values()))["free_max"] = 1e-5
    elif fault == "future":
        records["2027-01-01"] = records.pop(next(iter(records)))
    elif fault == "delta":
        main_panel["tests"]["controls"]["delta"] *= -1
    elif fault == "sign":
        main_panel["tests"]["har"]["improved"] = True
    elif fault == "missing":
        report["coverage"][study.ASSETS[0]]["minutes"] += 1
    elif fault == "week":
        main_panel["worst_week"]["restricted"]["start"] = "2024-01-01"
    elif fault == "stress":
        report["periods"]["stress"]["tests"] = {}
    elif fault == "boundary":
        main_panel["kkt"]["boundary"] += 1
    elif fault == "posthoc":
        report["avax"]["post_hoc"] = False
    else:
        (tmp_path / "unapproved.csv").write_text("not public")
    path.write_bytes(encode(report))
    (tmp_path / "SHA256SUMS").write_bytes(study.checksums(tmp_path))
    with pytest.raises(ValueError):
        study.verify(tmp_path)


def test_replay_cannot_use_public_packet_as_cache_or_overwrite_existing_results(tmp_path):
    for args in (["--out", str(tmp_path)], ["--cache", str(study.PUBLIC)], ["--workers", "4"]):
        with pytest.raises(SystemExit):
            main(["replay", *args])
