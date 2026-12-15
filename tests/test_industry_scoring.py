"""Numerical and structural contracts for the public, return-free evidence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.paired import holm
from src.industry.scoring import aggregate, date_statistics, score_study
from src.industry.source import Study


def scores_fixture():
    p = replace(
        Study.load(),
        members=("A", "B"),
        bootstrap_draws=199,
        sensitivity_blocks=(21, 126),
        weightings=("value", "equal"),
    )
    days = pd.bdate_range("2017-03-10", periods=610)
    rng = np.random.default_rng(9)
    frames = []
    for w in p.weightings:
        for h in p.horizons:
            for member in p.members:
                z = rng.lognormal(0.0, 0.15, size=len(days) - h)
                frame = pd.DataFrame(
                    {
                        "weighting": w,
                        "horizon": h,
                        "industry": member,
                        "date": days[:-h],
                        "label_date": days[h:],
                        "actual": 0.2 * z,
                    }
                )
                for m in p.models:
                    frame[m] = rng.uniform(0.15, 0.3, size=len(frame))
                frames.append(frame)
    return pd.concat(frames, ignore_index=True), p


def test_metrics_use_individual_losses_then_average_across_industries() -> None:
    frame, plan = scores_fixture()
    p = frame.query("weighting == 'value' and horizon == 5")
    stats, daily = aggregate(p, plan)
    assert len(daily) == 605 and stats["observations"] == 1210
    assert set(daily) == {"date", "label_date", "horizon", "weighting", *plan.models}
    assert "actual" not in daily and "industry" not in daily
    for name in plan.models:
        record = stats["metrics"][name]
        ratio = (p.actual / p[name]) ** 2
        loss = ratio - np.log(ratio) - 1
        assert record["qlike"] == pytest.approx(loss.mean())
        assert record["mae_pp"] == pytest.approx(100 * (p.actual - p[name]).abs().mean())
        assert record["variance_ratio"] == pytest.approx((p.actual**2).sum() / (p[name] ** 2).sum())
        np.testing.assert_allclose(daily[name], loss.groupby(p.date).mean())
    assert len(stats["industry"]) == 2
    assert stats["industry"][0]["name"] == "A"
    assert stats["industry"][0]["qlike"]["peers"] == pytest.approx(
        2 * daily.peers.mean() - stats["industry"][1]["qlike"]["peers"]
    )


def test_date_statistics_include_every_offset_and_exclude_straddling_targets() -> None:
    frame, plan = scores_fixture()
    p = frame.query("weighting == 'value' and horizon == 20")
    _, daily = aggregate(p, plan)
    stats = date_statistics(daily, plan)
    assert len(stats["yearly"]) == 3
    expected = daily.own - daily.peers
    c = stats["contrasts"]["own"]
    assert c["delta"] == pytest.approx(expected.mean())
    assert c["pct"] == pytest.approx(100 * expected.mean() / daily.own.mean())
    assert c["offsets"] == pytest.approx([expected.iloc[k::20].mean() for k in range(20)])
    assert c["worst_block"]["sum"] == pytest.approx(expected.rolling(63).sum().min())
    assert c["best_block"]["sum"] == pytest.approx(expected.rolling(63).sum().max())
    for year in stats["yearly"]:
        y = year["year"]
        keep = (daily.date.dt.year != y) & (daily.label_date.dt.year != y)
        assert year["omit"]["own"] == pytest.approx(expected[keep].mean())
    assert stats["path"][-1]["own"] == pytest.approx(expected.sum())
    assert c["tests"][0]["block"] == 63
    assert [t["block"] for t in c["tests"]] == [63, 21, 126]


def test_holm_family_has_exactly_four_tests_and_no_secondary_or_sensitivity_cells() -> None:
    frame, plan = scores_fixture()
    report, daily = score_study(frame, plan)
    assert len(report["panels"]) == 4
    assert len(daily) == 2 * (605 + 590)
    family = []
    for panel in report["panels"]:
        for c in panel["contrasts"].values():
            if panel["weighting"] == "value":
                family.append(c)
            else:
                assert c["adjusted_p"] is None
            assert all("adjusted_p" not in t for t in c["tests"][1:])
    assert len(family) == 4
    np.testing.assert_allclose([c["adjusted_p"] for c in family], holm([c["tests"][0]["p"] for c in family]))
    assert report["protocol_sha256"] == plan.digest
    shuffled, _ = score_study(frame.sample(frac=1, random_state=3), plan)
    assert report == shuffled


def test_score_never_drops_a_missing_date_or_member() -> None:
    frame, plan = scores_fixture()
    for bad in [
        frame.iloc[1:],
        frame.assign(own=np.nan),
        frame.assign(gjr=-1),
        frame.assign(industry="A"),
        frame.assign(weighting="value"),
        frame.assign(horizon=4),
        frame.assign(label_date=frame.date),
    ]:
        with pytest.raises(ValueError):
            score_study(bad, plan)
