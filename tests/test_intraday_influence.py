"""Forensic checks on labels, archive sequencing and the fixed AVAX denominator."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import influence as cli
from scripts.audit_intraday import profile_fit
from src.intraday import influence as case


def test_information_cutoff_and_exact_six_label_intersection():
    all_dates = pd.date_range(case.FIT - 5000 * case.HOUR, case.FIT + case.WEEK, freq="h")
    sample = case.training(all_dates, case.FIT)
    assert len(sample) == 4320
    assert sample[-1] + 7 * case.HOUR == case.FIT
    assert sample[0] + 7 * case.HOUR == case.FIT - 4319 * case.HOUR
    expected = pd.date_range("2025-10-10 15:00", "2025-10-10 20:00", tz="UTC", freq="h")
    assert case.overlaps(sample, case.EVENT).equals(expected)
    assert case.overlaps(sample, case.EVENT - case.WEEK).equals(expected - case.WEEK)
    assert expected[-1] + 7 * case.HOUR < case.FIT
    assert len(case.overlaps(sample, case.FIT)) == 0


def test_fit_is_invariant_to_unknown_labels_but_a_false_profile_fails():
    rng = np.random.default_rng(562)
    clock = pd.date_range(case.FIT - 4500 * case.HOUR, case.FIT + case.WEEK, freq="h")
    x = pd.DataFrame(rng.normal(size=(len(clock), 2)), index=clock, columns=["other", "log_168"])
    y = pd.Series(np.exp(0.25 * x.log_168 + rng.normal(size=len(clock))))
    fit = case.training(clock, case.FIT)
    block = clock[clock >= case.FIT]
    pred, before = case.estimate(x, y, fit, block, profile_fit)
    y.loc[clock + 7 * case.HOUR > case.FIT] *= 1e6
    actual, after = case.estimate(x, y, fit, block, profile_fit)
    np.testing.assert_array_equal(pred, actual)
    assert before == after
    with pytest.raises(ValueError, match="independent log variance"):
        case.estimate(x, y, fit, block, lambda u, v: (0, np.zeros(2)))


def artificial_tape():
    minutes = pd.date_range(case.EVENT.normalize(), periods=1440, freq="min")
    spike = case.BOUNDARY - pd.Timedelta(minutes=1)
    times = minutes.repeat(np.where(minutes == spike, 4, 1))
    price = np.ones(len(times))
    price[times == spike] = [1.0, 1.1, 1.2, 1.2]
    trades = pd.DataFrame(
        {
            "ident": np.arange(len(times)),
            "price": price,
            "qty": 1.0,
            "cash": price,
            "clock": times.as_unit("us").asi8,
            "buyer_maker": False,
        }
    )
    bars = pd.DataFrame(
        1.0, index=minutes, columns=["open", "high", "low", "close", "base", "quote", "buy_base", "buy"]
    )
    bars["trades"] = 1
    bars.loc[spike, ["high", "close", "base", "quote", "buy_base", "buy", "trades"]] = [
        1.2,
        1.2,
        4,
        4.5,
        4,
        4.5,
        4,
    ]
    return trades, bars


def test_tied_microseconds_retain_provider_sequence():
    trades, bars = artificial_tape()
    observed = case.trade_checks(trades, bars)
    assert observed["levels"] == 3
    assert observed["timestamp_trades"] == 4
    assert observed["notional"] == pytest.approx(4.5)
    assert observed["bridge_drop_pct"] == pytest.approx(100.0)
    assert observed["boundary_return_pct"] == pytest.approx(100 * (1 / 1.2 - 1))


@pytest.mark.parametrize("field", ["ident", "clock", "cash", "buyer_maker", "trades", "close", "base"])
def test_tape_rejects_bad_clocks_fields_and_inconsistent_aggregates(field):
    trades, bars = artificial_tape()
    if field == "clock":
        trades.loc[5, field] = trades.loc[2, field]
    elif field == "buyer_maker":
        trades.loc[0, field] = True
    elif field in trades:
        trades.loc[0, field] += 1
    else:
        bars.loc[bars.index[-1], field] += 1
    with pytest.raises(ValueError):
        case.trade_checks(trades, bars)


def test_signed_denominator_uses_all_markets_and_exposed_cutoffs_are_distinct():
    p = cli.reference()
    q = p["cohort"]
    rows = pd.read_csv(case.REPLICATION / "daily.csv.gz")
    six = rows.query("cohort=='assets' and horizon==6 and included==1")
    week = (six.asset == "AVAXUSDT") & six.date.between("2025-10-12", "2025-10-18")
    delta = six.controls - six.reversal
    assert len(six) * 24 == q["n"] == 272832
    assert q["week_share_pct"] == pytest.approx(100 * delta[week].sum() / delta.sum())
    assert q["exposed_share_pct"] != pytest.approx(q["week_share_pct"])
    assert q["controls_rank"] == q["signed_rank"] == 1
    assert len(q["daily"]) == 7
    assert p["fit"]["exposed_n"] == 142
    assert p["fit"]["recovered_n"] == 26
    assert p["post_hoc"] is True


@pytest.mark.parametrize(
    "path",
    [
        "post_hoc",
        "fit.exposed_n",
        "fit.train_gap_max",
        "tape.day_max_cluster",
        "cohort.signed_sum",
        "cohort.week_share_pct",
        "models.controls.event_removed.loss",
        "models.reversal.baseline.calendar_shift",
        "models.reversal.placebo.term_168",
        "models.controls.baseline.profile_error",
        "models.controls.placebo.n",
    ],
)
def test_offline_identities_detect_alterations(path):
    obj = json.loads(case.SITE.read_bytes())
    branch = obj
    *keys, last = path.split(".")
    for k in keys:
        branch = branch[k]
    branch[last] = False if last == "post_hoc" else branch[last] + 10
    with pytest.raises(ValueError):
        case.verify(obj)


def test_malformed_provider_checksum_blocks_download(monkeypatch, tmp_path):
    path = tmp_path / (case.TRADES + ".CHECKSUM")
    path.write_text("0" * 64 + "  " + case.TRADES)
    monkeypatch.setattr(cli, "urlopen", lambda *a, **kw: pytest.fail("unexpected request"))
    with pytest.raises(ValueError, match="checksum"):
        cli.download(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="digest"):
        case.tape(tmp_path, pd.DataFrame())


def test_replay_never_replaces_existing_output_or_writes_to_public_study(tmp_path):
    target = tmp_path / "old.json"
    target.write_text("existing")
    with pytest.raises(FileExistsError):
        cli.main(["replay", "--out", str(target)])
    assert target.read_text() == "existing"
    with pytest.raises(ValueError, match="outside"):
        cli.main(["replay", "--out", str(case.SITE.parent / "other.json")])


def test_interventions_remove_only_intended_rows_and_calendar_starts_an_hour_earlier(monkeypatch):
    rng = np.random.default_rng(190)
    clock = pd.date_range(case.FIT - 5000 * case.HOUR, case.FIT + 180 * case.HOUR, freq="h")
    table = pd.DataFrame(index=clock)
    table["rv"] = rng.lognormal(-9, 0.7, len(clock))
    table["bipower"] = table.rv * rng.uniform(0.8, 1.2, len(clock))
    for field in ("down", "signed", "value", "imbalance", "mass", "pressure", "undo", "rotated", "reversal"):
        table[field] = rng.random(len(clock))
    table["value"] *= 100
    expected = table.copy()
    estimates = []
    original = case.estimate

    def watch(x, y, train, emit, profile):
        predictions, stats = original(x, y, train, emit, profile)
        estimates.append((train, emit, case.scores(y.loc[emit].to_numpy(), predictions)))
        return predictions, stats

    monkeypatch.setattr(case, "estimate", watch)
    _, arms = case.analyze(table, profile_fit)
    pd.testing.assert_frame_equal(table, expected)
    for model, calls in zip(("controls", "reversal"), (estimates[:4], estimates[4:]), strict=True):
        full, previous, removed, placebo = calls
        assert full[1].equals(removed[1]) and full[1].equals(placebo[1])
        assert previous[1][0] == full[1][0] - case.HOUR
        assert (
            full[0]
            .difference(removed[0])
            .equals(pd.date_range("2025-10-10 15:00", periods=6, tz="UTC", freq="h"))
        )
        assert (
            full[0]
            .difference(placebo[0])
            .equals(pd.date_range("2025-10-03 15:00", periods=6, tz="UTC", freq="h"))
        )
        baseline = arms[model]["baseline"]
        np.testing.assert_allclose(
            baseline["calendar_daily"], np.r_[previous[2], full[2][:-1]].reshape(7, 24).mean(axis=1)
        )
        assert baseline["calendar_shift"] == pytest.approx((previous[2][0] - full[2][-1]) / 168)
        assert baseline["exposed_loss"] == pytest.approx(full[2][:142].mean())
        assert baseline["recovered_loss"] == pytest.approx(full[2][142:].mean())
