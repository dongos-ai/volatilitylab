"""End-to-end checks on both public aggregate evidence and private row ledgers."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.industry.audit import audit_member_rows, verify_packet, write_packet
from src.industry.scoring import score_study
from src.industry.walk import forecast_panel
from tests.test_industry_scoring import scores_fixture
from tests.test_industry_walk import example_panel


def test_public_verify_uses_only_scores_and_rejects_tampering(tmp_path) -> None:
    frame, plan = scores_fixture()
    summary, daily = score_study(frame, plan)
    folder = tmp_path / "evidence"
    write_packet(folder, summary, daily)
    report = verify_packet(folder, plan)
    assert report == summary
    assert sorted(p.name for p in folder.iterdir()) == ["SHA256SUMS", "daily-loss.csv.gz", "summary.json"]
    assert (folder / "daily-loss.csv.gz").read_bytes()[:2] == b"\x1f\x8b"
    assert json.loads((folder / "summary.json").read_text())["protocol_sha256"] == plan.digest
    write_packet(tmp_path / "second", summary, daily)
    assert (folder / "SHA256SUMS").read_bytes() == (tmp_path / "second" / "SHA256SUMS").read_bytes()
    with pytest.raises(ValueError, match="protocol"):
        verify_packet(folder, replace(plan, seed=1000))
    (folder / "daily-loss.csv.gz").write_bytes(b"malformed")
    with pytest.raises(ValueError, match="checksum"):
        verify_packet(folder, plan)


@pytest.mark.parametrize("field", ["qlike", "adjusted", "member", "subyear", "date", "sample"])
def test_public_verify_recomputes_inference_if_checksums_are_regenerated(tmp_path, field) -> None:
    frame, plan = scores_fixture()
    summary, daily = score_study(frame, plan)
    cell = summary["panels"][0]
    if field == "qlike":
        cell["metrics"]["ewma"]["qlike"] += 0.1
    if field == "adjusted":
        cell["contrasts"]["own"]["adjusted_p"] += 0.1
    if field == "member":
        cell["industry"][0]["qlike"]["hist"] += 0.1
    if field == "subyear":
        cell["industry"][0]["yearly"][0]["gjr"] += 0.1
    if field == "date":
        daily = daily.iloc[1:]
    if field == "sample":
        cell["observations"] += 1
    write_packet(tmp_path, summary, daily)
    with pytest.raises(ValueError):
        verify_packet(tmp_path, plan)


def test_independent_replay_and_failure_on_any_bad_maturity_or_prediction() -> None:
    panel, plan = example_panel()
    result = forecast_panel(panel, plan)
    p = result.predictions
    f = result.refits
    audit_member_rows(panel, p, f, plan)
    for wrong in [
        p.assign(actual=p.actual + 0.02),
        p.assign(ewma=p.ewma * 2),
        p.assign(hist=p["hist"] + 0.01),
        p.assign(gjr=p.gjr / 2),
    ]:
        with pytest.raises(ValueError):
            audit_member_rows(panel, wrong, f, plan)
    for bad in [
        f.iloc[1:],
        f.assign(last_label=f.train_end),
        f.assign(train_start=f.train_end),
        f.assign(peers_gradient=np.inf),
        f.assign(gjr_persistence=1),
    ]:
        with pytest.raises(ValueError):
            audit_member_rows(panel, p, bad, plan)
    damaged = p.copy()
    damaged.loc[damaged.index[1], "refit_date"] = panel.index[0]
    with pytest.raises(ValueError):
        audit_member_rows(panel, damaged, f, plan)
    assert pd.api.types.is_datetime64_any_dtype(p.date)


@pytest.mark.parametrize(
    "field", ["compensating", "extra_year", "unexpected_model", "extra_score", "negative_error"]
)
def test_resealed_packet_reconciles_each_industry_history(tmp_path, field) -> None:
    frame, plan = scores_fixture()
    summary, daily = score_study(frame, plan)
    panel = summary["panels"][0]
    a, b = panel["industry"]
    if field == "compensating":
        # Preserve the reported cross-industry average but break each time average.
        a["yearly"][0]["gjr"] += 0.001
        b["yearly"][0]["gjr"] -= 0.001
    elif field == "extra_year":
        a["yearly"].append(a["yearly"][-1].copy())
    elif field == "unexpected_model":
        panel["metrics"]["pretend"] = panel["metrics"]["gjr"]
    elif field == "extra_score":
        a["qlike"]["pretend"] = 0.0
    elif field == "negative_error":
        panel["metrics"]["gjr"]["mae_pp"] = -0.5
    write_packet(tmp_path, summary, daily)
    with pytest.raises(ValueError):
        verify_packet(tmp_path, plan)


@pytest.mark.parametrize("shift", ["horizon", "weighting"])
def test_resealed_packet_requires_the_same_sessions_in_related_panels(tmp_path, shift) -> None:
    frame, plan = scores_fixture()
    select = (frame.horizon == 5) if shift == "horizon" else (frame.weighting == "equal")
    frame.loc[select, ["date", "label_date"]] += pd.Timedelta(days=1)
    summary, daily = score_study(frame, plan)
    write_packet(tmp_path, summary, daily)
    with pytest.raises(ValueError, match="calendar"):
        verify_packet(tmp_path, plan)


@pytest.fixture(scope="module")
def regression_sample():
    data, plan = example_panel()
    return data, plan, forecast_panel(data, plan)


@pytest.mark.parametrize("name", ["har_ridge", "symmetric", "own", "peers", "lag1", "stale"])
def test_supervised_predictions_are_audited_even_between_refits(regression_sample, name):
    data, plan, result = regression_sample
    rows = result.predictions.copy()
    rows.loc[17, name] *= 1.01
    with pytest.raises(ValueError, match=name):
        audit_member_rows(data, rows, result.refits, plan)


@pytest.mark.parametrize("field", ["coefficients", "intercept", "shape", "nan", "missing"])
def test_audit_checks_first_order_conditions_independently_of_reported_norms(regression_sample, field):
    data, plan, result = regression_sample
    fits = result.refits.copy()
    if field == "missing":
        fits = fits.drop(columns="peers_slopes")
    elif field == "intercept":
        fits.loc[0, "peers_intercept"] += 0.002
    else:
        beta = np.array(fits.at[0, "peers_slopes"])
        if field == "shape":
            beta = beta[:-1]
        else:
            beta[-1] += np.nan if field == "nan" else 0.01
        fits.at[0, "peers_slopes"] = tuple(beta)
    with pytest.raises(ValueError, match="peers"):
        audit_member_rows(data, result.predictions, fits, plan)


def test_forged_intercept_and_predictions_still_fail_the_training_score(regression_sample):
    data, plan, result = regression_sample
    fits = result.refits.copy()
    fits.loc[0, "own_intercept"] += 0.2
    predictions = result.predictions.copy()
    predictions.loc[: plan.refit - 1, "own"] *= np.exp(0.1)
    with pytest.raises(ValueError, match="own.*optimality"):
        audit_member_rows(data, predictions, fits, plan)


def test_consistent_but_unfitted_gjr_ledger_fails_training_check(regression_sample):
    """Replacing all dynamics together passes scalar replay but fails the fit conditions."""
    data, plan, result = regression_sample
    constant = 0.002
    fits = result.refits.assign(
        gjr_omega=constant,
        gjr_alpha=0.0,
        gjr_gamma=0.0,
        gjr_beta=0.0,
        gjr_persistence=0.0,
        gjr_next_variance=constant,
    )
    predictions = result.predictions.assign(gjr=np.sqrt(252 * constant))
    with pytest.raises(ValueError, match="GJR.*optimality"):
        audit_member_rows(data, predictions, fits, plan)


def test_gjr_fit_is_shared_between_horizons(regression_sample):
    data, plan, result = regression_sample
    fits = result.refits.copy()
    ix = fits.index[fits.horizon == plan.horizons[1]][0]
    fits.loc[ix, "gjr_omega"] = np.nextafter(fits.loc[ix, "gjr_omega"], np.inf)
    with pytest.raises(ValueError, match="GJR.*horizons"):
        audit_member_rows(data, result.predictions, fits, plan)
