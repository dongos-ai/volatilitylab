"""Independent timing and numerical checks, plus an offline replay of paired tests."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS
from src.industry.regression_audit import audit_regressions, reference_inputs
from src.industry.scoring import adjust_family, date_statistics
from src.industry.source import Study


def compare_replay(a, b, field: str) -> None:
    """Compare a JSON subtree while allowing last-bit variation across math libraries."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k, value in a.items():
            compare_replay(value, b[k], f"{field}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, value in enumerate(a):
            compare_replay(value, b[i], f"{field}[{i}]")
    elif isinstance(a, float) and isinstance(b, (int, float)):
        if not math.isfinite(a) or isinstance(b, bool) or not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-11):
            raise ValueError(f"{field} differs from replay")
    elif type(a) is not type(b) or a != b:
        raise ValueError(f"{field} differs from replay")


def _check_vector(actual, expected, field: str) -> None:
    if not np.allclose(actual, expected, rtol=2e-10, atol=2e-12):
        raise ValueError(f"{field} differs from independent calculation")


def audit_member_rows(
    simple: pd.DataFrame, predictions: pd.DataFrame, fits: pd.DataFrame, plan: Study
) -> None:
    """Reconstruct the targets and all nine forecasts without the model code.

    The log-link scores check convex optimality. For GJR, check necessary
    fit conditions and the scalar recursion. Neither proves global optimality.
    """
    from src.industry.gjr_audit import audit_gjr_fit
    from src.industry.walk import validate_ledger

    dates = simple.index
    validate_ledger(predictions, dates, plan)
    start = int(dates.searchsorted(plan.test_start))
    expected_fits = len(plan.members) * sum(
        len(range(start, len(dates) - h, plan.refit)) for h in plan.horizons
    )
    if len(fits) != expected_fits:
        raise ValueError("incomplete refit ledger")
    gradients = fits.filter(regex="_gradient$").to_numpy()
    if (
        not np.isfinite(gradients).all()
        or (gradients > 1e-8).any()
        or not fits.gjr_persistence.between(0, 0.99900001).all()
    ):
        raise ValueError("invalid convergence or persistence diagnostic")
    for name in plan.members:
        gjr_by_close = {}
        inputs = reference_inputs(simple, name)
        r = np.log1p(simple[name].to_numpy())
        squared = r**2
        trailing = np.lib.stride_tricks.sliding_window_view(squared, 20).mean(axis=1)
        ewma = np.full(len(r), np.nan)
        ewma[19] = trailing[0]
        for t in range(20, len(r)):
            ewma[t] = 0.94 * ewma[t - 1] + 0.06 * squared[t]
        for h in plan.horizons:
            p = predictions[(predictions.industry == name) & (predictions.horizon == h)].sort_values("date")
            refits = fits[(fits.industry == name) & (fits.horizon == h)].sort_values("refit_date")
            forward = np.lib.stride_tricks.sliding_window_view(squared[start + 1 :], h).mean(axis=1)
            _check_vector(p.actual, np.sqrt(TRADING_DAYS * forward), "realised volatility")
            _check_vector(p["hist"], np.sqrt(TRADING_DAYS * trailing[start - 19 : -h]), "historical RMS")
            _check_vector(p.ewma, np.sqrt(TRADING_DAYS * ewma[start:-h]), "EWMA")
            audit_regressions(inputs, squared, p, refits, start, h, plan)
            projected = []
            schedule = range(start, len(r) - h, plan.refit)
            for t, fit in zip(schedule, refits.itertuples(), strict=True):
                end = min(t + plan.refit, len(r) - h)
                if (
                    fit.refit_date != dates[t]
                    or fit.train_end != dates[t - h]
                    or fit.train_start != dates[t - h + 1 - plan.train]
                    or fit.last_label != dates[t]
                    or fit.predict_end != dates[end - 1]
                    or fit.gjr_start != dates[t + 1 - plan.train]
                ):
                    raise ValueError("invalid training or forecast boundary")
                rho = fit.gjr_alpha + fit.gjr_gamma / 2 + fit.gjr_beta
                _check_vector(rho, fit.gjr_persistence, "GJR persistence")
                first = t + 1 - plan.train
                coefficients = (fit.gjr_omega, fit.gjr_alpha, fit.gjr_gamma, fit.gjr_beta)
                if t not in gjr_by_close:
                    audit_gjr_fit(r[first : t + 1], coefficients)
                    gjr_by_close[t] = coefficients
                elif gjr_by_close[t] != coefficients:
                    raise ValueError("GJR coefficients differ between horizons")
                # Initialise from scratch and run a scalar, forward recurrence.
                v = max(float(squared[first : first + 63].mean()), 1e-8 * squared[first : t + 1].mean())
                for i in range(first, end):
                    news = fit.gjr_alpha + (fit.gjr_gamma if r[i] < 0 else 0)
                    v = fit.gjr_omega + news * squared[i] + fit.gjr_beta * v
                    if i < t:
                        continue
                    if i == t:
                        _check_vector(v, fit.gjr_next_variance, "GJR state")
                    step = total = v
                    for _ in range(1, h):
                        step = fit.gjr_omega + rho * step
                        total += step
                    projected.append(math.sqrt(TRADING_DAYS * total / h))
            _check_vector(p.gjr, projected, "GJR projection")


def _checksums(files: dict[str, bytes]) -> str:
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items())


def write_packet(folder: Path, summary: dict, daily: pd.DataFrame) -> None:
    """Public artifacts are aggregates only. No raw return, target or fitted state is copied."""
    folder.mkdir(parents=True, exist_ok=True)
    csv = daily.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.17g", lineterminator="\n")
    files = {
        "summary.json": (json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n").encode(),
        "daily-loss.csv.gz": gzip.compress(csv.encode(), compresslevel=9, mtime=0),
    }
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / "SHA256SUMS").write_bytes(_checksums(files).encode())


def read_packet(folder: Path, plan: Study) -> tuple[dict, pd.DataFrame]:
    """Read only the two fixed artifacts and verify their integrity and study identity."""
    files = {name: (folder / name).read_bytes() for name in ("summary.json", "daily-loss.csv.gz")}
    if (folder / "SHA256SUMS").read_text(encoding="utf-8") != _checksums(files):
        raise ValueError("evidence checksum mismatch")
    summary = json.loads(files["summary.json"])
    if summary["protocol_sha256"] != plan.digest or summary["study"] != plan.study:
        raise ValueError("protocol mismatch")
    daily = pd.read_csv(
        io.BytesIO(files["daily-loss.csv.gz"]),
        compression="gzip",
        parse_dates=["date", "label_date"],
        float_precision="round_trip",
    )
    expected_columns = ["date", "label_date", "weighting", "horizon", *plan.models]
    if list(daily.columns) != expected_columns:
        raise ValueError("unexpected evidence columns")
    if any(
        not pd.api.types.is_datetime64_any_dtype(daily[col]) or daily[col].isna().any()
        for col in ("date", "label_date")
    ):
        raise ValueError("invalid evidence calendar")
    if not all(pd.api.types.is_numeric_dtype(daily[col]) for col in plan.models):
        raise ValueError("non-numeric daily loss")
    losses = daily[list(plan.models)].to_numpy()
    if not np.isfinite(losses).all() or (losses < -1e-12).any():
        raise ValueError("invalid daily loss")
    return summary, daily


def _verify_breakdown(panel: dict, years: list[dict], plan: Study) -> None:
    """Check both margins of the industry-by-year table, weighting years by session count."""
    models = set(plan.models)
    if set(panel["metrics"]) != models:
        raise ValueError("unexpected model list")
    for scores in panel["metrics"].values():
        if set(scores) != {"qlike", "mae_pp", "variance_ratio"} or any(
            type(v) not in (float, int) or not math.isfinite(v) or v < -1e-12 for v in scores.values()
        ):
            raise ValueError("invalid aggregate metric")
    for item in panel["industry"]:
        if set(item["qlike"]) != models or len(item["yearly"]) != len(years):
            raise ValueError("unexpected industry breakdown")
        for row, year in zip(item["yearly"], years, strict=True):
            if set(row) != models | {"year"} or row["year"] != year["year"]:
                raise ValueError("industry year mismatch")
            if any(
                type(row[m]) not in (float, int) or not math.isfinite(row[m]) or row[m] < -1e-12
                for m in models
            ):
                raise ValueError("invalid industry loss")
        for m in plan.models:
            total = math.fsum(cell[m] * yr["dates"] for cell, yr in zip(item["yearly"], years, strict=True))
            compare_replay(total / panel["dates"], item["qlike"][m], f"{item['name']}.{m}")
    for j, yr in enumerate(years):
        for m in plan.models:
            across = float(np.mean([i["yearly"][j][m] for i in panel["industry"]]))
            compare_replay(yr["qlike"][m], across, f"year.{m}")


def verify_packet(folder: Path, plan: Study, *, adjust: bool = True) -> dict:
    """Replay QLIKE, path and bootstrap results locally from aggregated losses."""
    summary, daily = read_packet(folder, plan)
    expected = [(w, h) for w in plan.weightings for h in plan.horizons]
    panels = summary["panels"]
    if [(s["weighting"], s["horizon"]) for s in panels] != expected or sum(s["dates"] for s in panels) != len(
        daily
    ):
        raise ValueError("unexpected set of panels or dates")
    replay = []
    calendar = None
    for panel in panels:
        w, h = panel["weighting"], panel["horizon"]
        dates = daily[(daily.weighting == w) & (daily.horizon == h)]
        if len(dates) != panel["dates"] or len(dates) * len(plan.members) != panel["observations"]:
            raise ValueError("incorrect date or sample count")
        if [member["name"] for member in panel["industry"]] != list(plan.members):
            raise ValueError("unexpected industry list")
        # Recover the complete common session sequence, including the final
        # h outcomes that have no corresponding forecast in this panel.
        sessions = pd.DatetimeIndex(pd.concat([dates.date, dates.label_date.tail(h)]))
        if calendar is not None and not calendar.equals(sessions):
            raise ValueError("different calendars across horizons or weightings")
        calendar = sessions
        rows = date_statistics(dates, plan)
        _verify_breakdown(panel, rows["yearly"], plan)
        replay.append({"weighting": w, "horizon": h, **rows})
        for m in plan.models:
            loss = float(dates[m].mean())
            compare_replay(loss, panel["metrics"][m]["qlike"], f"{w}.{h}.{m}")
    if adjust:
        adjust_family(replay, plan)
    for actual, saved in zip(replay, panels, strict=True):
        compare_replay(actual, {key: saved[key] for key in actual}, "paired tests")
    return summary
