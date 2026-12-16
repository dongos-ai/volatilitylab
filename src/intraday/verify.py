"""Public evidence checks. Compare fresh private replays separately from the offline identities."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import ASSETS, HORIZONS, MODELS, PLAN, STUDY, digest, encode
from .diagnostics import STALE, check_simulation
from .economics_audit import verify as verify_economics
from .evaluate import CANDIDATE, PERIODS, inference, influence
from .sources import manifest
from .study import PUBLIC, REFERENCE
from .walk import DISTRIBUTIONS, QUANTILES


def require(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(f"invalid intraday evidence: {what}")


def match(actual, expected, label="evidence", *, replay=False) -> None:
    """Compare whole structures. Keep keys, counts and declared missingness exact."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), label + " fields")
        for name, value in expected.items():
            match(actual[name], value, f"{label}.{name}", replay=replay)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), label + " length")
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            match(a, b, f"{label}[{i}]", replay=replay)
    elif isinstance(expected, float):
        atol, rtol = (1e-9, 1e-8) if replay else (1e-12, 1e-10)
        require(
            type(actual) in (float, int)
            and math.isfinite(actual)
            and math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol),
            label,
        )
    else:
        require(type(actual) is type(expected) and actual == expected, label)


def checksums(folder: Path) -> bytes:
    """Always derive the file list from source, never from a potentially partial manifest."""
    return "".join(f"{digest(folder / name)}  {name}\n" for name in sorted(PUBLIC)).encode()


def read_json(path: Path) -> dict:
    raw = path.read_bytes()
    obj = json.loads(raw)
    require(isinstance(obj, dict) and encode(obj) == raw, path.name + " encoding")
    return obj


def read_daily(path: Path) -> pd.DataFrame:
    d = pd.read_csv(
        path, float_precision="round_trip", parse_dates=["date"], keep_default_na=False, na_values=[""]
    )
    require(
        list(d) == ["period", "date", "included", "horizon", *MODELS]
        and set(d.period) == set(PERIODS)
        and pd.api.types.is_bool_dtype(d.included)
        and pd.api.types.is_integer_dtype(d.horizon),
        "daily schema",
    )
    d["date"] = pd.to_datetime(d.date, utc=True)
    return d


def _nonnegative(value) -> bool:
    return type(value) is float and 0 <= value < math.inf


def _loss(group: dict, n: int, means: dict | None = None) -> None:
    match(group["n"], n, "sample size")
    values = group["means"]
    require(
        type(n) is int and n > 0 and set(values) == set(MODELS) and all(map(_nonnegative, values.values())),
        "mean loss",
    )
    if means is not None:
        match(values, means, "mean QLIKE")
    match(
        group["deltas"],
        {k: v - values[CANDIDATE] for k, v in values.items() if k != CANDIDATE},
        "paired QLIKE",
    )


def _partition(panel: dict, key: str, counts: dict, exclude: str | None = None) -> None:
    groups = panel[key]
    require(groups.keys() == counts.keys() and sum(counts.values()) == panel["n"], key + " partition")
    if exclude:
        require(set(panel[exclude]) == (set(counts) if len(counts) > 1 else set()), exclude)
    for name, n in counts.items():
        _loss(groups[name], n)
        remaining = panel["n"] - n
        if exclude and remaining:
            complement = {
                k: (panel["means"][k] * panel["n"] - groups[name]["means"][k] * n) / remaining for k in MODELS
            }
            _loss(panel[exclude][name], remaining, complement)
    for k in MODELS:
        total = sum(groups[name]["means"][k] * n for name, n in counts.items())
        match(total / panel["n"], panel["means"][k], key + " pooled QLIKE")


def _rates(spec: dict, n: int) -> None:
    require(
        set(spec) == {"coverage", "hit", "pinball", "pinball_pp"}
        and set(spec["hit"]) == set(spec["pinball"]) == set(QUANTILES)
        and set(spec["coverage"]) == {"50", "80", "90"},
        "distribution fields",
    )
    hit = [spec["hit"][q] for q in QUANTILES]
    levels = [spec["coverage"][p] for p in ("50", "80", "90")]
    require(all(set(row) == {"rate", "width_pp"} for row in levels), "coverage fields")
    rates = [row["rate"] for row in levels]
    widths = [row["width_pp"] for row in levels]
    require(
        all(map(_nonnegative, [*hit, *rates, *widths, *spec["pinball"].values(), spec["pinball_pp"]]))
        and hit == sorted(hit)
        and rates == sorted(rates)
        and widths == sorted(widths),
        "nested intervals",
    )
    for f in hit + rates:
        require(type(f) is float and 0 <= f <= 1 and abs(n * f - round(n * f)) < 1e-8, "fractional hit count")
    for rate, i in zip(rates, (2, 1, 0), strict=True):
        # Bounds allow observations equal to the lower endpoint (inclusive interval).
        require(hit[-1 - i] - hit[i] - 1e-12 <= rate <= hit[-1 - i] + 1e-12, "interval mass")
    match(spec["pinball_pp"], sum(spec["pinball"].values()) / len(QUANTILES), "mean pinball loss")


def _calibration(p: dict) -> None:
    """Require the high and ordinary regimes to reproduce every overall probability and loss."""
    counts = {s: g["n"] for s, g in p["states"].items()}
    require(set(counts) == set(p["by_state"]) == {"high", "ordinary"}, "regime keys")
    _partition(p, "states", counts)
    for block in [p["distributions"], *p["by_state"].values()]:
        require(set(block) == set(DISTRIBUTIONS), "all predictive distributions")
    for model in DISTRIBUTIONS:
        total = p["distributions"][model]
        _rates(total, p["n"])
        parts = {s: p["by_state"][s][model] for s in counts}
        for s, g in parts.items():
            _rates(g, counts[s])

        def aggregate(rows):
            node = next(iter(rows.values()))
            if isinstance(node, dict):
                return {k: aggregate({s: g[k] for s, g in rows.items()}) for k in node}
            return sum(v * counts[s] for s, v in rows.items()) / p["n"]

        match(total, aggregate(parts), model + " pooled calibration")


def _weekly_fit(rec: dict, refits: int) -> None:
    require(set(rec) == {"count", "negative", "q10", "median", "q90", "max_gradient"}, "weekly fields")
    match(rec["count"], refits, "refit count")
    n = rec["negative"]
    values = (rec["q10"], rec["median"], rec["q90"])
    require(
        type(n) is int
        and 0 <= n <= refits
        and all(type(x) is float and math.isfinite(x) for x in values)
        and values[0] <= values[1] <= values[2]
        and _nonnegative(rec["max_gradient"])
        and rec["max_gradient"] < 1e-9,
        "weekly fit",
    )
    # A linear quantile lies between order statistics floor((N-1)p) and ceil((N-1)p).
    # If it is negative the lower neighbour must be negative. Otherwise the upper one is nonnegative.
    for decile, value in zip((1, 5, 9), values, strict=True):
        lower, remainder = divmod(decile * (refits - 1), 10)
        upper = lower + int(remainder != 0)
        require(n > lower if value < 0 else n <= upper, "coefficient signs")


def _panel(p: dict, daily: pd.DataFrame, h: int, contrasts: dict, refits: int) -> None:
    n = len(daily) * 24 * len(ASSETS)
    _loss(p, n, daily.mean().to_dict())
    _loss(p["five_minute"], n)
    _partition(p, "markets", dict.fromkeys(ASSETS, n // len(ASSETS)), "exclude_market")
    _partition(p, "offsets", {str(i): n // h for i in range(h)})
    by_year = daily.groupby(daily.index.year)
    _partition(p, "years", {str(y): len(group) * 24 * len(ASSETS) for y, group in by_year}, "exclude_year")
    for year, frame in by_year:
        match(p["years"][str(year)]["means"], frame.mean().to_dict(), "year from dates")
    match(p["contrasts"], contrasts, "block inference")
    for k, v in influence(daily).items():
        match(p[k], v, k)
    _calibration(p)
    require(set(p["decomposition"]) == set(PLAN["primary"]), "decompositions")
    for k, gain in p["decomposition"].items():
        require(
            set(gain) == {"linear", "delta", "penalty"}
            and all(type(v) is float and math.isfinite(v) for v in gain.values())
            and gain["penalty"] >= 0,
            "convex remainder",
        )
        match(gain["delta"], p["deltas"][k], "loss difference")
        match(gain["linear"] - gain["penalty"], gain["delta"], "score identity")
    lag = p["stale"]
    require(set(lag) == {"extra_hours", "loss", "gains"}, "stale fields")
    match(lag["extra_hours"], 168, "extra training delay")
    require(set(lag["loss"]) == set(STALE) and all(map(_nonnegative, lag["loss"].values())), "stale loss")
    match(
        lag["gains"],
        {k: v - lag["loss"][CANDIDATE] for k, v in lag["loss"].items() if k != CANDIDATE},
        "stale contrast",
    )
    require(set(p["coefficients"]) == set(ASSETS), "coefficient markets")
    for rec in p["coefficients"].values():
        _weekly_fit(rec, refits)
    for key in ("mae_pp", "variance_ratio"):
        require(set(p[key]) == set(MODELS) and all(_nonnegative(v) and v > 0 for v in p[key].values()), key)


def _source(q: dict, dates: set[str]) -> None:
    counts = {
        "minutes",
        "hours",
        "trades",
        "zero_trades",
        "flat_returns",
        "valid_hours",
        "missing_minutes",
        "short_minutes",
    }
    require(
        set(q) == counts | {"max_abs_return_bp", "missing_by_day"}
        and all(type(q[k]) is int and q[k] >= 0 for k in counts)
        and _nonnegative(q["max_abs_return_bp"]),
        "source fields",
    )
    gaps = q["missing_by_day"]
    require(
        isinstance(gaps, dict)
        and gaps.keys() <= dates
        and all(type(v) is int and 1 <= v <= 1440 for v in gaps.values())
        and sum(gaps.values()) == q["missing_minutes"]
        and q["short_minutes"] <= min(1, gaps.get("2023-03-24", 0)),
        "source gaps",
    )
    # The first hour lacks a prior close. Each missing minute spoils at most two hours.
    first = int(PLAN["first"] not in gaps)
    least_bad = first + sum((count + 59) // 60 for count in gaps.values())
    require(
        q["hours"] == 24 * len(dates)
        and q["minutes"] + q["missing_minutes"] == 60 * q["hours"]
        and 0 < 60 * q["valid_hours"] < q["minutes"]
        and least_bad <= q["hours"] - q["valid_hours"] <= 1 + 2 * q["missing_minutes"]
        and q["zero_trades"] <= q["minutes"]
        and q["trades"] >= q["minutes"] - q["zero_trades"]
        and (q["trades"] == 0) == (q["zero_trades"] == q["minutes"])
        and q["flat_returns"] + int(q["max_abs_return_bp"] > 0) < q["minutes"]
        and (q["max_abs_return_bp"] > 0 or q["flat_returns"] >= 60 * q["valid_hours"]),
        "source accounting",
    )


def verify_summary(summary: dict, day: pd.DataFrame) -> None:
    require(
        summary["study"] == PLAN["study"]
        and summary["design"] == digest(STUDY / "design.json")
        and summary["minute_manifest"] == digest(STUDY / "minutes.json"),
        "research design",
    )
    require(set(summary["data"]) == set(ASSETS) and set(summary["periods"]) == set(PERIODS), "coverage")
    calendar = pd.date_range(PLAN["first"], PLAN["last_exclusive"], inclusive="left")
    source_dates = set(calendar.strftime("%Y-%m-%d"))
    blocked = set()
    for q in summary["data"].values():
        _source(q, source_dates)
        # A gap removes a target on its own date. The 168-hour feature then
        # loses at least one origin on each of the next seven UTC dates.
        for d in q["missing_by_day"]:
            blocked.update(pd.date_range(d, periods=8).strftime("%Y-%m-%d"))
    fits = pd.date_range(
        PLAN["start_test"], PLAN["last_exclusive"], freq=f"{PLAN['refit_hours']}h", inclusive="left", tz="UTC"
    )
    for period, (start, end) in PERIODS.items():
        s = summary["periods"][period]
        dates = pd.date_range(start, end, freq="D", inclusive="left", tz="UTC")
        d = day.loc[day.period == period]
        require(
            s["start"] == start and s["end_exclusive"] == end and set(s["panels"]) == set(map(str, HORIZONS)),
            "period boundaries",
        )
        require(
            type(s["days"]) is int and all(d in s["excluded"] for d in blocked if start <= d < end),
            "incomplete source date counted as complete",
        )
        contrasts = inference(d, primary=period == "primary")
        for h in HORIZONS:
            group = d.loc[d.horizon == h].set_index("date")
            require(
                group.index.equals(dates)
                and not group.included.iloc[-1]
                and int(group.included.sum()) == s["days"]
                and dates[~group.included].strftime("%Y-%m-%d").tolist() == s["excluded"],
                "balanced dates",
            )
            refits = int(((fits >= dates[0]) & (fits < dates[-1] + pd.Timedelta(days=1))).sum())
            _panel(s["panels"][str(h)], group.loc[group.included, list(MODELS)], h, contrasts[h], refits)


def verify(folder: Path = REFERENCE, *, controls: bool = True) -> dict:
    from scripts.benchmark_native import verify as verify_native

    from .tape import verify_report

    require(
        {f.name for f in folder.iterdir()} == {*PUBLIC, "SHA256SUMS"}
        and all(f.is_file() and not f.is_symlink() for f in folder.iterdir()),
        "public inventory",
    )
    require(checksums(folder) == (folder / "SHA256SUMS").read_bytes(), "SHA256SUMS")
    manifest("minutes")
    manifest("ticks")
    result = read_json(folder / "summary.json")
    verify_summary(result, read_daily(folder / "daily.csv.gz"))
    verify_economics(read_json(folder / "economics.json"))
    verify_report(read_json(folder / "tape.json"))
    verify_native(read_json(folder / "native.json"))
    if controls:
        check_simulation(read_json(folder / "controls.json"))
    return result


def compare(folder: Path, reference: Path = REFERENCE) -> None:
    """Numerical comparison of all scores and reporting fields, including omitted dates."""
    for name in ("summary.json", "economics.json"):
        match(read_json(folder / name), read_json(reference / name), name, replay=True)
    left, right = (read_daily(d / "daily.csv.gz") for d in (folder, reference))
    require(left.iloc[:, :4].equals(right.iloc[:, :4]), "replayed calendar")
    require(
        np.allclose(left.iloc[:, 4:], right.iloc[:, 4:], rtol=1e-8, atol=1e-10, equal_nan=True),
        "replayed losses",
    )
