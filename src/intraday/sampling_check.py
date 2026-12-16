"""Offline consistency checks for the AVAX phase calculation and refits."""

from __future__ import annotations

from math import isclose, isfinite

from . import STUDY
from . import sampling as s
from .verify import match, read_json, require


def positive(x):
    return type(x) is float and isfinite(x) and x > 0


def measurement(row, trades, step, event):
    keys = {"intervals", "ordinary", "mean", "kernel", "above_us", "p0", "p5", "p50", "p95", "p100"}
    require(set(row) == (keys | {"percentiles"} if event else keys), "RV fields")
    n, top = row["intervals"], row["above_us"]
    require(type(n) is int and 1 <= n <= trades + 1, "offset count")
    duration = step * 1_000_000
    require(type(top) is int and 0 <= top < duration, "upper tail duration")
    require(all(positive(row[k]) for k in keys - {"intervals", "above_us"}), "positive variation")
    require(isclose(row["mean"], row["kernel"], abs_tol=1e-15, rel_tol=1e-11), "kernel cross-check")
    q = [row[f"p{i}"] for i in (0, 5, 50, 95, 100)]
    require(q == sorted(q) and q[0] <= row["ordinary"] <= q[-1], "quantile ordering")
    if event:
        curve = row["percentiles"]
        require(len(curve) == 101 and all(map(positive, curve)) and curve == sorted(curve), "curve")
        match([curve[i] for i in (0, 5, 50, 95, 100)], q, "quantiles")
        weights = [1] * 100
    else:
        curve = q
        weights = [5, 45, 45, 5]
    # Monotonicity bounds the mean between lower and upper sums of the quantile function.
    lower = sum(a * b for a, b in zip(curve[:-1], weights, strict=True)) / 100
    upper = sum(a * b for a, b in zip(curve[1:], weights, strict=True)) / 100
    require(lower - 1e-15 <= row["mean"] <= upper + 1e-15, "mean vs quantiles")
    threshold = row["ordinary"] * (1 + 1e-9)
    rank = 0
    for k, value in enumerate(curve):
        if rank:
            require((value <= threshold) == (rank * duration <= 100 * (duration - top)), "tail vs quantiles")
        if k < len(weights):
            rank += weights[k]


def verify(result: dict):
    require(set(result) == {"post_hoc", "inputs", "hours", "refits"} and result["post_hoc"] is True, "study")
    match(result["inputs"], s.sources(), "sampling inputs")
    original = read_json(s.case.SITE)
    bound = read_json(STUDY / "constraint/summary.json")["avax"]
    hours = result["hours"]
    require(len(hours) == 24, "hours")
    for h, hour in zip(s.STARTS, hours, strict=True):
        require(set(hour) == {"utc", "trades", "steps"} and hour["utc"] == h.isoformat(), "UTC hour")
        require(type(hour["trades"]) is int and hour["trades"] > 0, "trade counts")
        require(set(hour["steps"]) == {"60", "300"}, "sampling clocks")
        for step in s.STEPS:
            measurement(hour["steps"][str(step)], hour["trades"], step, h == s.EVENT)
    match(sum(row["trades"] for row in hours), original["tape"]["trades"], "daily count")
    match(hours[s.EVENT.hour]["trades"], original["tape"]["event_trades"], "shock count")
    fits = result["refits"]
    require(set(fits) == set(s.ARMS), "interventions")
    for models in fits.values():
        require(set(models) == set(s.MODELS), "method list")
        for vals in models.values():
            require(
                set(vals) == {"loss", "first", "last", "slope_168"}
                and type(vals["slope_168"]) is float
                and isfinite(vals["slope_168"])
                and all(positive(vals[k]) for k in ("loss", "first", "last")),
                "refit values",
            )
            match(vals["loss"], (142 * vals["first"] + 26 * vals["last"]) / 168, "refit mean")
        c, b = models["controls"], models["restricted"]
        match(b["slope_168"], max(0.0, c["slope_168"]), "weekly bound")
        if c["slope_168"] >= 0:
            match(b, c, "inactive restriction")
    for model in s.MODELS:
        obs = fits["ordinary"][model]
        if model in s.case.MODELS:
            base = original["models"][model]["baseline"]
            match(
                obs,
                {
                    "loss": base["loss"],
                    "first": base["exposed_loss"],
                    "last": base["recovered_loss"],
                    "slope_168": base["slope_168"],
                },
                "full refit",
                replay=True,
            )
        if model != "reversal":
            match(obs["slope_168"], bound["slopes"][model], "constraint slopes", replay=True)
            match(obs["loss"], bound["means"][model], "constraint refit", replay=True)
