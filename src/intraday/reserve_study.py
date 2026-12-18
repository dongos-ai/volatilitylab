"""Issue forecast changes on the full clock and audit the sparse records without price data."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT, STUDY, digest
from .early_warning import COHORT, expand, flags, runs
from .features import HOUR, clock, design, targets
from .replication_sources import PUBLIC, Cohort, checked_pins, load, pin_bytes
from .reserve import protect
from .reserve_clock import sensitivity
from .verify import match, read_json, require
from .walk import LAG, last_refit, predict, scores

REPORT = STUDY / "reserve"
EARLIER = Cohort(COHORT.assets, "2021-01-01", "2022-01-01", "2023-01-01")
PERIODS = {"earlier": EARLIER, "original": COHORT}
HORIZON = 6
DELAY = HORIZON + LAG
RULES = ("switch", "up", "reserve", "late")
LOSS = ("controls", "har", *RULES)
LIMIT = math.log(2)


def sources():
    pins = checked_pins(PUBLIC / "minutes.json")
    path = REPORT / "minutes.json"
    extra = json.loads(path.read_bytes())
    require(set(extra) == EARLIER.urls().keys() - pins.keys(), "reserve sources")
    require(all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in extra.values()), "pin")
    require(pin_bytes(extra) == path.read_bytes(), "pin encoding")
    return pins | extra


def schedule(period: Cohort):
    start = pd.Timestamp(period.start, tz="UTC")
    last = pd.Timestamp(period.end, tz="UTC") - HORIZON * HOUR
    return pd.date_range(start, last, freq="h")


def groups(starts):
    shock = (starts >= pd.Timestamp("2025-10-12", tz="UTC")) & (starts < pd.Timestamp("2025-10-19", tz="UTC"))
    if not shock.any():
        return {"all": ~shock}
    return {"week": shock, "outside": ~shock}


def reconstruct(period: Cohort, symbol: str, cache: Path, pins: dict):
    reader = sensitivity if period == EARLIER else load
    return from_bars(period, reader(period, symbol, cache, pins))


def from_bars(period: Cohort, bars: pd.DataFrame):
    starts = schedule(period)
    cutoffs = starts - LAG * HOUR
    hours = clock(bars, start=pd.Timestamp(period.history, tz="UTC"), end=pd.Timestamp(period.end, tz="UTC"))
    warnings = flags(design(hours), targets(hours, HORIZON), cutoffs)
    p, _ = predict(hours, HORIZON, cutoffs[0])
    p = p.loc[cutoffs]
    require(p.fit.eq(last_refit(cutoffs)).all(), "refit clock")
    require(warnings.available.equals(p.controls.notna()), "warning availability")
    require(p.controls.notna().equals(p.har.notna()), "HAR availability")
    return p, warnings.gap.to_numpy()


def changes(c, t, alert, y):
    return {
        "switch": np.where(alert, t, c),
        "up": np.where(alert & (t > c), t, c),
        "reserve": protect(c, t, alert, y),
        "late": protect(c, t, alert, y, delay=DELAY + 1),
    }


def audit_issued(c, t, alert, actual, forecast, delay):
    """Reprice every changed binary64 forecast at 80 digits from past loss differences.

    For a given slot all previous offers have matured by its next use. Include the
    debit alone when the outcome was missing. No numerical rounding rule from
    the forecasting routine is used here.
    """
    from decimal import Context, Decimal, localcontext

    active = alert & (t > c)
    require(np.array_equal(c[~active], forecast[~active], equal_nan=True), "changed outside a request")
    with localcontext(Context(prec=80)):
        limit = Decimal(2).ln() / delay
        excess = [Decimal(0)] * delay
        for i in np.flatnonzero(active):
            k = i % delay
            base, candidate, result = (Decimal.from_float(float(a[i])) for a in (c, t, forecast))
            require(base <= result <= candidate, "reserve outside proposed range")
            excess[k] += (result / base).ln()
            require(excess[k] <= limit + Decimal("1e-60"), "unaffordable issued forecast")
            if np.isfinite(actual[i]):
                observed = Decimal.from_float(float(actual[i]))
                excess[k] += observed / result - observed / base


def record(period: Cohort, frame: pd.DataFrame, alert: np.ndarray):
    """Publish ratios on warnings only. Elsewhere only two sums of baseline losses are needed."""
    starts = schedule(period)
    require((frame.index + LAG * HOUR).equals(starts), "hourly reserve grid")
    c, t, y, har = (frame[name].to_numpy() for name in ("controls", "trailing", "y", "har"))
    issued = np.isfinite(c)
    scored = issued & np.isfinite(y)
    variants = changes(c, t, alert, y)
    for name, delay in (("reserve", DELAY), ("late", DELAY + 1)):
        audit_issued(c, t, alert, y, variants[name], delay)
    compared = {"controls": c, "har": har, **variants}
    totals = {name: math.fsum(scores(y[scored], a[scored])) for name, a in compared.items()}
    fixed = {}
    for label, mask in groups(starts).items():
        active = mask & scored
        unchanged = active & ~alert
        fixed[label] = [
            math.fsum(scores(y[unchanged], c[unchanged])),
            math.fsum(scores(y[active], har[active])),
        ]

    def ratio(a, i):
        return math.log1p((a[i] - c[i]) / c[i])

    # The two issued log ratios retain small nonzero changes that log(g/c) can lose.
    rows = [
        [
            int(i),
            ratio(t, i),
            float(y[i] / c[i]) if scored[i] else None,
            ratio(variants["reserve"], i),
            ratio(variants["late"], i),
        ]
        for i in np.flatnonzero(alert)
    ]
    entry = {"issued": runs(issued), "scored": runs(scored), "fixed": fixed, "events": rows}
    match(inspect(starts, entry)["loss"], totals, "direct QLIKE against sparse replay", replay=True)
    return entry


def number(x, *, positive=False):
    require(type(x) is float and math.isfinite(x) and (not positive or x > 0), "reserve number")
    return x


def verify_funding(times, ratios, y, returned, delay):
    """At the next warning in the same lane, all earlier labels in that lane have matured.

    Recover the available amount from the initial allowance and all previously
    observed differences. A missing label contributes a debit and never a credit.
    """
    for slot in range(delay):
        balance = LIMIT / delay
        for j in np.flatnonzero((times % delay) == slot):
            cap = max(0.0, ratios[j])
            spent = returned[j]
            require(0 <= spent <= cap and abs(spent - min(balance, cap)) < 1e-10, "unfunded reserve change")
            balance -= spent
            if math.isfinite(y[j]):
                balance -= y[j] * math.expm1(-spent)
            require(balance >= -1e-10, "negative balance")


def inspect(starts, entry):
    require(set(entry) == {"issued", "scored", "events", "fixed"}, "reserve inventory")
    issued, scored = (expand(entry[key], len(starts)) for key in ("issued", "scored"))
    require(not (scored & ~issued).any(), "scored without issue")
    indices, log_ratio, realised, reserve, late = [], [], [], [], []
    for i, r, z, a, b in entry["events"]:
        require(type(i) is int and (indices[-1] if indices else -1) < i < len(starts), "warning order")
        require(issued[i] and scored[i] == (z is not None), "warning without issue or missing score")
        indices.append(i)
        log_ratio.append(number(r))
        realised.append(number(z, positive=True) if z is not None else np.nan)
        reserve.append(number(a))
        late.append(number(b))

    indices = np.asarray(indices, dtype=int)
    z, requested, paid, delayed = map(np.asarray, (realised, log_ratio, reserve, late))
    for extra, debits in enumerate((paid, delayed)):
        verify_funding(indices, requested, z, debits, DELAY + extra)

    # Recompute only the excess cost at each event. An unchanged hour adds zero.
    proposals = {"switch": requested, "up": np.maximum(0, requested), "reserve": paid, "late": delayed}
    excess = {name: r + z * np.expm1(-r) for name, r in proposals.items()}
    parts = groups(starts)
    require(entry["fixed"].keys() == parts.keys(), "unmatched calendar groups")
    blocks = {}
    for name, mask in parts.items():
        active = mask[indices] & np.isfinite(z)
        common, har = (number(a) for a in entry["fixed"][name])
        require(min(common, har) >= 0, "negative QLIKE")
        total = common + math.fsum(z[active] - 1 - np.log(z[active]))
        loss = {"controls": total, "har": har, **{k: total + math.fsum(v[active]) for k, v in excess.items()}}
        require(all(math.isfinite(x) and x >= 0 for x in loss.values()), "invalid policy loss")
        blocks[name] = {"scored": int((mask & scored).sum()), "loss": loss}

    extra = excess["reserve"]
    peaks = {k: float(np.nancumsum(excess[k]).max(initial=0)) for k in ("reserve", "late")}
    require(max(peaks.values()) <= LIMIT + 1e-10, "prefix overspend")
    return {
        "issued": int(issued.sum()),
        "scored": int(scored.sum()),
        "alerts": len(z),
        "upward": int((requested > 0).sum()),
        "unobserved_alerts": int(np.isnan(z).sum()),
        "full": int(((paid > 0) & (paid == requested)).sum()),
        "partial": int(((paid > 0) & (paid < requested)).sum()),
        "unfunded": int(((paid == 0) & (requested > 0)).sum()),
        "loss": {k: math.fsum(b["loss"][k] for b in blocks.values()) for k in LOSS},
        "peak": peaks["reserve"],
        "late_peak": peaks["late"],
        "worst_single": float(np.maximum(0, extra[np.isfinite(extra)]).max(initial=0)),
        **({"slices": blocks} if len(parts) > 1 else {}),
    }


def totals(rows):
    count = sum(row["scored"] for row in rows)
    require(count > 0, "empty reserve sample")
    loss = {k: math.fsum(row["loss"][k] for row in rows) for k in LOSS}
    require(loss["controls"] > 0, "missing baseline loss")
    return {
        "scored": count,
        "means": {k: x / count for k, x in loss.items()},
        "gain_pct": {k: 100 * (1 - v / loss["controls"]) for k, v in loss.items()},
        "beats_both": loss["reserve"] < min(loss["controls"], loss["har"]),
    }


def summarize(events):
    require(events.keys() == PERIODS.keys(), "reserve periods")
    original = read_json(STUDY / "warning" / "episodes.json")
    result, pooled = {}, {}
    for label, period in PERIODS.items():
        require(set(events[label]) == set(period.assets), "reserve markets")
        starts = schedule(period)
        rows = {}
        for asset in period.assets:
            d = events[label][asset]
            rows[asset] = inspect(starts, d)
            if label == "original":
                # Old study included five additional issues with unobservable targets.
                old = original[asset]
                expect = expand(old["available"], len(starts) + 5)[:-5]
                warnings = expand(old["gap"]["runs"], len(starts) + 5)[:-5]
                require(np.array_equal(expand(d["issued"], len(starts)), expect), "changed availability")
                require(
                    [e[0] for e in d["events"]] == np.flatnonzero(warnings).tolist(), "changed Gap warnings"
                )
        result[label] = rows
        pooled[label] = totals(list(rows.values()))
        if label == "original":
            for side in ("week", "outside"):
                pooled[side] = totals([row["slices"][side] for row in rows.values()])
    paths = (
        "research/intraday/design.json",
        "research/intraday/reserve-plan.md",
        "research/intraday/reserve-clock.md",
        "src/intraday/reserve_clock.py",
        "research/intraday/replication/minutes.json",
        "research/intraday/reserve/minutes.json",
        "research/intraday/warning/episodes.json",
        "research/intraday/reserve/events.json.gz",
        "src/intraday/reserve.py",
        "src/intraday/reserve_study.py",
        "src/intraday/early_warning.py",
        "src/intraday/replication_sources.py",
        "src/intraday/features.py",
        "src/intraday/walk.py",
        "src/models/variance.py",
        "scripts/reserve.py",
        "scripts/audit_reserve.py",
        "scripts/audit_intraday.py",
        "scripts/audit_warning.py",
    )
    return {
        "periods": result,
        "pooled": pooled,
        "earlier_status": "unresolved",
        "earlier_scope": "four_minute_sensitivity",
        "beats_both_in_both_periods": None,
        "sha256": {path: digest(ROOT / path) for path in paths},
    }


def replay(cache: Path):
    pins = sources()
    return {
        label: {asset: record(period, *reconstruct(period, asset, cache, pins)) for asset in period.assets}
        for label, period in PERIODS.items()
    }
