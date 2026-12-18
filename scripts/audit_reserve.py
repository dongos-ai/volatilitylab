"""Independent six-hour reconstruction and seven-slot QLIKE account check."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import audit_intraday as audit
from scripts import audit_warning as warning

HOUR = audit.HOUR
WEEK = 168 * HOUR
BUDGET = math.log(2)


OVERRUNS = {
    "LINKUSDT-1m-2021-04.zip": ("2021-04-25 04:00", 60132, "2021-04-25 08:45"),
    "TRXUSDT-1m-2021-04.zip": ("2021-04-25 04:00", 62102, "2021-04-25 08:45"),
    "TRXUSDT-1m-2021-12.zip": ("2021-12-24 04:59", 61217, "2021-12-24 05:00"),
}


def history(path, digest, columns):
    with zipfile.ZipFile(io.BytesIO(audit.checked_bytes(path, digest))) as z:
        name = path.with_suffix(".csv").name
        audit.require(z.namelist() == [name] and z.getinfo(name).file_size <= 32 << 20, path.name)
        with z.open(name) as f:
            return pd.read_csv(f, header=None, usecols=columns, float_precision="round_trip")


class Overrun(ValueError):
    """A bar covers time outside its own minute."""


def clock_mask(name, month, d, *, sensitivity=False):
    """Strict clocks by default. Only the explicit sensitivity can quarantine known overlaps."""
    audit.require(all(d[k].dtype.kind in "iu" for k in (0, 6)), "history timestamps")
    left, right = (d[k].to_numpy() for k in (0, 6))
    a = int(month.timestamp()) * 1000
    b = int((month + pd.offsets.MonthBegin()).timestamp()) * 1000
    audit.require(
        len(d)
        and (left >= a).all()
        and (left < b).all()
        and (left[1:] > left[:-1]).all()
        and not (left % 60000).any()
        and (right >= left).all(),
        f"{name} clock",
    )
    keep = right == left + 59999
    over = np.flatnonzero(right >= left + 60000)
    if sensitivity and name in OVERRUNS:
        start, offset, following = OVERRUNS[name]
        first = int(pd.Timestamp(start, tz="UTC").timestamp()) * 1000
        nxt = int(pd.Timestamp(following, tz="UTC").timestamp()) * 1000
        audit.require(len(over) == 1 and over[0] + 1 < len(d), f"{name} overrun count")
        i = over[0]
        audit.require(
            (left[i], right[i], left[i + 1]) == (first, first + offset, nxt), f"{name} overrun identity"
        )
        keep[(left >= first) & (left <= right[i])] = False
    elif len(over):
        raise Overrun(f"{name} clock overrun")
    return keep


def preflight(cache, pins):
    """Require three strict failures before applying any supplementary mask or fitting a model."""
    rejected = {}
    for symbol in warning.MARKETS:
        for month in pd.date_range("2021-01-01", periods=12, freq="MS", tz="UTC"):
            name = f"{symbol}-1m-{month:%Y-%m}.zip"
            d = history(cache / name, pins[name], [0, 6])
            try:
                clock_mask(name, month, d)
            except Overrun:
                rejected[name] = (month, d)
    audit.require(set(rejected) == set(OVERRUNS), "strict overrun inventory")
    removed = 0
    for name, (month, d) in rejected.items():
        keep = clock_mask(name, month, d, sensitivity=True)
        removed += int((~keep & ((d[6] - d[0]) >= 59999)).sum())
    audit.require(removed == 4, "overlap count")


def read_bars(path, digest, month, *, sensitivity=False):
    if month.year != 2021:
        minute, data, _ = audit.read_month(path, digest, month)
        return minute, data[:, :3]
    d = history(path, digest, [0, 4, 6, 7, 8, 10])
    keep = clock_mask(path.name, month, d, sensitivity=sensitivity)
    audit.require(d[8].dtype.kind in "iu", "history trade count")
    left = d[0].to_numpy()
    bars = d[[4, 7, 10, 8]].to_numpy(dtype=float)
    price, quote, buy, count = bars.T
    audit.require(
        np.isfinite(bars).all()
        and (price > 0).all()
        and (quote >= buy).all()
        and (buy >= 0).all()
        and (count >= 0).all()
        and np.array_equal(count == 0, quote == 0),
        f"{path.name} observations",
    )
    return left[keep] // 60000, bars[keep, :3]


def observations(cache, pins, symbol, start, stop, *, sensitivity=False):
    """Use only closes and quote flow. Preserve every minute of the warm-up and test."""
    origin = start - pd.DateOffset(years=1)
    clock = pd.date_range(origin, stop, freq="h", inclusive="right")
    bars = np.full((60 * len(clock), 3), np.nan)
    for month in pd.date_range(origin, stop, freq="MS", inclusive="left"):
        name = f"{symbol}-1m-{month:%Y-%m}.zip"
        minute, data = read_bars(cache / name, pins[name], month, sensitivity=sensitivity)
        bars[minute - int(origin.timestamp()) // 60] = data
    price, quote, buy = bars.T
    r = np.diff(np.log(price), prepend=np.nan).reshape(-1, 60)
    rv = warning.hourly(price)[1:]
    v = np.maximum(1e-8, 8760 * rv)
    vol = [np.log(audit.mean_window(v, n)) for n in (1, 6, 24, 168)]
    hour = (clock + HOUR).hour * (np.pi / 12)
    day = (clock + HOUR).dayofweek * (2 * np.pi / 7)
    bv = np.abs(r[:, :-1] * r[:, 1:]).sum(axis=1) * (30 * np.pi / 59)
    quote, buy = quote.reshape(-1, 60), buy.reshape(-1, 60)
    cash = quote.sum(axis=1)
    cash[~np.isfinite(rv)] = np.nan

    def share(x, y):
        return np.divide(x, y, where=y != 0, out=np.zeros_like(y))

    x = np.column_stack(
        [
            *vol,
            np.sin(hour),
            np.cos(hour),
            np.sin(day),
            np.cos(day),
            np.maximum(0, rv - bv) / np.maximum(1e-8 / 8760, rv),
            share(np.square(np.minimum(0, r)).sum(axis=1), rv),
            share(r.sum(axis=1), np.sqrt(rv)),
            np.log(np.maximum(1, cash) / np.maximum(1, audit.mean_window(cash, 24))),
            share(abs(2 * buy.sum(axis=1) - cash), cash),
            audit.impulses(r, quote, buy)[:, :3],
        ]
    )
    return clock, rv, x


def estimate(clock, rv, x, start, stop, errors):
    """Refit only the required regressions, always anchored to the original UTC week."""
    selected = (clock >= start - HOUR) & (clock <= stop - 7 * HOUR)
    fit = audit.TEST + ((clock - audit.TEST) // WEEK) * WEEK
    y = audit.future(rv, 6)
    valid = np.isfinite(x).all(axis=1)
    spread = x[:, 3] - x[:, 2]
    target_end = clock + 7 * HOUR
    predictions = np.full((len(clock), 3), np.nan)
    gap = np.zeros(len(clock), dtype=bool)
    for f in fit[selected].unique():
        train = valid & np.isfinite(y) & (target_end > f - 4320 * HOUR) & (target_end <= f)
        audit.require(train.sum() >= 2880, f"training at {f}")
        issue = selected & valid & (fit == f)
        gap[issue] = spread[issue] > spread[train].max()
        predictions[issue, 0] = np.exp(x[issue, 2])
        for col, width in enumerate((8, 16), 1):
            a, b = audit.profile_fit(x[train, :width], y[train], errors)
            predictions[issue, col] = np.exp(a + x[issue, :width] @ b)
    out = pd.DataFrame(
        predictions[selected], columns=["trailing", "har", "controls"], index=clock[selected] + HOUR
    )
    out["gap"], out["y"] = gap[selected], y[selected]
    audit.require(out.index.equals(pd.date_range(start, stop - 6 * HOUR, freq="h")), "forecast grid")
    audit.require(np.array_equal(np.isfinite(out.controls), valid[selected]), "issue mask")
    return out


def forecasts(cache, pins, symbol, start, stop, errors, *, sensitivity=False):
    clock, rv, x = observations(cache, pins, symbol, start, stop, sensitivity=sensitivity)
    frame = estimate(clock, rv, x, start, stop, errors)
    if start == audit.TEST:
        saved = json.loads((audit.STUDY / "warning/episodes.json").read_text())
        flags = warning.indicators(np.r_[np.nan, rv], (start - audit.T0) // HOUR)
        warning.compare(symbol, flags, saved[symbol])
        for k, values in (("available", np.isfinite(frame.controls)), ("gap", frame.gap)):
            audit.require(np.array_equal(flags[k][:-5], values), f"{symbol} {k} eligibility")
    return frame


def reserve(y, controls, trailing, upward, slots):
    """Each lane's next actionable issue is after its last one matured, including across gaps."""
    guarded = controls.copy()
    events = np.flatnonzero(upward)
    for lane in range(slots):
        available = BUDGET / slots
        for i in events[events % slots == lane]:
            ratio = trailing[i] / controls[i]
            spend = min(math.log(ratio), available)
            guarded[i] *= math.exp(spend)
            available -= spend
            # The QLIKE gain term is (y/C)(1-exp(-spend)). Unobserved targets pay nothing.
            if math.isfinite(y[i]):
                available += (y[i] / controls[i]) * -math.expm1(-spend)
    return guarded


def assess(frame):
    y, c, h, t = (frame[k].to_numpy() for k in ("y", "controls", "har", "trailing"))
    issued = np.isfinite(c)
    scored = issued & np.isfinite(y)
    alert = frame.gap.to_numpy()
    upward = alert & (t > c)
    audit.require(np.all(~alert | issued), "alert without forecast")
    audit.require(np.array_equal(issued, np.isfinite(h) & np.isfinite(t)), "matched forecasts")
    values = {
        "controls": c,
        "har": h,
        "switch": np.where(alert, t, c),
        "up": np.where(upward, t, c),
        "reserve": reserve(y, c, t, upward, 7),
        "late": reserve(y, c, t, upward, 8),
    }
    losses = {}
    for name, value in values.items():
        ratio = y[scored] / value[scored]
        audit.require(np.isfinite(ratio).all() and (ratio > 0).all(), f"{name} ratios")
        losses[name] = ratio - 1 - np.log(ratio)
    peak = (losses["reserve"] - losses["controls"]).cumsum().max(initial=0.0)
    audit.require(peak <= BUDGET + 1e-9, "pathwise loss limit")
    return {
        "issued": int(issued.sum()),
        "scored": int(scored.sum()),
        "alerts": int(alert.sum()),
        "upward": int(upward.sum()),
        "loss": {k: math.fsum(v) for k, v in losses.items()},
        "peak": float(peak),
    }


def compare(actual, expected, label, errors):
    for field in ("issued", "scored", "alerts", "upward"):
        audit.require(actual[field] == expected[field], f"{label} {field}")
    for model, value in actual["loss"].items():
        errors.check("loss", value, expected["loss"][model], f"{label} {model}", atol=1e-8, rtol=1e-8)
    errors.check("peak", actual["peak"], expected["peak"], f"{label} peak", atol=1e-8, rtol=1e-8)


def check_scope(saved):
    audit.require(
        saved.get("earlier_status") == "unresolved"
        and saved.get("earlier_scope") == "four_minute_sensitivity",
        "status of original 2022 comparison",
    )


def verify(cache):
    audit.checked_bytes(audit.STUDY / "design.json", audit.DESIGN)
    folder = audit.STUDY / "reserve"
    saved = json.loads((folder / "summary.json").read_bytes())
    check_scope(saved)
    pins = json.loads(audit.checked_bytes(warning.REPLICATION / "minutes.json", warning.PINS))
    digest = saved["sha256"]["research/intraday/reserve/minutes.json"]
    extra = json.loads(audit.checked_bytes(folder / "minutes.json", digest))
    audit.require(len(extra) == 84 and set(extra).isdisjoint(pins), "additional ZIPs")
    pins.update(extra)
    preflight(cache, pins)
    errors = audit.Comparisons()
    totals = {}
    periods = {"original": (audit.TEST, audit.T1), "earlier": (audit.T0, audit.TEST)}
    with threadpool_limits(limits=1):
        for period, (start, stop) in periods.items():
            records = saved["periods"][period]
            audit.require(set(records) == set(warning.MARKETS), f"{period} markets")
            counts = dict.fromkeys(("issued", "scored", "alerts", "upward"), 0)
            for symbol, record in records.items():
                frame = forecasts(cache, pins, symbol, start, stop, errors, sensitivity=period == "earlier")
                actual = assess(frame)
                compare(actual, record, f"{period} {symbol}", errors)
                for key in counts:
                    counts[key] += actual[key]
            totals[period] = counts
    return {
        "earlier_status": "unresolved",
        "earlier_scope": "four_minute_sensitivity",
        "totals": totals,
        "comparisons": errors.metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory of pinned ZIPs")
    print(json.dumps(verify(parser.parse_args().cache), indent=2))
