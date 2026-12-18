"""Independent replay of every published daily metric using pandas, scalar formulas and SciPy.

This path shares the source manifest only. It deliberately avoids the Arrow reducer,
feature engine, event matcher and group summaries used to produce the evidence.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .sources import manifest, verify

TIME = "local_timestamp"
MINUTE = 60_000_000
BBO = ["bid_price", "bid_amount", "ask_price", "ask_amount"]


def _chunks(path, columns, counts, kind, chunk_rows):
    prior = None
    counts[kind + "s"] = counts[kind + "_ties"] = 0
    with pd.read_csv(
        path, usecols=[TIME, *columns], chunksize=chunk_rows, float_precision="round_trip"
    ) as reader:
        for part in reader:
            counts[kind + "s"] += len(part)
            times = part[TIME]
            counts[kind + "_ties"] += int(times.diff().eq(0).sum()) + int(times.iat[0] == prior)
            prior = times.iat[-1]
            yield part


def _bars(path, start, counts, chunk_rows):
    # A minute can straddle chunks, so close and sum need two reduction passes.
    parts = []
    ops = {"price": "last", "value": "sum", "buy": "sum"}
    for tr in _chunks(path, ["price", "amount", "side"], counts, "trade", chunk_rows):
        tr["value"] = tr.price * tr.amount
        tr["buy"] = tr.value.where(tr.side.eq("buy"), 0)
        parts.append(tr.groupby((tr[TIME] - start) // MINUTE).agg(ops))
    bars = pd.concat(parts).groupby(level=0).agg(ops).reindex(range(1440))
    counts["empty_minutes"] = int(bars.price.isna().sum())
    return bars.to_numpy().T


def _book(path, start, counts, chunk_rows):
    boundaries = pd.DataFrame({"cutoff": start + MINUTE * np.arange(1441)})
    counts.update(malformed=0, locked=0, crossed=0)
    prior = None
    matched, flows = [], []
    for q in _chunks(path, BBO, counts, "quote", chunk_rows):
        malformed = (~np.isfinite(q[BBO]) | q[BBO].le(0)).any(axis=1)
        locked = ~malformed & q.ask_price.eq(q.bid_price)
        crossed = ~malformed & q.ask_price.lt(q.bid_price)
        counts["malformed"] += int(malformed.sum())
        counts["locked"] += int(locked.sum())
        counts["crossed"] += int(crossed.sum())
        q.loc[malformed | locked | crossed, BBO] = np.nan
        # Keep a matched but invalid message. Only an absent timestamp is a miss.
        snaps = pd.merge_asof(
            boundaries, q, left_on="cutoff", right_on=TIME, direction="backward", allow_exact_matches=False
        )
        matched.append(snaps.dropna(subset=[TIME]))
        rows = q[BBO] if prior is None else pd.concat([prior, q[BBO]])
        prior = rows.iloc[[-1]]
        prev = rows.shift()
        valid = rows.notna().all(axis=1) & prev.notna().all(axis=1)
        bid = np.select(
            [rows.bid_price > prev.bid_price, rows.bid_price < prev.bid_price],
            [rows.bid_amount, -prev.bid_amount],
            default=rows.bid_amount - prev.bid_amount,
        )
        ask = np.select(
            [rows.ask_price > prev.ask_price, rows.ask_price < prev.ask_price],
            [prev.ask_amount, -rows.ask_amount],
            default=prev.ask_amount - rows.ask_amount,
        )
        flow = pd.Series(bid + ask, index=rows.index).where(valid).loc[q.index]
        flows.append(flow.groupby((q[TIME] - start) // MINUTE).sum(min_count=1))
    snaps = pd.concat(matched).drop_duplicates("cutoff", keep="last").reindex(range(1441))
    # The left join retained the integer index of each corresponding boundary.
    age = snaps.cutoff - snaps[TIME]
    ok = snaps.bid_price.notna()
    counts["missing"] = int(age.isna().sum())
    counts["invalid"] = int((age.notna() & ~ok).sum())
    counts["fresh"] = int((ok & age.le(2_000_000)).sum())
    counts["stale"] = int((ok & age.gt(2_000_000)).sum())
    counts["boundaries"] = len(age)
    ofi = pd.concat(flows).groupby(level=0).sum(min_count=1).reindex(range(1440))
    return snaps[BBO].to_numpy(), age.where(ok).to_numpy(), ofi.to_numpy()


def _clip(response, shock):
    return max(0.0, min(1.0, -response / shock))


def _events(bars, counts):
    close, value, buys = bars
    counts.update(hours=0, shocks=0)
    for start in range(60, 1440, 60):
        prices = close[start - 1 : start + 60]
        if not all(map(math.isfinite, prices)):
            continue
        counts["hours"] += 1
        returns = [math.log(y / x) for x, y in pairwise(prices)]
        variance = math.fsum(v * v for v in returns) / 60
        average = math.fsum(value[start : start + 60]) / 60
        for offset, shock in enumerate(returns[:55]):
            if shock**2 <= 4 * variance:
                continue
            counts["shocks"] += 1
            t = start + offset
            aligned = max(0, math.copysign(1, shock) * (2 * buys[t] / value[t] - 1))
            pressure = aligned / (1 + math.sqrt(variance) / abs(shock) * value[t] / average)
            undo = _clip(math.log(close[t + 5] / close[t]), shock) if close[t + 5] != close[t - 1] else 1
            yield t, shock, pressure, undo


def _observations(events, book, max_age, disjoint):
    snapshots, age, ofi = book
    free = 0
    for t, shock, pressure, undo in events:
        if disjoint and t < free:
            continue
        free = t + 6
        times = [t, t + 1, t + 6]
        if not all(age[k] <= max_age for k in times):
            continue
        depth, spread, mid = [], [], []
        for bid, bsize, ask, asize in snapshots[times]:
            depth.append(ask * asize if shock > 0 else bid * bsize)
            mid.append((ask + bid) / 2)
            spread.append((ask - bid) * 10_000 / mid[-1])
        yield {
            "pressure": pressure,
            "width": round(float(snapshots[t, 2] - snapshots[t, 0]), 8),
            "observed": math.isfinite(ofi[t]) and ofi[t] != 0,
            "agrees": shock * ofi[t] > 0,
            "depth_quote": depth[0],
            "spread_bps": spread[0],
            "trade_undo": undo,
            "mid_undo": _clip(math.log(mid[2] / mid[1]), shock),
            "pre_age_ms": age[t] / 1_000,
            "depth_shock_delta_pct": (depth[1] / depth[0] - 1) * 100,
            "depth_after_delta_pct": (depth[2] / depth[0] - 1) * 100,
            "spread_shock_delta_bps": spread[1] - spread[0],
            "spread_after_delta_bps": spread[2] - spread[0],
        }


def _metrics(obs):
    result = {
        "n": len(obs),
        "aligned": int(sum(x["pressure"] > 0 for x in obs)),
        "ofi_n": int(sum(x["observed"] for x in obs)),
        "ofi_agree": int(sum(x["agrees"] for x in obs)),
    }
    ranks = {"spread": "width", "depth": "depth_quote", "reversal": "trade_undo", "midpoint": "mid_undo"}
    pressure = [x["pressure"] for x in obs]
    for metric, key in ranks.items():
        values = [x[key] for x in obs]
        valid = len(obs) >= 8 and len(set(pressure)) > 1 and len(set(values)) > 1
        result["rho_" + metric] = spearmanr(pressure, values).statistic if valid else None
    for key in (
        "depth_quote",
        "spread_bps",
        "trade_undo",
        "mid_undo",
        "pre_age_ms",
        "depth_shock_delta_pct",
        "depth_after_delta_pct",
        "spread_shock_delta_bps",
        "spread_after_delta_bps",
    ):
        result[key] = median(x[key] for x in obs) if obs else None
    return result


def compare_day(row: dict, trades: Path, quotes: Path, *, chunk_rows: int = 125_000) -> None:
    """Check each daily count exactly and each statistic to its published precision."""
    start = int(pd.Timestamp(row["date"], tz="UTC").timestamp()) * 1_000_000
    counts = {}
    bars = _bars(trades, start, counts, chunk_rows)
    book = _book(quotes, start, counts, chunk_rows)
    events = list(_events(bars, counts))
    results = {"audit": counts}
    for mode, limit in [("primary", 2), ("fresh", 0.5), ("relaxed", 10), ("disjoint", 2)]:
        data = list(_observations(events, book, limit * 1e6, mode == "disjoint"))
        results[mode] = _metrics(data)
    counts["matched"] = results["primary"]["n"]
    for group, computed in results.items():
        if row[group].keys() != computed.keys():
            raise ValueError(f"{trades.name} inconsistent fields in {group}")
        for k, x in computed.items():
            y = row[group][k]
            equal = (
                x == y
                if isinstance(x, int) or x is None or y is None
                else math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-12)
            )
            if not equal:
                raise ValueError(f"{trades.name} {group}.{k} computed {x}, recorded {y}")


def _check(expected, computed, key: str) -> None:
    if pd.isna(computed):
        match = expected is None
    elif isinstance(computed, (int, np.integer)):
        match = type(expected) is int and expected == computed
    else:
        match = expected is not None and math.isclose(expected, computed, rel_tol=1e-12, abs_tol=1e-10)
    if not match:
        raise ValueError(f"independent aggregate mismatch at {key}")


def reconcile(saved: dict) -> None:
    """Rebuild summaries from the independently checked, rounded daily rows."""
    df = pd.json_normalize(saved["days"])
    for venue in (None, "binance", "kraken"):
        rows = df if venue is None else df[df.venue == venue]
        result = saved if venue is None else saved["venues"][venue]
        totals = result["totals"]
        _check(totals["sessions"], len(rows), "sessions")
        for col in rows.filter(regex=r"^audit\."):
            _check(totals[col.split(".")[1]], rows[col].sum(), col)
        if venue is None:
            continue
        for mode in ("primary", "fresh", "relaxed", "disjoint"):
            summary = result[mode]
            _check(summary["sessions"], len(rows), "sessions")
            for col in rows.filter(regex=rf"^{mode}\."):
                name = col.split(".")[1]
                values = rows[col].dropna().astype(float)
                if name.startswith("rho_"):
                    _check(summary["days_" + name[4:]], len(values), col)
                    value = values.mean()
                elif name in ("n", "ofi_n", "aligned", "ofi_agree"):
                    value = rows[col].sum()
                else:
                    value = values.median()
                _check(summary[name], value, col)
    for name, values in saved["paired"].items():
        both = df.pivot(index=["date", "asset"], columns="venue", values="primary." + name).dropna()
        difference = (both.binance - both.kraken).astype(float)
        dates = difference.groupby(level="date").mean()
        _check(values["pairs"], len(difference), name)
        _check(values["dates"], len(dates), name)
        _check(values["delta"], dates.mean(), name)
        if len(dates) <= 1:
            _check(values["omit_range"], np.nan, name)
        else:
            omitted = [dates.drop(day).mean() for day in dates.index]
            _check(values["omit_range"][0], min(omitted), name)
            _check(values["omit_range"][1], max(omitted), name)


def audit(cache: Path, saved: dict, workers: int = 1) -> None:
    pins = manifest("ticks")

    def names(row):
        symbol = row["asset"]
        if row["venue"] == "binance":
            pair = symbol + "USDT"
        else:
            pair = ("XBT" if symbol == "BTC" and row["date"] <= "2026-07-01" else symbol) + "-USD"
        return [
            f"{row['venue']}_{k}_{row['date'].replace('-', '_')}_{pair}.csv.gz" for k in ("trades", "quotes")
        ]

    def check(row):
        files = names(row)
        for name in files:
            verify(cache / name, pins[name])
        compare_day(row, *(cache / name for name in files))

    if not 1 <= workers <= 4:
        raise ValueError("select one to four workers")
    if sorted(k for row in saved["days"] for k in names(row)) != sorted(pins):
        raise ValueError("daily report does not cover each source exactly once")
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(check, saved["days"]))
    reconcile(saved)
