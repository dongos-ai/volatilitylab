"""Independent scalar event replay and date weighting for the held-out depth exercise."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from .depth_sources import pins
from .sources import verify
from .tape_audit import _bars, _book, _check


def _observations(bars, book, counts):
    price, cash, buys = bars
    levels, age, _ = book
    counts.update(shocks=0, immediate=0, spaced=0, spaced_immediate=0)
    last = -10
    for t in range(61, len(price) - 5):
        past = price[t - 61 : t + 1]
        if not all(map(math.isfinite, past)):
            continue
        returns = [math.log(y / x) for x, y in pairwise(past)]
        shock = returns.pop()
        scale = math.fsum(x * x for x in returns) / 60
        if shock * shock <= 4 * scale:
            continue
        counts["shocks"] += 1
        disjoint = t - last >= 6
        if disjoint:
            counts["spaced"] += 1
            last = t
        if not 0 < age[t] <= 2e6:
            continue
        counts["immediate"] += 1
        counts["spaced_immediate"] += int(disjoint)
        if not 0 < age[t - 5] <= 2e6:
            continue
        signed = 2 * buys[t] / cash[t] - 1
        opposite = signed if shock > 0 else -signed
        relative = cash[t] * 60 / math.fsum(cash[t - 60 : t])
        pressure = max(opposite, 0) / (1 + math.sqrt(scale) / abs(shock) * relative)

        # Rank the raw opposing / own ratio. Log is strictly increasing.
        ratios = []
        for k in (t, t - 5):
            bid, bs, ask, qty = levels[k]
            left, right = bid * bs, ask * qty
            ratios.append(right / left if shock > 0 else left / right)
        post = all(0 < age[i] <= 2e6 for i in (t + 1, t + 6))
        yield ("up" if shock > 0 else "down"), (pressure, *ratios), post, disjoint


def compare_day(row: dict, trades: Path, quotes: Path, chunk_rows: int = 125_000):
    start = int(pd.Timestamp(row["date"], tz="UTC").timestamp()) * 1_000_000
    counts = {}
    bars = _bars(trades, start, counts, chunk_rows)
    book = _book(quotes, start, counts, chunk_rows)
    sample = list(_observations(bars, book, counts))
    for name in ("trades", "quotes", "empty_minutes", "shocks", "immediate", "spaced", "spaced_immediate"):
        _check(row[name], counts[name], name)
    for mode in ("primary", "post", "disjoint"):
        for side in ("up", "down"):
            kept = [
                x
                for s, x, post, spaced in sample
                if s == side and (mode == "primary" or (post if mode == "post" else spaced))
            ]
            result = row[mode][side]
            key = f"{trades.name} {mode} {side}"
            _check(result["n"], len(kept), key + " count")
            reason = "few" if len(kept) < 8 else None
            if not reason:
                p, now, lag = zip(*kept, strict=True)
                for name, values in (("pressure", p), ("now", now), ("lag", lag)):
                    if len(set(values)) == 1:
                        reason = f"constant_{name}"
                        break
            if result["reason"] != reason:
                raise ValueError(f"{key} exclusion differs")
            if reason is None:
                _check(result["now"], spearmanr(p, now).statistic, key + " now")
                _check(result["lag"], spearmanr(p, lag).statistic, key + " lag")


def _means(records, stats):
    """Pandas reduces common asset dates first, with one vote per calendar date."""
    _check(stats["sessions"], len(records), "instrument-days")
    daily = records.groupby(level="date").mean()
    _check(stats["dates"], len(daily), "dates")
    if daily.empty:
        if stats["mean"] is not None:
            raise ValueError("unexpected comparison on empty support")
        return
    for metric, values in daily.items():
        _check(stats["mean"][metric], values.mean(), metric)
        for date, value in values.items():
            _check(stats["by_date"][date][metric], value, date + " " + metric)
        if len(values) > 1:
            omitted = [values.drop(date).mean() for date in values.index]
            _check(stats["omit_range"][metric][0], min(omitted), "minimum " + metric)
            _check(stats["omit_range"][metric][1], max(omitted), "maximum " + metric)


def reconcile(packet: dict):
    """Check daily, paired and selection contrasts through a separate grouped calculation."""
    rows = pd.json_normalize(packet["days"]).set_index(["venue", "date", "asset"])
    primary = {}
    for mode in ("primary", "post", "disjoint"):
        pair = []
        for venue in ("binance", "kraken"):
            data = rows.loc[venue]
            cols = [f"{mode}.{side}.{m}" for side in ("up", "down") for m in ("now", "lag")]
            frame = data[cols].dropna().astype(float)
            scores = pd.DataFrame(index=frame.index)
            for key in ("now", "lag"):
                scores[key] = frame.filter(regex=key + "$").mean(axis=1)
            scores["contrast"] = scores.now - scores.lag
            result = packet["venues"][venue]
            _means(scores, result[mode])
            _check(
                result[mode]["included_pairs"],
                int(data.loc[scores.index, [f"{mode}.{s}.n" for s in ("up", "down")]].sum().sum()),
                "included pairs",
            )
            if mode == "primary":
                primary[venue] = scores
            elif mode == "post":
                _means((scores - primary[venue]).dropna(), result["post_minus_primary"]["difference"])
            pair.append(scores)
        _means((pair[0] - pair[1]).dropna(), packet["binance_minus_kraken"][mode]["difference"])


def audit(cache: Path, packet: dict, workers: int = 2):
    expected = pins()

    def run(row):
        asset = row["asset"]
        if row["venue"] == "binance":
            symbol = asset + "USDT"
        else:
            symbol = ("XBT" if asset == "BTC" and row["date"] < "2026-07-10" else asset) + "-USD"
        names = [
            f"{row['venue']}_{k}_{row['date'].replace('-', '_')}_{symbol}.csv.gz"
            for k in ("trades", "quotes")
        ]
        for name in names:
            verify(cache / name, expected[name])
        compare_day(row, *(cache / name for name in names))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, packet["days"]))
    reconcile(packet)
