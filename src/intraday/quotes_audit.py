"""Offline checks of aggregate denominators, transitions and price summaries."""

from __future__ import annotations

import math

from . import ASSETS, digest
from .evaluate import PERIODS
from .quotes import CAPITAL, STATES, design, summarize
from .quotes_sources import DATES, PUBLIC, pins
from .verify import match, read_json, require

SUMMARY_SHA256 = "01eacdf2789f4b9a6cc7692863f439819ab4c3875d3c8de7587ff748fee09df5"


def _fields(group, template, parts=()):
    """All integer fields in a group are counts. Pool means by their own denominators."""
    require(isinstance(group, dict) and group.keys() == template.keys(), "quote fields")
    for key, sample in template.items():
        value = group[key]
        if isinstance(sample, dict):
            _fields(value, sample, [p[key] for p in parts])
        elif sample is not None:
            require(type(value) is int and value >= 0, key)
            if parts:
                match(value, sum(p[key] for p in parts), "pooled " + key)
        else:
            require(value is None or type(value) is float and math.isfinite(value), key)
            if parts and key == "mean" and group["n"]:
                total = math.fsum(p["n"] * p[key] for p in parts if p["n"])
                match(value, total / group["n"], "pooled price")


def _group(g, hours):
    req, n = g["requests"], g["paired"]
    match(g["hours"], hours, "quote calendar")
    require(max(g["missing_signals"], g["missing_opens"]) <= hours, "missing marks")
    for clock in ("decision", "delayed", "requested_delay"):
        match(sum(g[clock].values()), req if clock == "requested_delay" else hours, clock)
    require(all(g["requested_delay"][s] <= g["delayed"][s] for s in STATES), "delay subset")
    match(g["decision"]["fresh"], req + g["no_change"], "decision coverage")
    match(req, g["buys"] + g["sells"], "direction")
    match(n, g["requested_delay"]["fresh"], "paired coverage")
    prev = None
    for capital in CAPITAL:
        c = g["capital"][str(capital)]
        match(n, sum(c[k] for k in ("both", "lost", "gained", "neither")), "transitions")
        match(c["paired_fit"], c["both"] + c["lost"], "initial fits")
        match(c["delayed_fit"], c["both"] + c["gained"], "delayed fits")
        require(0 <= c["fit"] - c["paired_fit"] <= req - n, "unpaired fits")
        for prefix, denom in (("", req), ("paired_", n), ("delayed_", n)):
            match(c[prefix + "rate"], c[prefix + "fit"] / denom if denom else None, "fit rate")
        if prev:
            for field in ("fit", "paired_fit", "delayed_fit", "both"):
                require(prev[field] >= c[field], "capacity monotonicity")
            require(prev["neither"] <= c["neither"], "miss monotonicity")
        prev = c
    prices = g["prices_bp"]
    for key, p in prices.items():
        if key == "opening":
            require(
                0 <= req - p["n"] <= g["missing_opens"] <= hours - p["n"],
                "opening comparisons",
            )
        else:
            match(p["n"], req if key == "decision" else n, "price denominator")
        match(p["n"], p["equal"] + p["adverse"] + p["favorable"], "price signs")
        if not p["n"]:
            match(p, summarize([])["prices_bp"][key], "empty distribution")
            continue
        require(all(p[k] is not None for k in ("mean", "p05", "median", "p95")), "price values")
        require(p["p05"] <= p["median"] <= p["p95"], "price quantiles")
        if key in ("decision", "paired_decision"):
            require(p["adverse"] == p["n"] and min(p["p05"], p["mean"]) > 0, "half spread")
    if n:
        match(prices["move"]["mean"], prices["delayed"]["mean"] - prices["paired_decision"]["mean"], "move")


def verify(packet: dict | None = None) -> dict:
    if packet is None:
        path = PUBLIC / "summary.json"
        require(digest(path) == SUMMARY_SHA256, "quote summary hash")
        packet = read_json(path)
    pins()
    require(set(packet) == {"design", "feed", "periods"}, "quote sections")
    match(packet["design"], design(), "quote design")
    feed = packet["feed"]
    _fields(feed, dict.fromkeys(("quotes", "quote_ties", "malformed", "locked", "crossed"), 0))
    require(feed["quotes"] >= 60 and feed["quote_ties"] < feed["quotes"], "quote feed")
    require(feed["malformed"] + feed["locked"] + feed["crossed"] <= feed["quotes"], "bad quotes")
    periods, template = packet["periods"], summarize([])
    require(set(periods) == {*PERIODS, "all"}, "quote periods")
    for name in (*PERIODS, "all"):
        group = periods[name]
        require(set(group) == {"markets", "total"} and set(group["markets"]) == set(ASSETS), "markets")
        days = len(DATES)
        if name != "all":
            start, end = PERIODS[name]
            days = sum(start <= day < end for day in DATES)
        hours = 23 * days
        for market, counts in group["markets"].items():
            children = [periods[k]["markets"][market] for k in PERIODS] if name == "all" else []
            _fields(counts, template, children)
            _group(counts, hours)
        _fields(group["total"], template, group["markets"].values())
        _group(group["total"], hours * len(ASSETS))
    return packet
