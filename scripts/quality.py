"""Check the archived comparisons or rebuild them from the full historical cache without replacing prices."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ASSETS, ROOT, STUDY, digest
from src.intraday import hourly_check as hourly
from src.intraday import quality_replay as replay
from src.intraday import transaction_check as transactions
from src.intraday.early_warning import expand
from src.intraday.reserve_study import EARLIER, REPORT, schedule, sources, totals
from src.intraday.verify import match, read_json, require

QUALITY = STUDY / "quality"
RESULT = QUALITY / "results.json"
EXPECTED = "9a4ac3776516f356d063811eee571fa7af5ede170b0a7ae148302c9515945e00"


def inputs():
    hourly.pins()
    transactions.trade_pins()
    paths = [
        "research/intraday/" + name
        for name in (
            "minutes.json",
            "ticks.json",
            "quality/hours.json",
            "reserve/trades.json",
            "reserve/summary.json",
            "evidence/daily.csv.gz",
            "evidence/summary.json",
        )
    ] + [
        "src/intraday/" + name + ".py"
        for name in (
            "hourly_check",
            "transaction_check",
            "feed_check",
            "quality_replay",
            "sources",
            "evaluate",
        )
    ]
    return {name: digest(ROOT / name) for name in paths}


def check_days(days):
    require(set(days) == set(transactions.DAILY.values()), "trade day inventory")
    for row in days.values():
        require(
            row["scheduled"] == 1440 and row["observed"] == row["controls"] + len(row["ordinary"]), "minutes"
        )
        require(row["overrun_trades"] == 0 and row["inclusive"] == row["ordinary"]["0"], "overrun")
        require(all(not d["different"] for d in row["ordinary"].values()), "affected trades")
        errors = row["mismatches"]
        require(len({e["minute"] for e in errors}) == len(errors) <= row["controls"], "trade mismatches")
        require(
            row["trades"] - row["reported"] == sum(e["observed"] - e["reported"] for e in errors),
            "trade count",
        )
        match(dict(Counter(k for e in errors for k in e["fields"])), row["different"], "fields")
        for e in errors:
            require(0 <= e["minute"] < 1440 and "trades" in e["fields"], "control minute")
            subset = e["subset"]
            require(
                0 <= subset["offset"] <= e["observed"] - e["reported"] and e["reported"] > 0,
                "contiguous trades",
            )


def check_feed(tape):
    d = tape["diagnostics"]
    require(d["days"] == d["rank_days"] == 32, "ID anchors")
    require(
        d["id_duplicates"] == d["id_reversals"] == d["exchange_reversals"] == d["rank_disagreements"] == 0,
        "ID order",
    )
    require(0 <= d["holes_crossing_minutes"] <= d["id_holes"] <= d["ids_missing"], "skipped IDs")
    require(
        d["rank_tested"] == d["messages"] - d["exchange_before_day"] - d["exchange_after_day"], "exchange day"
    )
    require(d["ids_missing"] == tape["exchange_interior"]["shortfall"], "unaccounted interior shortfall")
    for clock, count in (("exchange", d["rank_tested"]), ("receiver", d["messages"])):
        observed = 0
        for name, n in (("first", 1), ("last", 1), ("interior", 1438)):
            row = tape[clock + "_" + name]
            require(all(type(v) is int and v >= 0 for v in row.values()), "feed count")
            require(row["price_comparable"] == row["minutes"] == n * d["days"], "session")
            require(row["reported"] == tape["exchange_" + name]["reported"], "reference count")
            require(
                row["count_lower"] + row["count_equal"] + row["count_higher"] == row["minutes"],
                "bucket totals",
            )
            require(row["shortfall"] - row["excess"] == row["reported"] - row["messages"], "feed deficit")
            require(row["all_equal"] <= row["count_equal"], "joint trade count")
            for k in ("open", "high", "low", "close"):
                require(
                    row["all_equal"] <= row["ohlc_equal"] <= row[k + "_equal"] <= row["minutes"],
                    "trade price counts",
                )
            observed += row["messages"]
        require(observed == count, "feed session total")


def check_sensitivity(stress, months, days):
    bad = replay.exclusions(months, days)
    match(stress["hours"], {k: len(v) for k, v in bad.items()}, "hours removed")
    for k in ASSETS:
        for row in stress["main"][k].values():
            require(row["hours_removed"] == len(bad[k]), "primary removal")
    p = stress["primary"]
    match(replay.recompute(p["days"]), p["scores"], "updated inference")
    original = read_json(STUDY / "evidence" / "summary.json")["periods"]["primary"]["panels"]
    for h, table in p["calibration"]["before"].items():
        for k, r in table.items():
            d = original[h]["distributions"][k]
            match(
                r,
                {"coverage80": d["coverage"]["80"]["rate"], "pinball_pp": d["pinball_pp"]},
                "calibration",
                replay=True,
            )
    old = read_json(REPORT / "summary.json")["periods"]["earlier"]
    x = stress["earlier"]
    require(set(x["spans"]) == set(bad) - set(ASSETS), "earlier markets")
    for field, key in (("replacements", "pooled"), ("on_same_cases", "before_on_same_cases")):
        rows = x[field]
        require(rows.keys() == x["spans"].keys(), "sensitivity sample")
        for k, spans in x["spans"].items():
            require(rows[k]["scored"] == int(expand(spans, len(schedule(EARLIER))).sum()), "matched scores")
        match(totals(list((old | rows).values())), x[key], key)


def build(cache):
    from threadpoolctl import threadpool_limits

    from src.intraday import feed_check

    if cache.resolve().is_relative_to((ROOT / "research").resolve()):
        raise ValueError("choose a private cache outside research/")
    pins = sources()
    months = hourly.check(cache, pins)
    days = transactions.check_days(cache / "replication", pins)
    feed = feed_check.run(cache / "intraday")
    with threadpool_limits(limits=1):
        rerun = replay.stress(cache, months, days)
    return {
        "sha256": inputs(),
        "months": months,
        "totals": hourly.summarize(months),
        "days": days,
        "feed": feed,
        "sensitivity": rerun,
    }


def verify(cache=None):
    require(digest(RESULT) == EXPECTED, "quality report digest")
    report = read_json(RESULT)
    match(inputs(), report["sha256"], "quality inputs")
    match(hourly.summarize(report["months"]), report["totals"], "hour totals")
    check_days(report["days"])
    check_feed(report["feed"])
    check_sensitivity(report["sensitivity"], report["months"], report["days"])
    if cache is not None:
        match(build(cache), report, "raw reconciliation", replay=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="root of an existing full historical cache")
    args = parser.parse_args()
    report = verify(args.cache)
    print("Rebuilt from raw archives." if args.cache else "Checked archived counts and paired inference.")
    total = sum((Counter(report["totals"][k]) for k in ASSETS), Counter())
    print(
        f"Main study   {total['agree']:,} / {total['paired']:,} complete market-hours match all nine fields."
    )
    for clock in ("exchange", "receiver"):
        r = report["feed"][clock + "_interior"]
        print(
            f"{clock.title():12} {r['all_equal']:,} / {r['minutes']:,} interior minutes match count and OHLC."
        )
    for h, rows in report["sensitivity"]["primary"]["scores"].items():
        print(f"{h}h after exclusion   Reversal vs Controls {rows['controls']['pct']:+.4f}%")
    print("Source exclusions are retrospective. The planned 2022 comparison remains unresolved.")


if __name__ == "__main__":
    main()
