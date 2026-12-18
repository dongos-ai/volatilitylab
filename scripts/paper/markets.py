"""Cross-venue quote measurements, distribution scores and the costs of changing exposure."""

import csv

from .layout import (
    BOLD,
    DIM,
    GRID,
    INK,
    MONO,
    RUST,
    STUDY,
    TEAL,
    L,
    R,
    W,
    data,
    rate,
    signed,
)


def pressure(b):
    tape = data("evidence/tape.json")
    depth = data("depth/summary.json")
    b.begin(
        "Market microstructure",
        "What was visible before a shock?",
        "The pressure measure has little relation to the absolute value displayed on the opposing side. "
        "The balance between the two sides gives a different result.",
        section="liquidity",
    )
    b.para(
        "Two samples contain 229,694,185 trades and top-of-book updates for BTC and ETH on Binance "
        "spot in USDT and Kraken spot in USD. On each date, the local receiver clock orders the feed. "
        "The last quote must arrive strictly before its boundary and be at most two seconds old. A later "
        "invalid quote supersedes an earlier valid one. [7]"
    )
    b.heading("Absolute value at the best price")
    b.para(
        "The first sample takes 16 quarter starts in 2023-2026. It measures the value displayed at the ask "
        "before an upward shock and the bid before a downward shock. Of 3,896 shocks, 3,581 had usable "
        "quotes at all three required times, including after the response. Mean rank correlations with "
        "pressure were +0.035 on Binance and -0.011 on Kraken."
    )
    assert tape["totals"]["matched"] == 3581
    b.heading("A test of timing on 16 additional dates")
    b.para(
        "For each move, divide opposing value by value on the other side and take the log. Compare the "
        "snapshot just before the shock minute with one five minutes earlier, keeping the same direction. "
        "Large moves are now defined against the preceding 60 minutes. Only prior quotes are required. "
        "Of 4,482 shocks, 4,145 pair successfully and 4,063 contribute to correlations."
    )
    b.caption("Figure 7    Rank correlation of pressure and relative opposing depth")
    y = b.y + 8
    x = lambda v: L + 147 + (v + 0.15) / 0.2 * (W - 176)
    for i, (name, color) in enumerate([("now", TEAL), ("lag", RUST)]):
        a = L + 155 + i * 143
        b.dot(a, y, color, 3.3)
        b.text(a + 9, y + 3, "Just before the move" if i == 0 else "Five minutes earlier", 9.1, INK, BOLD)
    for tick in (-0.15, -0.1, -0.05, 0, 0.05):
        at = x(tick)
        b.line(at, y + 14, at, y + 84, DIM if tick == 0 else GRID, 0.7, tick == 0)
        b.text(at, y + 97, f"{tick:.2f}", 8.6, DIM, MONO, "centre")
    for i, venue in enumerate(("binance", "kraken")):
        s = depth["venues"][venue]["primary"]
        a, z = s["mean"]["now"], s["mean"]["lag"]
        v = y + 31 + i * 37
        b.text(L, v + 2, venue.capitalize(), 10.6, INK, BOLD)
        b.text(L + 65, v + 2, f"{s['included_pairs']:,} events", 8.5, DIM, MONO)
        b.line(x(a), v, x(z), v, DIM, 1.1)
        for value, color in ((a, TEAL), (z, RUST)):
            b.dot(x(value), v, color, 3.7)
            b.text(x(value), v - 8, signed(value, 4), 8.7, color, MONO, "centre")
    b.y = y + 105
    b.note(
        "Rank within market, direction and date with at least eight pairs and variation. Average directions "
        "equally, then markets, then dates. Dots use the same underlying shocks within each venue."
    )
    b.aside(
        "The immediate-minus-earlier differences were -0.0833 and -0.1267. Both stay negative when "
        "any one date is removed. The ratio can fall because the denominator grows. Requiring "
        "spaced events even reverses the immediate sign for Kraken ETH on the six remaining dates."
    )
    b.para(
        "The two studies change the measure, the shock definition and the sample together. Neither isolates "
        "a causal effect of liquidity. The price response could reflect public information or changing order flow."
    )
    b.link("First reconstruction", "tape.md")
    b.link("Two prior quotes", "depth.md", L + 119)
    b.end()


def intervals(b):
    r = data("intervals/summary.json")["periods"]
    b.begin(
        "Forecast distributions",
        "Coverage alone can be misleading",
        "In volatile hours, the historical range misses too often. Forecast scaling helps, but a simple "
        "HAR model captures most of the benefit.",
        section="intervals",
    )
    b.para(
        "At each cutoff, use the previous 1,440 hours of mature realised-to-predicted variance ratios, "
        "requiring at least 960 valid observations. Scale the current variance forecast by each empirical "
        "quantile and take square roots. The 5th, 10th, 25th, 50th, 75th, 90th and 95th percentiles "
        "give annualised volatility ranges. Mean pinball loss weights each probability equally."
    )
    b.para(
        "A direct historical estimate uses past realised variances alone. It can include an outcome for "
        "which no point prediction was available. The matched version uses exactly the same history as "
        "Reversal. In 2023-2025 this changes unconditional 80% coverage by less than 0.06 percentage "
        "points at each horizon. In 2026 the samples already match."
    )
    b.caption("Table 10    Central 80% intervals for six-hour annualised volatility")
    rows = []
    for period, state, desc in [
        ("primary", "all", "2023-25"),
        ("transport", "all", "2026"),
        ("transport", "high", "2026 high"),
    ]:
        for m, label in [("matched", "Historical"), ("har", "HAR"), ("reversal", "Reversal")]:
            row = r[period]["6"][state]["models"][m]
            rows.append(
                [
                    desc + "   /   " + label,
                    rate(row["coverage"], 2),
                    f"{row['width_pp']:.2f}",
                    f"{row['below_pp'] + row['above_pp']:.2f}",
                    f"{row['score_pp']:.2f}",
                ]
            )
    b.table(
        ["Sample and method", "Coverage", "Width", "Miss cost", "Score"],
        rows,
        [0.36, 0.175, 0.155, 0.155, 0.155],
        height=17.5,
        highlight=(2, 5, 8),
    )
    b.note(
        "Historical denotes the matched comparator. High means trailing daily log variance exceeds the "
        "75th percentile of the prior 720 hourly readings with at least 480 valid. The later sample runs "
        "through November. Width, miss cost and score are in percentage points of volatility."
    )
    b.heading("A score that charges for a miss")
    b.para(
        "For outcome v and interval [l, u], the score adds width u - l to ten times the distance from v to "
        "the interval. It equals ten times the sum of pinball losses at 0.10 and 0.90. Lower is better. "
        "This comparison followed inspection of the original coverage results. [8]"
    )
    b.aside(
        "HAR scored better than Reversal by 0.288 points at one hour and 0.177 at six hours in "
        "2023-2025. At six hours in 2026 the gap was +0.107 in Reversal’s favour, with a 95% range of "
        "[-0.109, +0.324]. A high coverage rate by itself would conceal the difference in widths."
    )
    b.note(
        "In each of 9,999 shared 14-day block draws, divide each resampled total by its resampled state "
        "count. The basic intervals are pointwise. Overlap and shifts prevent conditional coverage guarantees."
    )
    with (STUDY / "point-loss.csv").open(encoding="utf-8", newline="") as f:
        (row,) = (
            r for r in csv.DictReader(f)
            if (r["period"], r["horizon"], r["model"]) == ("primary", "1", "reversal")
        )
    b.heading("Why a majority of wins can be misleading")
    b.para(
        "In a follow-up on one-hour Reversal forecasts in 2023-2025, using the median cut mean "
        f"absolute volatility error from {float(row['mae_root_pp']):.3f} to {float(row['mae_median_pp']):.3f} points. "
        f"Its square beat the direct variance forecast in {rate(int(row['wins']) / int(row['n']), 2)} of cases, "
        f"yet mean QLIKE rose from {float(row['qlike_direct']):.3f} to {float(row['qlike_median']):.3f}. "
        "The losses outweighed the wins."
    )
    b.link("Matched histories and paired intervals", "intervals.md")
    b.link("Work through one forecast", "point-loss.md", L + 223)
    b.end()


def wealth_chart(b, gross, net):
    b.caption("Figure 8    Mean of four separate Reversal account returns, cumulative percent")
    left, top = L + 32, b.y + 8
    x = lambda i: left + (W - 110) * i / 36
    y = lambda v: top + 95 * (125 - v) / 150
    for tick in (-25, 0, 25, 50, 75, 100, 125):
        b.line(left, y(tick), x(36), y(tick), DIM if tick == 0 else GRID, 0.6, tick == 0)
        b.text(left - 8, y(tick) + 3, str(tick), 8.25, DIM, MONO, "right")
    for i, label in [(0, "Start"), (12, "Dec 2023"), (24, "Dec 2024"), (36, "Dec 2025")]:
        b.text(x(i), top + 109, label, 8.5, DIM, MONO, "left" if i == 0 else "right" if i == 36 else "centre")
    for label, series, color in [("Gross", gross, TEAL), ("5 bp", net, RUST)]:
        last = 0
        assert len(series) == 36
        for i, v in enumerate(series, 1):
            now = (v - 1) * 100
            assert -25 < now < 125
            b.line(x(i - 1), y(last), x(i), y(now), color, 1.5)
            last = now
        b.dot(x(36), y(last), color, 2.6)
        b.text(R, y(last) + 3, label + " " + signed(last, 2) + "%", 9.05, color, BOLD, "right")
    b.y = top + 119


def costs(b):
    history = data("evidence/economics.json")["periods"]
    p = history["primary"]
    results = {(r["model"], r["bps"]): r for r in p["results"]}
    b.begin(
        "Hypothetical accounts",
        "Five basis points can erase the gain",
        "The forecasts determine how much risk to take. The strategy makes no forecast of return direction. "
        "It trades often enough for its cost assumptions to dominate the historical result.",
        section="costs",
    )
    b.para(
        "Each asset has its own long-only account with zero cash yield. For one-hour variance forecast f, "
        "the target weight is w = min(1, 0.30 / sqrt(f)). We mark at the first trade in the opening "
        "minute. Missing prices leave inventory unchanged. A missing signal requests cash. Entry and "
        "terminal liquidation incur the same one-way rate as every adjustment."
    )
    wealth_chart(b, results["reversal", 0]["wealth"], results["reversal", 5]["wealth"])
    b.note(
        "Each curve averages separate account values at month end. Intermediate hourly marks are omitted. "
        "Five basis points is 0.05% of the absolute amount traded. These are hypothetical all-in costs."
    )
    rows = []
    for m, label in (
        ("trailing", "Trailing"),
        ("har", "HAR"),
        ("controls", "Controls"),
        ("reversal", "Reversal"),
        ("band", "Reversal, band"),
    ):
        q = (next(r for r in p["band"] if r["model"] == "reversal") if m == "band" else results[m, 5])["mean"]
        rows.append(
            [
                label,
                signed(q["return_pct"], 2) + "%",
                f"{q['risk_pct']:.2f}%",
                f"{q['annual_turnover']:.1f}×",
                f"{q['max_drawdown_pct']:.2f}%",
            ]
        )
    b.table(
        ["At 5 bp", "Net return", "Risk", "Turnover", "Drawdown"],
        rows,
        [0.28, 0.18, 0.16, 0.18, 0.20],
        height=17.6,
        highlight=(3,),
    )
    b.note(
        "Returns are cumulative. Risk and one-way turnover are annualised. Drawdown averages the four "
        "maximum drawdowns. The band skips small adjustments within five percentage points of target."
    )
    b.heading("A break-even bound from the gross accounts")
    b.para(
        "For pre-trade weight u and one-way rate c, trade fraction d = (w - u) / (1 + s c w), with "
        "s the sign of w - u. Then (u + d) / (1 - c |d|) = w. The next drifted weight is independent "
        "of c. Let V be total zero-cost turnover and W(c) terminal wealth. Bounding each log funding "
        "factor between -c |w - u| / (1 - c) and -c |w - u| / (1 + c) gives"
    )
    b.formula("W(0) exp(-c V / (1 - c))  <=  W(c)  <=  W(0) exp(-c V / (1 + c)).")
    b.aside(
        "Average the four bounds after exponentiating. Reversal breaks even against cash between 4.668 "
        "and 4.673 bp on this path. The bound has no statistical confidence level. January-November "
        "2026 lost 28.64% before costs and 44.25% at 5 bp."
    )
    b.link("Self-financing derivation and all fee scenarios", "economics.md")
    b.end()


def sizes(b):
    q = data("quotes/summary.json")["periods"]["all"]
    a = q["total"]
    b.begin(
        "Displayed liquidity",
        "An opening trade has no promised size",
        "At 100,000 USDT of hypothetical account equity, 91.4% of desired adjustments fit at the "
        "displayed best price. At one million, 47.8% fit.",
        section="costs",
    )
    b.para(
        "We use only hourly Reversal with no trading band. We fixed this rule before opening 60 new "
        "quote files across the four markets. The sample "
        "uses the first day of March, June, September and December through November 2026, starting in "
        "2023. The 15 dates avoid both earlier quote samples. A day starts at 01:00 for this test because "
        "midnight lacks a prior message in the same file."
    )
    b.para(
        "Among 1,380 hourly decisions, 18 had a quote older than two seconds and 79 required no change. "
        "The remaining 1,283 requests included 683 increases and 600 decreases. We used the last quote "
        "received strictly before the hour. The opening trade played no part in sizing the current request."
    )
    b.heading("One price level, fixed direction")
    b.para(
        "Reprice the previous holdings at midpoint M. With current risky fraction u, desired fraction w "
        "and hypothetical equity C, the side price X is the ask on increases or bid on decreases. "
        "Ignoring additional fees, q base units leave marked wealth C + q(M - X). Solving for q gives"
    )
    b.formula("q = C (w - u) / (M + w (X - M)).    Fits if |q| <= displayed units.")
    b.caption("Table 11    Fraction of adjustments that fit at the decision time")
    rows = []
    for name, v in [*((k[:-4], v) for k, v in q["markets"].items()), ("All four", a)]:
        rows.append(
            [
                name,
                f"{v['requests']:,}",
                *[rate(v["capital"][str(c)]["rate"]) for c in (10000, 100000, 1000000)],
            ]
        )
    b.table(
        ["Market", "Requests", "10,000", "100,000", "1,000,000"],
        rows,
        [0.24, 0.19, 0.19, 0.19, 0.19],
        height=18,
        highlight=(4,),
    )
    b.note(
        "Columns use account equity in USDT, reset at each observation. They measure requested changes in "
        "exposure. An account of 100,000 USDT rarely requests a trade of that full size."
    )
    b.heading("The book can change before the next minute")
    b.para(
        "Keep the quantity fixed and repeat at the quote immediately before the next minute. Of 1,273 "
        "paired adjustments at 100,000 USDT, 105 lost sufficient size and 66 gained it. The count fell "
        "from 1,163 to 1,124. The signed side price relative to the original midpoint ranged from "
        "-13.58 to +14.17 bp between the 5th and 95th percentiles. Positive means adverse."
    )
    b.aside(
        "This observation checks displayed capacity only. Cancellations, arrival order, partial fills, "
        "deeper levels and feedback from the request are unknown. The quote sample cannot turn the "
        "hypothetical returns into realised performance."
    )
    b.link("Quote sample, marginal prices and validation", "quotes.md")
    b.end()


def applications(b):
    pressure(b)
    intervals(b)
    costs(b)
    sizes(b)
