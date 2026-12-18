"""The study question, the clock and the decisions made before inspecting the primary sample."""

import csv
import gzip

from . import charts
from .layout import STUDY, data, signed


def opening(b, panels):
    b.begin(
        "Findings",
        "Does a fast reversal\npredict calmer trading?",
        "Pairing a five-minute reversal with trading pressure gave no reliable gain in one- or six-hour "
        "forecasts. In eight other markets, one bad forecast week drove an apparent improvement.",
        cover=True,
    )
    b.para(
        "<b>Question.</b> Does it matter that selling pressure and a price rebound occurred on the same "
        "move? We study both directions using public minute bars on four crypto spot markets. Controls "
        "already includes pressure and reversal separately. Reversal adds their interaction. We score "
        "all eligible hours, including those without a shock. One hour separates inputs and targets."
    )
    b.para(
        "<b>Result.</b> On 1,079 complete days in 2023-2025, the additional term cut one-hour loss by 0.185% "
        "against Controls. Only XRP improved. At six hours the effect changed sign. The broader comparison "
        "against Jump includes five other terms. All four primary intervals contain zero."
    )
    b.para(
        "<b>Mechanism.</b> The one-hour gain came from weeks when the fitted sign opposed the hypothesis. "
        "In a follow-up, discarding information about which shock reversed improved the average in both periods."
    )
    charts.forest(b, panels)
    b.heading("What the average concealed")
    b.para(
        "On eight further markets, one week of AVAX accounted for 98.79% of the total six-hour loss reduction. "
        "Six overlapping training labels made up 76.84% of the summed training variance. The fitted coefficient "
        "on weekly variance turned sharply negative. As the same shock persisted in the inputs, both forecasts "
        "fell far below subsequent risk. A price-only HAR test found a similar failure on Bybit."
    )
    b.para(
        "A follow-up fixed this coefficient at the boundary whenever the ordinary estimate was negative, "
        "then refit all remaining terms. On six new markets before the shock, the restriction outperformed "
        "the original Controls model by 0.143%. A simpler volatility benchmark still won on every market."
    )
    b.aside(
        "<b>Scope.</b> A separate twelve-market study retains two series that end early. Historical periods share "
        "training data. A prospective pilot tests timing and scoring. No live trades were placed."
    )
    b.link("Study design", "protocol.md")
    b.end()


def design(b):
    b.begin(
        "Measurement",
        "What was known at the cutoff?",
        "The model can use a rapid reversal only once it has happened. Both the shock and "
        "its response must finish inside the last observed hour.",
    )
    b.para(
        "We use Binance spot minute bars for BTC, ETH, SOL and XRP against USDT. A year of history "
        "precedes evaluation. Of 10,339,200 possible minutes from January 2022 through November 2026, "
        "10,338,875 are valid. The 325 missing minutes include four shortened bars. A complete bar "
        "with zero trades stays. No return crosses a gap. [1]"
    )
    charts.clock(b)
    b.para(
        "For a start S and horizon h of one or six hours, sum squared minute log returns over the target, "
        "multiply by 8,760 / h and floor the result at 0.00000001. Call this annualised variance y. "
        "It measures realised variation in recorded transaction prices, including microstructure noise. "
        "A second calculation uses five-minute returns."
    )
    b.heading("Is the reversal attached to the same shock?")
    b.para(
        "Write r for a minute log return, V for its traded quote value and v for the sum of squared returns "
        "in that hour. A shock requires r² > 4v / 60. Only the first 55 minutes qualify, so the next five "
        "returns are known before the cutoff. Let b equal twice the taker-buy fraction of V minus one. "
        "The pressure proxy p rewards directional imbalance and a large move for its volume."
    )
    b.formula(
        "weight w = r² / v        unwind a = clip(-sum(next five returns) / r, 0, 1)",
        "p = max(0, sign(r) b) × |r| / (|r| + sqrt(v / 60) × V / mean(V))",
        "joint reversal R = sum(w p a) over qualifying shocks",
    )
    b.note(
        "Mean volume uses all 60 minutes. Flat hours contribute zero. Set pressure to zero at zero volume. "
        "The term is bounded between zero and one. Adjacent shocks can share response minutes."
    )
    b.heading("What the joint term adds")
    b.para(
        "<b>HAR</b>, a heterogeneous autoregression, uses log mean variance over 1, 6, 24 and 168 hours plus calendar cycles. <b>Jump</b> adds "
        "downside share, signed normalised return and the positive share above bipower variation. [2, 3] "
        "<b>Controls</b> adds relative volume, absolute imbalance, sum(w), sum(w p) and sum(w a). "
        "<b>Reversal</b> adds R alone."
    )
    b.para(
        "A <b>Rotated</b> placebo shifts the 55 responses by 27 positions within the hour before pairing them "
        "with pressure. <b>Trailing</b> uses the previous day’s variance. No response uses target prices."
    )
    b.para(
        "R contains both a nonlinear function of the three marginal summaries and a covariance "
        "within each hour. A follow-up separates their contributions. Prices and volumes alone cannot "
        "distinguish a liquidity shortage from news."
    )
    b.link("Exact terms, zero conventions and calendar features", "protocol.md")
    b.end()


def accumulated():
    total = 0
    with gzip.open(STUDY / "evidence/daily.csv.gz", "rt", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if r["period"] != "primary" or r["horizon"] != "1":
                continue
            if r["included"] == "True":
                total += float(r["controls"]) - float(r["reversal"])
                yield r["date"], total
            else:
                yield r["date"], None


def scores(b, panels, later):
    b.begin(
        "Walk-forward estimates",
        "A small gain with one source",
        "Reversal improved on Controls at one hour only because of XRP. An upward move in the curve "
        "indicates lower Reversal loss on that date.",
    )
    b.caption("Figure 3    Cumulative daily mean QLIKE difference, Controls minus Reversal")
    charts.path(
        b,
        list(accumulated()),
        ticks=(-0.5, 0, 0.5, 1, 1.5, 2),
        dates={
            "2023-01-01": "Jan 2023",
            "2023-10-01": "Oct 2023",
            "2024-07-01": "Jul 2024",
            "2025-04-01": "Apr 2025",
            "2025-12-31": "Dec 2025",
        },
    )
    b.note(
        "Amber marks incomplete days, including the final date. Gaps interrupt the line. The running sum "
        "is a forecast score, with no currency units or investment interpretation."
    )
    b.heading("Estimate, freeze, update")
    b.para(
        "At weekly refits, each market and horizon uses at least 2,880 observations with target ends in the "
        "previous 4,320 hours through the refit. The fit uses only mature labels. Standardisation is local "
        "to the training window. Between refits, forecasts use new features and fixed coefficients."
    )
    b.para(
        "For variance forecast f, the loss Q(y,f) = y/f - 1 - log(y/f) strongly penalises underprediction. "
        "It targets the conditional mean of positive measured variance. The minimum of expected loss occurs "
        "at f = E[y | inputs]. Interpreting it as a forecast of latent variance requires assumptions about the proxy. [4]"
    )
    b.caption("Table 1    Mean QLIKE on matched hourly forecasts. Lower is better.")
    names = {
        "trailing": "Trailing",
        "har": "HAR",
        "jump": "Jump",
        "controls": "Controls",
        "rotated": "Rotated",
        "reversal": "Reversal",
    }
    b.table(
        ["Model", "2023-25, 1h", "2023-25, 6h", "2026, 1h", "2026, 6h"],
        [
            [label, *[f"{p[h]['means'][k]:.6f}" for p in (panels, later) for h in ("1", "6")]]
            for k, label in names.items()
        ],
        [0.22, 0.21, 0.21, 0.18, 0.18],
        height=18,
        highlight=(5,),
    )
    b.note(
        "The later period is January-November 2026. There are 103,584 and 31,968 cases per horizon, "
        "respectively. The overlapping six-hour target makes successive errors dependent."
    )
    other = panels["1"]["exclude_market"]["XRPUSDT"]
    omitted = 100 * other["deltas"]["controls"] / other["means"]["controls"]
    b.aside(
        f"<b>Drop XRP.</b> At one hour the gain falls to {signed(omitted)}% on the identical calendar. "
        "The coefficient was negative in 52 of 157 XRP refits dated in 2023-2025. Across markets, "
        "forecasts with that predicted sign actually lost to Controls."
    )

    def gain(row):
        return signed(100 * row["deltas"]["controls"] / row["means"]["controls"]) + "%"

    yearly = [gain(panels["1"]["years"][str(y)]) for y in (2023, 2024, 2025)]
    b.note(
        f"One-hour gains against Controls were {yearly[0]} in 2023, {yearly[1]} in 2024, {yearly[2]} in 2025 "
        f"and {gain(later['1'])} in January-November 2026. Omitting 2023 changes the original gain to "
        f"{gain(panels['1']['exclude_year']['2023'])}."
    )
    b.end()


def primary(b):
    periods = data("evidence/summary.json")["periods"]
    panels = periods["primary"]["panels"]
    opening(b, panels)
    design(b)
    scores(b, panels, periods["transport"]["panels"])
