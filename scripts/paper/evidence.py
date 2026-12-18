"""Where the effect originates and how the additional markets challenge it."""

from . import charts
from .layout import BLUE, RUST, L, data, signed
from .pairing import pairing
from .sampling import measurement
from .venue import venue


def inference(b):
    main = data("evidence/summary.json")["periods"]["primary"]["panels"]
    b.begin(
        "Inference",
        "Where does the difference come from?",
        "A new predictor must move the forecast in the right direction by enough to cover the cost of moving it too far.",
    )
    b.para(
        "Let B be a benchmark forecast and F the Reversal forecast. Put d = log(F / B) and u = y / B. "
        "Substituting F = B exp(d) into the two QLIKE losses gives an exact decomposition."
    )
    b.formula(
        "Q(y,B) - Q(y,F) = (u - 1)d  -  u [exp(-d) - 1 + d]",
        "                  alignment    curvature penalty",
    )
    b.para(
        "Alignment is positive when an underestimated benchmark is revised up, or an overestimate down. "
        "The second term is nonnegative by convexity of the exponential. These terms compare the two "
        "complete fitted models. Adding a feature can change all coefficients."
    )
    b.caption("Table 2    Average contribution in QLIKE units, 2023-2025")
    rows = []
    for h in ("1", "6"):
        for model in ("controls", "jump"):
            v = main[h]["decomposition"][model]
            rows.append(
                [
                    h + "h vs " + model.capitalize(),
                    signed(v["linear"], 6),
                    f"{v['penalty']:.6f}",
                    signed(v["delta"], 6),
                ]
            )
    b.table(
        ["Comparison", "Alignment", "Penalty", "Net gain"], rows, [0.31, 0.23, 0.23, 0.23], highlight=(0, 2)
    )
    b.note("At six hours the directional change from Controls helps on average. Its penalty is larger.")
    b.heading("Dates, dependence and multiple comparisons")
    b.para(
        "Average the difference across four markets and 24 starts per UTC date. Both horizons, all "
        "predictions and the alternate target must be complete. A 168-hour window propagates outages. "
        "We lose 16 dates around two gaps in early 2023 and the final date of each sample. Earlier "
        "periods cannot use outcomes that end beyond their boundary."
    )
    b.para(
        "For each of 9,999 draws, sample 14-day blocks with replacement on the circular calendar. "
        "Use the same dates for all models, assets and horizons. Missing dates have zero weight. "
        "Resample sums and counts together, then divide. For the basic interval, subtract the 97.5th "
        "and 2.5th percentiles of the centred draws from the observed mean. [5]"
    )
    b.para(
        "The two-sided p-value is one plus the count of absolute centred estimates at least as large "
        "as the absolute observed mean, divided by 10,000. Holm adjusts across the four planned "
        "tests at 5%. Block lengths of 3, 7, 28 and 56 days also leave zero inside the one-hour "
        "interval against Controls. [6]"
    )
    exact = data("bootstrap.json")["primary"]["6"]["controls"]
    b.aside(
        "<b>Why share dates?</b> Controls and Reversal struggle on similar weeks. At six hours, drawing "
        f"their dates independently would multiply the standard deviation of the mean loss gap by "
        f"{exact['independent_sd'] / exact['sd']:.2f}. We calculated both variances over all possible draws. "
        "Resampling fixed forecasts cannot supply new regimes and may understate the risk of rare events."
    )

    def with_five_minute_target(h):
        m = main[h]["five_minute"]
        return signed(100 * m["deltas"]["controls"] / m["means"]["controls"]) + "%"

    b.note(
        f"Using a five-minute return proxy and the same forecasts gives {with_five_minute_target('1')} "
        f"and {with_five_minute_target('6')} against Controls. In 32 paired simulations with disjoint "
        "training and test innovations, the model won 32 times at each horizon with a strong interaction "
        "planted. Without it, the model won 16 times at one hour and 13 times at six."
    )
    b.link("Simulations and alternative targets", "diagnostics.md")
    b.link("Exact bootstrap calculation", "bootstrap.md", L + 230)
    b.end()


def extensions(b):
    new = data("replication/summary.json")
    p = new["cohorts"]["assets"]["panels"]
    b.begin(
        "Market extension",
        "Eight more markets, two hurdles",
        "A second study asks both whether the effect is positive and whether it could reach a 1% reduction "
        "in loss. Distinguishing a small gain from zero and ruling out a large gain are different tasks.",
        section="holdout",
    )
    b.para(
        "After seeing the first results, we published the rules before inspecting ADA, BNB, DOGE, LTC, LINK, "
        "AVAX, ATOM and TRX. We used the original clock and forecasts on January 2023 to November 2026. "
        "The 1,421 complete dates supply 272,832 cases per horizon. These are additional surviving markets "
        "on the same venue and mostly the same dates."
    )
    b.caption("Table 4    Reversal's loss reduction against Controls")
    b.table(
        ["Horizon", "All eight", "Without AVAX", "Rotated placebo"],
        [
            [
                h + " hour" + ("s" if h == "6" else ""),
                signed(r["pct"]) + "%",
                signed(r["exclude_market_pct"]["AVAXUSDT"]) + "%",
                signed(r["rotated_pct"]) + "%",
            ]
            for h, r in p.items()
        ],
        [0.24, 0.22, 0.26, 0.28],
    )
    b.note("Rotated replaces the aligned feature. All omissions retain the full balanced calendar.")
    b.heading("Formal comparisons")
    b.para(
        "Write C and R for mean Controls and Reversal losses. A 1% reduction requires 0.99C - R > 0. "
        "Using this difference retains uncertainty in both losses. The 1% hurdle was a research threshold. "
        "It carries no claim about economic value."
    )
    rows = []
    for h, v in p.items():
        for key, label in (("zero", "C - R"), ("material", "0.99C - R")):
            part = v["tests"][key]
            rows.append(
                [
                    h + "h    " + label,
                    signed(part["delta"], 6),
                    "[" + signed(part["lo"], 6) + ", " + signed(part["hi"], 6) + "]",
                    "Below 1%" if part["decision"] == "below" else "Unresolved",
                ]
            )
    b.table(
        ["Loss contrast", "Mean", "99.375% basic interval", "Decision"],
        rows,
        [0.235, 0.185, 0.36, 0.22],
        highlight=(1,),
    )
    b.note(
        "99,999 paired 14-day draws. Each interval uses a 0.625% error budget, preserving the planned "
        "Bonferroni allocation for eight comparisons even though four failed data validation."
    )
    b.aside(
        "At one hour the upper bound is below the 1% hurdle. The sign remains unresolved. At six hours "
        "neither decision is clear. The gain changes sign at both horizons when AVAX is removed."
    )
    b.heading("An earlier sample failed validation")
    b.para(
        "Four bars on 21 December 2020 end before they start, one in each of BTC, ETH, XRP and LTC. "
        "The 2020-2021 comparisons remain unresolved. We recorded a separate sensitivity rule before "
        "scoring the earlier years. Quarantining the four bars leaves gaps in place. On 579 of 731 dates "
        "the one- and six-hour gains are -0.123% and -0.038%. This result is exploratory."
    )
    b.link("Extension plan", "replication-plan.md")
    b.link("Validation and evidence", "replication.md", L + 95)
    b.link("Earlier clock sensitivity", "clock-sensitivity.md", L + 238)
    b.end()


def avax(b):
    evidence = data("influence/summary.json")
    b.begin(
        "Failure analysis",
        "One shock entered six labels",
        "One market during 12-18 October 2025 contributed 98.79% of the signed six-hour gain across the "
        "eight markets. Both models underestimated risk. This analysis followed inspection of the result.",
        section="holdout",
    )
    charts.window(b, evidence["cohort"]["daily"], [("controls", BLUE), ("reversal", RUST)])
    b.para(
        "The 21:00 UTC shock on 10 October entered six targets starting at 16:00 through 21:00. By the "
        "12 October refit all six labels were mature and supplied 76.84% of summed training variance."
    )
    b.para(
        "The Controls slope on log weekly variance changed from +0.1595 to -1.1580 in original units. "
        "The shock had already left the daily window. The training maximum for weekly minus daily log "
        "variance was 1.214. It ranged from 3.149 to 4.308 over the next 142 cutoffs. When the shock left "
        "the weekly window, predicted variance rose 55.5 times without a new fit."
    )
    b.caption("Table 5    Controls refit at 00:00 UTC, 12 October. Lower loss is better.")
    rows = []
    for k, label in [
        ("baseline", "Full fit"),
        ("event_removed", "Omit event labels"),
        ("placebo", "Omit placebo labels"),
    ]:
        m = evidence["models"]["controls"][k]
        rows.append(
            [
                label,
                signed(m["slope_168"], 4),
                *[f"{m[field]:.4f}" for field in ("loss", "exposed_loss", "recovered_loss")],
            ]
        )
    b.table(
        ["Training", "Slope", "All 168", "First 142", "Last 26"],
        rows,
        [0.32, 0.15, 0.17, 0.19, 0.17],
        height=19,
    )
    b.note(
        "Each row uses identical evaluation outcomes, starting at 01:00 UTC, an hour later than the calendar "
        "chart. The placebo removes six labels one week earlier. All original tests retain every eligible observation."
    )
    b.heading("A check against individual trades")
    b.para(
        "We rebuilt 1,440 bars from 1,222,436 trades. At a single timestamp 3,391 trades span 953 prices. "
        "The next trade was 35.97% lower, 108.901 ms later. A shared timestamp cannot identify a parent order."
    )
    b.para(
        "Merging the two returns at that minute boundary reduces the hourly sum of squares by 37.63%. "
        "Using volume-weighted minute prices leaves 58.11% of the original variation."
    )
    alerts = data("warning/summary.json")["periods"]
    full, omit = (alerts[k]["gap"] for k in ("all", "without_week"))
    b.para(
        "<b>Could we have warned earlier?</b> The log variance gap exceeded its training maximum "
        "two hours before the refit. Switching from Controls to Trailing on such alerts across all eight "
        f"markets cut loss by {full['gain_pct']:.2f}%. Excluding 12-18 October, loss rose "
        f"{-omit['gain_pct']:.2f}% despite {omit['wins']:,} wins in {omit['scored']:,} alerts. "
        "We chose this rule after seeing the failure."
    )
    b.link("Refit experiment and trade reconciliation", "influence.md")
    b.link("Warning times and losses", "warning.md", L + 229)
    b.end()


def constraint(b):
    s = data("constraint/summary.json")
    p = s["periods"]["primary"]
    b.begin(
        "Model restriction",
        "A boundary solution helps, within limits",
        "A negative weekly coefficient can turn an extreme week into a very low forecast. We restricted "
        "one coefficient, then tested the change on six additional markets before the motivating shock.",
        section="constraint",
    )
    b.para(
        "With standardised inputs z and log forecast g = a + z'b, minimise the mean of g + y exp(-g) "
        "plus 0.005 times the sum of squared slopes. The intercept a is unpenalised. Require the slope on "
        "log 168-hour variance to be nonnegative, keeping the other inputs fixed."
    )
    b.para(
        "The penalty gives strictly positive curvature in every direction with a nonzero slope component. "
        "Positive targets give it in the intercept direction too. If the unrestricted slope is negative, "
        "the unique feasible optimum lies at zero. We refit every other coefficient on that boundary. "
        "The largest optimality residual across 1,236 fits was below one billionth."
    )
    b.para(
        "At a boundary solution the weekly gradient must be nonnegative and the other gradients "
        "must vanish. The restriction changed 17,328 of 143,280 scored forecasts. On 609 of 995 dates "
        "the two Controls forecasts were identical across all markets."
    )
    b.caption("Table 8    Six-hour loss reduction of restricted Controls, January 2023 to September 2025")
    rows = []
    for market, result in p["by_market"].items():
        k = result["kkt"]
        rows.append(
            [
                market.removesuffix("USDT"),
                f"{k['boundary']} / {k['windows']}",
                signed(result["pct"]["controls"]) + "%",
                signed(result["pct"]["har"]) + "%",
            ]
        )
    rows.append(["All six", "106 / 870", signed(p["pct"]["controls"]) + "%", signed(p["pct"]["har"]) + "%"])
    b.table(
        ["Market", "Boundary fits", "vs Controls", "vs HAR"],
        rows,
        [0.21, 0.26, 0.27, 0.26],
        highlight=(6,),
        height=18,
    )
    b.note(
        "Counts include refits serving at least one of 143,280 scored cases across 995 dates. "
        "HAR uses only variance history and calendar terms. We required a positive gain and Holm rejection "
        "against each comparator. The restriction beat only Controls."
    )
    b.heading("The simpler benchmark remains stronger")
    b.para(
        "The gap against Controls was +0.000391 with a 97.5% basic interval of [+0.000114, +0.000619] "
        "and adjusted p = 0.00264. Against HAR it was -0.001795 with [-0.003383, +0.000467] and "
        "adjusted p = 0.03629. Step-down Holm tests and fixed intervals use different thresholds. "
        "The absolute-tail tests also differ from equal-tail intervals when bootstrap errors are skewed."
    )
    b.aside(
        "<b>The stress period was already familiar.</b> For October 2025 to November 2026, restricted "
        "Controls gained 7.225% against Controls. Removing 12-18 October changes the gain to -0.325%. "
        "At the separate AVAX refit, mean QLIKE fell from 117.052 to 0.630. This is evidence of a "
        "specific failure mode. It gives no general bound on forecast errors."
    )
    b.link("Restriction and decision rule", "constraint-plan.md")
    b.link("Gradient checks and sensitivity", "constraint.md", L + 171)
    b.end()


def followups(b):
    inference(b)
    pairing(b)
    extensions(b)
    avax(b)
    measurement(b)
    venue(b)
    constraint(b)
