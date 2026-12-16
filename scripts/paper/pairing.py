"""A post hoc algebraic check of what pressure and reversal measure together."""

from .layout import L, data, signed


def pairing(b):
    periods = data("pairing/summary.json")["periods"]
    first = periods["primary"]["1"]
    b.begin(
        "Mechanism",
        "Does it have to be the same shock?",
        "One part of the interaction is already determined by three controls. We can isolate "
        "the extra information from pairing a reversal with its own shock.",
    )
    b.para(
        "Let W be the sum of shock weights. Controls already sees W, total weighted pressure P "
        "and total weighted unwind U. Multiplying their weighted averages by each other and by W "
        "gives M. What remains of the joint term R is a weighted covariance K."
    )
    b.formula(
        "M = P × U / W             K = R - M             R = sum(w × p × a)",
        "K = W × covariance of pressure and unwind with weights w / W",
    )
    b.note(
        "With no shock, set M and K to zero. One shock gives K = 0. In 2023-2025, "
        f"{first['zero']:,} hours had no shocks, {first['one']:,} had one and {first['many']:,} had several."
    )
    b.heading("Hold the averages fixed")
    b.para(
        "Suppose two shocks each account for 30% of hourly variance. Their pressure scores are 0.9 and 0.1. "
        "When the first unwinds by 80% and the second by 20%, R is 0.222. Swapping the two unwinds lowers "
        "it to 0.078. M stays at 0.150. K changes from +0.072 to -0.072."
    )
    b.para(
        "We refit two alternatives on the same rolling windows. <b>Product</b> adds M to Controls. "
        "<b>Split</b> also gives K a separate coefficient. Reversal adds the sum M + K as one column. "
        "We fixed these comparisons after seeing the original results and before fitting the alternatives."
    )
    b.caption("Table 3    Relative loss reduction. Positive favours the first model.")
    rows = []
    wins = 0
    for name, label in (("primary", "2023-25"), ("transport", "2026")):
        for h in ("1", "6"):
            row = periods[name][h]
            wins += sum(v["split_vs_product"] > 0 for v in row["markets"].values())
            rows.append(
                [
                    f"{label}   {h}h",
                    *[
                        signed(row[k], 4) + "%"
                        for k in ("product_vs_controls", "product_vs_reversal", "split_vs_product")
                    ],
                ]
            )
    b.table(
        ["Period", "Product vs Controls", "Product vs Reversal", "Split vs Product"],
        rows,
        [0.22, 0.27, 0.27, 0.24],
        height=19,
    )
    b.note(
        f"Split beat Product in {wins} of 16 individual market comparisons. The pooled gain was negative "
        "in every row. All fits use the same penalty on standardised slopes. Changing the basis can "
        "change the effective penalty. The later sample runs through November."
    )
    b.heading("Where did the original one-hour gain come from?")
    neg, other = first["negative"], first["nonnegative"]
    b.aside(
        f"The hypothesis predicted a negative coefficient. In 2023-2025, {neg['n']:,} cases with that sign "
        f"contributed {signed(neg['contribution_pp'], 4)} percentage points. The other {other['n']:,} "
        f"contributed {signed(other['contribution_pp'], 4)} points. Both use total Controls loss as denominator."
    )
    b.para(
        "The groups cover different weeks and markets. The other coefficients change too. These descriptive "
        "calculations weaken the proposed explanation. They do not change the four primary tests."
    )
    b.link("Algebra, signs and substitutions", "pairing.md")
    b.link("Refit rules", "pairing-plan.md", L + 184)
    b.end()
