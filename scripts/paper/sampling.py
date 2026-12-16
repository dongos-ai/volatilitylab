"""Chart the whole clock sensitivity before tracing a single input into the estimator."""

from .layout import BOLD, DIM, GRID, INK, MONO, RUST, TEAL, L, R, data, signed


def bands(b, samples):
    b.caption("Figure 5    Realised variance on the same path, over all possible offsets")
    y = b.y
    left, right = L + 58, R - 133

    def x(value):
        return left + (right - left) * value / 1.5

    for tick in (0, 0.3, 0.6, 0.9, 1.2, 1.5):
        b.line(x(tick), y + 18, x(tick), y + 88, GRID, 0.75)
        b.text(x(tick), y + 99, f"{tick:.1f}", 8.5, DIM, MONO, "centre")
    b.text(L, y + 11, "Spacing", 9, INK, BOLD)
    b.text(R - 65, y + 11, "Mean", 9, TEAL, BOLD, "right")
    b.text(R - 5, y + 11, "UTC", 9, RUST, BOLD, "right")
    for i, (key, label) in enumerate([("60", "1 min"), ("300", "5 min")]):
        row = samples[key]
        v = y + 35 + i * 35
        b.text(L, v + 3, label, 10, INK, BOLD)
        b.line(x(row["p0"]), v, x(row["p100"]), v, DIM, 0.85)
        for end in ("p0", "p100"):
            b.line(x(row[end]), v - 3, x(row[end]), v + 3, DIM, 0.8)
        b.line(x(row["p5"]), v, x(row["p95"]), v, TEAL, 3.5)
        b.dot(x(row["mean"]), v, TEAL, 5)
        b.dot(x(row["mean"]), v, "#FFFFFF", 2)
        b.line(x(row["ordinary"]), v - 8, x(row["ordinary"]), v + 8, RUST, 2.6)
        b.text(R - 65, v + 3, f"{row['mean']:.5f}", 9.25, TEAL, MONO, "right")
        b.text(R - 5, v + 3, f"{row['ordinary']:.5f}", 9.25, RUST, MONO, "right")
    b.y += 109
    b.note(
        "Thin lines span the full range of the unannualised sum of squared log returns. Thick lines cover the "
        "5th to 95th percentiles. Rings mark the mean. Vertical strokes mark the standard clock. The ranges "
        "describe measurements of one path and carry no sampling confidence level."
    )


def measurement(b):
    packet = data("sampling/summary.json")
    hour = packet["hours"][21]
    one = hour["steps"]["60"]
    five = hour["steps"]["300"]
    change = 100 * (1 - one["mean"] / one["ordinary"])
    b.begin(
        "Clock sensitivity",
        "What if the minute ends a little later?",
        f"Only {one['above_us'] / 600000:.2f}% of one-minute offsets gave a larger reading than the UTC clock. "
        f"Averaging over offsets lowered the measured variation by {change:.2f}%. The forecast still failed.",
        section="holdout",
    )
    b.para(
        f"Use all {hour['trades']:,} AVAX trades in the hour starting at 21:00 UTC. Hold the endpoints fixed and "
        "shift the internal cuts. A ten-second offset puts the first cut at 21:00:10 and the last at 21:59:10. "
        "The short end intervals add to one minute. At each cut, take the last price strictly before it."
    )
    bands(b, hour["steps"])
    b.para(
        "The reading changes only when a cut crosses a trade. Sort transaction times modulo the spacing. "
        f"One minute splits into {one['intervals']:,} intervals. Weight each by its duration. At five-minute spacing, "
        f"just {five['above_us']:,} microseconds out of 300 seconds give a higher reading than UTC."
    )
    b.para(
        "A second calculation uses the probability that two changes share a bin. For trades d seconds "
        "apart and spacing s, it is max(1 - d/s, 0). Weight each pair of log changes by this probability "
        "and sum over ordered pairs. Across 24 hours at both spacings, the largest absolute difference "
        "between the methods is below one trillionth. [9]"
    )
    b.heading("Two ways one observation reaches the model")
    b.para(
        "Use the one-minute mean for this hour alone. Change its contribution to the six training outcomes, "
        "the rolling log means or both. Recompute the scaling and fit using every row. Keep all other inputs, "
        "including the jump measure, and all 168 evaluation outcomes fixed."
    )
    b.caption("Table 6    Mean six-hour QLIKE for the week after the refit")
    rows = []
    for key, label in (
        ("ordinary", "No change"),
        ("labels", "Training outcomes"),
        ("predictors", "Variance predictors"),
        ("both", "Both"),
    ):
        r = packet["refits"][key]
        rows.append(
            [
                label,
                signed(r["controls"]["slope_168"]),
                *[f"{r[m]['loss']:.3f}" for m in ("controls", "reversal", "har", "restricted")],
            ]
        )
    b.table(
        ["Replacement", "Slope", "Controls", "Reversal", "HAR", "Restricted"],
        rows,
        [0.26, 0.14, 0.15, 0.15, 0.14, 0.16],
        highlight=(3,),
        height=18.5,
    )
    b.note(
        "Slope refers to Controls’ log weekly coefficient. Restricted requires a nonnegative weekly slope."
    )
    lo = packet["refits"]["p5"]["controls"]["loss"]
    hi = packet["refits"]["p95"]["controls"]["loss"]
    b.aside(
        f"Replacing both inputs at the 5th or 95th percentile gives Controls losses of {lo:.2f} and {hi:.2f}. "
        "All these changes are post hoc. Loss at the mean reading generally differs from mean loss across clocks."
    )
    b.link("Sampling plan", "sampling-plan.md")
    b.link("Derivation, refits and all 24 hours", "sampling.md", L + 117)
    b.end()
