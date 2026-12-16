"""Two same-exchange forecasts and the six cross-exchange substitutions."""

from .layout import BOLD, DIM, FAINT, INK, MONO, PALE, RUST, TEAL, L, W, data, signed

NAMES = {"B": "Binance", "Y": "Bybit"}


def cells(b, losses):
    b.caption("Figure 6    Mean QLIKE on five-minute data for every assignment of the three sources")
    y = b.y
    for index, outcome in enumerate(NAMES):
        origin = L + index * (W + 18) / 2
        b.text(origin, y + 12, "Scored on " + NAMES[outcome], 11, INK, BOLD)
        b.text(origin, y + 31, "Trained on", 9.25, DIM, BOLD)
        for i, market in enumerate(NAMES):
            b.text(origin, y + 51 + 32 * i, NAMES[market], 9.7, INK, BOLD)
            b.text(origin + 98 + 93 * i, y + 31, NAMES[market] + " inputs", 9.25, DIM, BOLD, "centre")
        for i, f in enumerate(NAMES):
            for j, x in enumerate(NAMES):
                a, top = origin + 54 + 93 * j, y + 36 + 32 * i
                val = losses[f + x + outcome]
                local = f == x == outcome
                b.rect(a, top, 88, 28, PALE if local else FAINT)
                b.text(a + 44, top + 14, f"{val:.3f}", 10.2, TEAL if local else INK, MONO, "centre")
                b.rect(a + 5, top + 20, 78 * val / max(losses.values()), 2.4, RUST)
    b.y += 108
    b.note(
        "Green cells use one exchange throughout. The bars use a common scale starting at zero. The other "
        "six cells combine sources to diagnose the difference. They assume no cross-exchange trading."
    )


def venue(b):
    packet = data("venue/summary.json")
    grids = packet["grids"]
    main = grids["5"]["last"]
    full = main["periods"]["full"]
    b.begin(
        "Exchange comparison",
        "Does the error recur on another exchange?",
        "On five-minute returns, a trailing average beat HAR by a wide margin on both Binance and Bybit. "
        "A fifteen-minute clock reduced both errors and reversed the ranking of the exchanges.",
        section="venue",
    )
    b.para(
        "We fixed the rule before examining this AVAX week on Bybit. To avoid making assumptions about trade "
        "direction we used only prices. Both venues supplied the same 4,320 training cutoffs and 168 subsequent "
        "six-hour targets. Each venue used its own prices at every step of the refit on 12 October 2025. [1, 10]"
    )
    b.caption("Table 6    Same-exchange forecasts for the week after the shock")
    rows = []
    for step in ("5", "15"):
        g = grids[step]
        sample = g["last"]
        group = sample["periods"]["full"]
        for k, name in NAMES.items():
            rv = (g["B"] if k == "B" else sample["Y"])["event_rv"]
            rows.append(
                [
                    step + " min  /  " + name,
                    f"{rv:.5f}",
                    f"{100 * sample['event_shares'][k]:.2f}%",
                    signed(sample["fits"][k]["slope_168"], 4),
                    f"{group['losses'][k * 3]:.4f}",
                    f"{group['trailing'][k]:.4f}",
                ]
            )
    b.table(
        ["Price clock", "Shock RV", "Share", "Slope", "HAR", "Trailing"],
        rows,
        [0.235, 0.153, 0.145, 0.145, 0.168, 0.154],
        highlight=(0, 1),
        height=19,
    )
    b.note(
        "Shock RV sums squared log changes for the hour starting at 21:00 UTC on 10 October. Share measures "
        "the six overlapping labels as a fraction of training variance. Slope refers to the log weekly predictor. "
        "HAR and the trailing 24-hour mean are scored by QLIKE. Lower is better."
    )
    cells(b, full["losses"])
    b.para(
        "Switching from Binance to Bybit lowered five-minute loss by 71.49. Averaging the changes across all "
        "six orders gives -28.16 for training and -44.08 for forecast inputs. Switching the outcome prices "
        "alone increased loss in every order, by 0.75 on average. All three signs reversed at fifteen minutes. [11]"
    )
    b.para(
        "After the shock left the weekly input, both five-minute fits beat their local trailing averages over "
        "the final 26 cutoffs. The episode is shared across venues. A second price source does not give us a "
        "second event or identify why prices moved."
    )
    b.aside(
        f"<b>One minute remains unresolved.</b> Each interval needs a trade. The longest complete stretch on "
        f"Bybit was {grids['1']['last']['Y']['longest_run']} hours. HAR needs 168. Where multiple trades shared "
        "the last timestamp, choosing the first instead changed Bybit's five-minute loss from 32.05 to 32.18."
    )
    b.link("Paired clock rules", "venue-plan.md")
    b.link("Data checks and substitution tests", "venue.md", L + 124)
    b.end()
