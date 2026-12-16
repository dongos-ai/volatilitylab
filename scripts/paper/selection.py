"""Coverage of the twelve exact symbols and the consequence of filtering after the fact."""

import csv
import gzip
from itertools import groupby

from .layout import (
    BODY,
    BOLD,
    DIM,
    FAINT,
    GRID,
    INK,
    MONO,
    STUDY,
    TEAL,
    L,
    R,
    data,
    signed,
)


def coverage(b, result):
    b.caption("Table 8    Coverage and six-hour loss reduction for Reversal against Controls")
    with gzip.open(STUDY / "universe/daily.csv.gz", "rt") as raw:
        rows = list(csv.DictReader(raw))
    y = b.y
    left, right = L + 79, R - 180
    b.line(L, y, R, y, INK, 0.8)
    b.text(L + 4, y + 12, "Rank / pair", 9, INK, BOLD)
    b.text(left, y + 12, "Jan 2023", 9, INK, BOLD)
    b.text(right, y + 12, "Nov 2026", 9, INK, BOLD, "right")
    for label, offset in [("Days", 129), ("Pair alone", 67), ("Omitted", 4)]:
        b.text(R - offset, y + 12, label, 9, INK, BOLD, "right")
    b.line(L, y + 18, R, y + 18, DIM)
    for i, asset in enumerate(result["ranking"]):
        y += 16
        row = result["by_asset"][asset]
        omitted = result["omit"][asset]
        b.text(L + 4, y + 14, f"{i + 1:02}  {asset[:-4]}", 9.5, INK, BOLD)
        present = [int(r["included"]) for r in rows if r["asset"] == asset]
        assert len(present) == 1430 and sum(present) == row["rows"]
        unit = (right - left) / len(present)
        b.rect(left, y + 7, right - left, 6, FAINT)
        start = 0
        for flag, seq in groupby(present):
            width = sum(1 for _ in seq)
            if flag:
                b.rect(left + start * unit, y + 7, width * unit, 6, TEAL)
            start += width
        for day in (365, 731, 1096):
            x = left + day * unit
            b.line(x, y + 4, x, y + 16, GRID, 0.6)
        b.text(R - 129, y + 14, f"{row['rows']:,}", 9.1, BODY, MONO, "right")
        for group, offset in [(row, 67), (omitted, 4)]:
            value = group["contrasts"]["reversal_vs_controls"]["pct"]
            b.text(R - offset, y + 14, signed(value) + "%", 9.1, BODY, MONO, "right")
    b.line(L, y + 19, R, y + 19)
    b.y = y + 26
    b.note(
        "Teal marks dates with all 24 starts. Lines mark January. Missing prices stay missing. The last column "
        "pools the other eleven markets. Three individual markets favoured Reversal. All twelve pooled "
        "omissions still favoured Controls."
    )


def selection(b):
    result = data("universe/summary.json")
    all_markets = result["all"]
    retained = result["endpoint"]
    d = result["decomposition"]
    b.begin(
        "Market selection",
        "What changes when two series end early?",
        f"Reversal increased loss by {-all_markets['contrasts']['reversal_vs_controls']['pct']:.4f}% on twelve pairs. "
        f"Keeping only those present at the end reduces the penalty to "
        f"{-retained['contrasts']['reversal_vs_controls']['pct']:.4f}%. All {d['shared_dates']:,} scored dates remain.",
        section="universe",
    )
    b.para(
        "We fixed a rule before ranking 314 eligible USDT pairs by November 2022 quote volume. We excluded "
        "the 18 markets already studied. We took the first twelve, kept their original tickers and used the "
        "same weekly fits. A refit with fewer than 2,880 usable training rows leaves the week unavailable. [1]"
    )
    coverage(b, result)
    b.heading("The dates stay the same. Their weights change.")
    b.para(
        f"Each of the {all_markets['rows']:,} scored market-days gets equal weight. Requiring a valid bar in the "
        "final minute of November 2026 drops BUSD and MATIC. That removes 949 market-days. At the original "
        f"date weights the average Controls minus Reversal gap changes by {signed(d['composition'], 8)}. "
        f"Reweighting by the remaining daily counts adds {signed(d['date_weights'], 8)}. The net change of "
        f"{signed(d['total'], 8)} QLIKE makes the result look better. No forecast changed."
    )
    b.para(
        "On this sample the weekly restriction beat Controls in twelve markets and HAR in seven. Its pooled "
        "gain over HAR fell from 2.992% to 0.234% after dropping 10-18 October 2025. We chose that omission "
        "before fitting these series, with knowledge of the shock. These comparisons are descriptive."
    )
    b.aside(
        "The current directory may omit historical listings. One ranking file has a modification date after "
        "testing began. It ranks last. The missing histories tell us neither why trading stopped nor the cost of exit."
    )
    b.link("Selection and eligibility", "universe-plan.md")
    b.link("Market and calendar effects", "universe.md", L + 143)
    b.link("Archive limitations", "universe-sources.md", L + 306)
    b.end()
