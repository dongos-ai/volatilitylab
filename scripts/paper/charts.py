"""Publication figures drawn directly from released contrasts and daily score series."""

from .layout import BLUE, BOLD, DIM, FAINT, GRID, INK, MONO, PALE, TEAL, L, R, W, signed


def forest(b, panels):
    """Clocks and comparators are kept on one common linear scale."""
    b.caption("Figure 1    Four planned comparisons, 2023-2025")
    top = b.y
    left, right = L + 113, R - 112

    def x(v):
        return left + (v + 0.0045) / 0.009 * (right - left)

    b.rect(L, top, W, 20, FAINT)
    b.text(L + 6, top + 13, "Comparator", 9, INK, BOLD)
    b.text(x(0), top + 13, "QLIKE gap × 1,000", 9, INK, BOLD, "centre")
    b.text(R - 58, top + 13, "Gain", 9, INK, BOLD, "right")
    b.text(R - 6, top + 13, "Raw p", 9, INK, BOLD, "right")
    for tick in (-4, -2, 0, 2, 4):
        pos = x(tick / 1000)
        b.line(pos, top + 20, pos, top + 118, DIM if tick == 0 else GRID, 0.6, tick == 0)
        b.text(pos, top + 130, str(tick), 8.5, DIM, MONO, "centre")
    for i, (h, benchmark) in enumerate([("1", "controls"), ("1", "jump"), ("6", "controls"), ("6", "jump")]):
        a = panels[h]["contrasts"][benchmark]
        y = top + 33 + i * 24
        b.text(L + 6, y + 3, h + "h    " + benchmark.capitalize(), 10, INK, BOLD)
        b.text(R - 58, y + 3, signed(a["pct"]) + "%", 9.3, INK, MONO, "right")
        b.text(R - 6, y + 3, f"{a['p']:.4f}", 9.3, INK, MONO, "right")
        ink = TEAL if h == "1" else BLUE
        b.line(x(a["lo"]), y, x(a["hi"]), y, ink, 1.6)
        for end in ("lo", "hi"):
            b.line(x(a[end]), y - 3.2, x(a[end]), y + 3.2, ink, 1.4)
        b.dot(x(a["delta"]), y, ink, 3.5)
    b.y += 138
    b.note(
        "Dots give mean comparator loss minus Reversal loss. Lines give pointwise 95% basic intervals "
        "from 14-day blocks. Positive values favour Reversal. Gain divides the gap by comparator loss. "
        "All four Holm-adjusted p-values equal 1.000."
    )


def clock(b):
    b.caption("Figure 2    One six-hour forecast, shown in UTC")
    top = b.y
    x = lambda i: L + W * i / 10
    bars = [(0, 3, PALE, "Trailing inputs"), (3, 4, "#FBE8DB", "Gap"), (4, 10, "#E7EEF9", "Six-hour target")]
    for a, z, color, label in bars:
        b.rect(x(a) + 0.5, top + 4, x(z) - x(a) - 1, 27, color)
        b.text((x(a) + x(z)) / 2, top + 21, label, 9.8, INK, BOLD, "centre")
    for a in range(11):
        b.line(x(a), top + 31, x(a), top + 36, DIM)
        if a in (0, 3, 4, 7, 10):
            b.text(
                x(a),
                top + 48,
                f"{a + 5:02d}:00",
                8.85,
                DIM,
                MONO,
                "left" if a == 0 else "right" if a == 10 else "centre",
            )
    b.y += 56
    b.note(
        "Cutoff T is 08:00. The last input bar is 07:59. The first target return compares the 09:00 "
        "minute close with the 08:59 close. The latter enters the outcome only. Longer histories extend off the left edge."
    )


def path(b, rows, *, ticks, dates, height=123):
    """A missing observation interrupts the line but does not reset the accumulated evidence."""
    vals = [v for _, v in rows if v is not None]
    if min(vals) < ticks[0] or max(vals) > ticks[-1]:
        raise ValueError("chart scale excludes observations")
    left, top = L + 37, b.y + 6
    x = lambda i: left + (R - 4 - left) * i / (len(rows) - 1)
    y = lambda v: top + height * (ticks[-1] - v) / (ticks[-1] - ticks[0])
    for tick in ticks:
        b.line(left, y(tick), R - 4, y(tick), DIM if tick == 0 else GRID, 0.6, tick == 0)
        b.text(left - 8, y(tick) + 3, f"{tick:g}", 8.6, DIM, MONO, "right")
    prev = None
    for i, (date, v) in enumerate(rows):
        if v is None:
            b.line(x(i), top, x(i), top + height, "#EEC9AD", max(x(1) - x(0), 0.9))
            prev = None
        else:
            if prev is not None:
                b.line(x(i - 1), y(prev), x(i), y(v), TEAL, 1.2)
            prev = v
        if date in dates:
            b.text(
                x(i),
                top + height + 15,
                dates[date],
                8.6,
                DIM,
                MONO,
                "left" if i == 0 else "right" if i + 1 == len(rows) else "centre",
            )
    b.y += height + 30


def window(b, observations, series):
    """AVAX calendar-day losses after the October refit."""
    b.caption("Figure 4    AVAX six-hour loss by target date in October 2025")
    y = b.y + 5
    scale = max(day[k] for day in observations for k, _ in series)
    step = W / len(observations)
    b.text(L, y + 5, "Daily mean QLIKE", 9, DIM, BOLD)
    for i, (k, color) in enumerate(series):
        x = R - 162 + 85 * i
        b.rect(x, y - 2, 10, 7, color)
        b.text(x + 14, y + 5, k.capitalize(), 9.5, INK, BOLD)
    y += 25
    for i, row in enumerate(observations):
        x = L + (i + 0.5) * step
        for j, (k, color) in enumerate(series):
            h = 85 * row[k] / scale
            b.rect(x - 15 + j * 16, y + 85 - h, 14, h, color)
        b.text(x, y + 99, row["date"][-2:] + " Oct", 8.7, DIM, MONO, "centre")
        b.text(
            x,
            y + 80 - 85 * max(row[k] for k, _ in series) / scale,
            f"{row['controls']:.2f}",
            8.6,
            INK,
            MONO,
            "centre",
        )
    b.line(L, y + 85, R, y + 85, DIM, 0.6)
    b.y = y + 108
    b.note(
        "Labels give Controls loss. The shock leaves the seven-day window at the cutoff of "
        "22:00 on 17 October. Every start on 18 October uses a weekly measure that excludes it."
    )
