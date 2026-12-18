"""Independent intraday reanalysis, with no application imports.

Run `python scripts/audit_intraday.py` for the public daily experiment.
Add `--cache CACHE` to refit directly from the 236 original minute ZIPs.
For an optional additional check, `--panel RUN/panel` also certifies every
fit and compares each stored outcome, forecast and quantile offline.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import zipfile
from bisect import bisect_left, insort
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1] / "research" / "intraday"
EVIDENCE = STUDY / "evidence"
# An audit should fail if the specification changes beneath it.
DESIGN = "ea2f06bf98348bab492710d17944d438fe5d279b01dede0bac19fc004fa52007"
MINUTES = "b49ce9031ea9f8b6192931162dfa65cf8a6b9575307924e2136693fdb4b5bd95"
PERIODS = {"primary": ("2023-01-01", "2026-01-01"), "transport": ("2026-01-01", "2026-12-01")}
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
HORIZONS = (1, 6)
MODELS = ("trailing", "har", "jump", "controls", "rotated", "reversal")
PROBS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
BLOCKS = (14, 3, 7, 28, 56)
DRAWS = 9999


def require(ok, label: str) -> None:
    if not ok:
        raise ValueError(f"Intraday audit failed for {label}")


class Comparisons:
    """Keep only residual maxima, tolerances and counts. Never export raw arrays."""

    def __init__(self):
        self.metrics: dict[str, dict] = {}

    def check(self, group: str, actual, expected, label: str, *, atol=1e-11, rtol=1e-9) -> None:
        a, b = np.asarray(actual, float), np.asarray(expected, float)
        require(a.shape == b.shape and not np.isinf(a).any() and not np.isinf(b).any(), label)
        require(np.array_equal(np.isnan(a), np.isnan(b)), f"{label} gap pattern")
        error = abs(a - b)
        bad = error > atol + rtol * abs(b)
        if bad.any():
            idx = tuple(int(i) for i in np.unravel_index(np.argmax(bad), a.shape))
            raise ValueError(f"{label} at {idx} has {a[idx]}, expected {b[idx]}")
        residual = self.metrics.setdefault(group, {"atol": atol, "rtol": rtol, "n": 0, "max_abs": 0.0})
        require((residual["atol"], residual["rtol"]) == (atol, rtol), f"{group} tolerance change")
        residual["n"] += int(np.isfinite(error).sum())
        residual["max_abs"] = max(residual["max_abs"], float(np.fmax.reduce(error.ravel(), initial=0.0)))


def checked_bytes(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"{path.name} digest")
    return raw


def dates(period: str) -> list[str]:
    return pd.date_range(*PERIODS[period], inclusive="left").strftime("%Y-%m-%d").tolist()


def calendars(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Require every calendar day exactly once per horizon, including all gaps."""
    require(list(d) == ["period", "date", "included", "horizon", *MODELS], "daily schema")
    require(d.included.dtype == bool and d.horizon.dtype.kind in "iu", "calendar fields")
    require(len(d) == sum(len(dates(p)) for p in PERIODS) * len(HORIZONS), "calendar size")
    result = {}
    for period in PERIODS:
        expected = dates(period)
        rows = []
        for h in HORIZONS:
            g = d.loc[(d.period == period) & (d.horizon == h)]
            require(g.date.tolist() == expected, f"{period} {h}h dates")
            x = g[list(MODELS)].to_numpy(float)
            require(np.all(np.isnan(x) == ~g.included.to_numpy()[:, None]), "score gaps")
            require(not np.isinf(x).any() and not (x < 0).any(), "daily loss")
            rows.append(x)
        require(np.array_equal(np.isnan(rows[0]), np.isnan(rows[1])), "paired dates")
        result[period] = np.stack(rows, axis=1)
    return result


def draw_means(diffs: np.ndarray, days: int, draws: int, seed: int) -> np.ndarray:
    """Enumerate sampled calendar indices directly. Count repeated dates within each draw."""
    n, k = diffs.shape
    rng = np.random.default_rng(seed)
    scored = np.isfinite(diffs[:, 0])
    require(np.all(scored[:, None] == np.isfinite(diffs)), "unpaired contrasts")
    result = np.empty((draws, k))
    values = np.nan_to_num(diffs)
    for pos in range(0, draws, 256):
        batch = result[pos : pos + 256]
        m = len(batch)
        starts = rng.integers(n, size=(m, (n + days - 1) // days))
        ix = (starts[:, :, None] + np.arange(days)).reshape(m, -1)[:, :n] % n
        bins = (ix + n * np.arange(m)[:, None]).ravel()
        weights = np.bincount(bins, minlength=m * n).reshape(m, n)
        total = weights[:, scored].sum(axis=1)
        require((total > 0).all(), "empty date draw")
        batch[:] = np.einsum("ij,jk->ik", weights, values) / total[:, None]
    return result


def holm(probabilities: list[float]) -> list[float]:
    # Each threshold multiplies a p-value by the number of hypotheses still at risk.
    return [
        min(1.0, max(q * sum(r >= q for r in probabilities) for q in probabilities if q <= p))
        for p in probabilities
    ]


def audit_daily(
    daily: dict[str, np.ndarray], summary: dict, *, refit: Comparisons | None = None
) -> list[dict]:
    check = (refit or Comparisons()).check
    atol = 1e-10 if refit else 1e-11
    report = []
    for period, scores in daily.items():
        entry = summary["periods"][period]
        require((entry["start"], entry["end_exclusive"]) == PERIODS[period], period)
        missing = np.isnan(scores[:, 0, 0])
        omissions = np.asarray(dates(period))[missing].tolist()
        require(entry["excluded"] == omissions and entry["days"] == (~missing).sum(), f"{period} days")
        loss = scores[~missing].mean(axis=0)
        differences = (scores[:, :, :-1] - scores[:, :, -1:]).reshape(len(scores), -1)
        mean = differences[~missing].mean(axis=0)
        comparisons = []
        for i, h in enumerate(HORIZONS):
            panel = entry["panels"][str(h)]
            require(panel["n"] == entry["days"] * 24 * len(SYMBOLS), f"{period} sample")
            check("loss", [panel["means"][m] for m in MODELS], loss[i], f"{period} {h}h loss", atol=atol)
            require(set(panel["contrasts"]) == set(MODELS[:-1]), f"{period} contrast set")
            for j, model in enumerate(MODELS[:-1]):
                label = f"{period} {h}h {model}"
                c = panel["contrasts"][model]
                delta = mean[len(comparisons)]
                check("delta", [panel["deltas"][model], c["delta"]], [delta, delta], label, atol=atol)
                check(
                    "gain_percent", c["pct"], 100 * delta / loss[i, j], label, atol=1e-8 if refit else 1e-11
                )
                require([b["days"] for b in c["blocks"]] == list(BLOCKS), label)
                if period != "primary" or model not in {"jump", "controls"}:
                    require(c["adjusted_p"] is None, f"{label} family")
                comparisons.append((label, h, model, c))

        for b, days in enumerate(BLOCKS):
            sampled = draw_means(differences, days, DRAWS, 197407)
            bias = sampled - mean
            p = (1 + (abs(bias) >= abs(mean)).sum(axis=0)) / (DRAWS + 1)
            lo, hi = np.quantile(2 * mean - sampled, [0.025, 0.975], axis=0)
            se = sampled.std(axis=0, ddof=1)
            for j, (label, h, model, c) in enumerate(comparisons):
                for stats in [c, c["blocks"][b]] if days == 14 else [c["blocks"][b]]:
                    check("bootstrap_p", stats["p"], p[j], f"{label} p ({days} days)", atol=0, rtol=0)
                    check(
                        "bootstrap_bounds_se",
                        [stats["lo"], stats["hi"], stats["se"]],
                        [lo[j], hi[j], se[j]],
                        label,
                        atol=atol,
                    )
                if days == 14 and period == "primary" and model in {"jump", "controls"}:
                    report.append(
                        {
                            "horizon": h,
                            "comparator": model,
                            "delta": mean[j],
                            "p": p[j],
                            "lo": lo[j],
                            "hi": hi[j],
                        }
                    )
    for item, adj in zip(report, holm([r["p"] for r in report]), strict=True):
        c = summary["periods"]["primary"]["panels"][str(item["horizon"])]["contrasts"][item["comparator"]]
        check("holm_p", c["adjusted_p"], adj, f"{item['comparator']} Holm", atol=0, rtol=0)
        item["adjusted_p"] = adj
    return report


# The public test above needs no market data. The remainder starts from raw ZIPs.
T0 = pd.Timestamp("2022-01-01", tz="UTC")
T1 = pd.Timestamp("2026-12-01", tz="UTC")
TEST = pd.Timestamp("2023-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
FIRST = TEST - 1448 * HOUR
PROB_COLS = tuple(f"q{round(100 * q):02}" for q in PROBS)
RATIOS = (*MODELS, "unconditional")
ALPHA = 0.01


def read_month(path: Path, digest: str, month: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode just the fields needed for the replication. Keep integer subsecond clocks."""
    dt = [("start", "i8"), ("price", "f8"), ("end", "i8"), ("volume", "f8"), ("count", "i8"), ("buy", "f8")]
    with zipfile.ZipFile(io.BytesIO(checked_bytes(path, digest))) as z:
        name = path.with_suffix(".csv").name
        require(z.namelist() == [name] and z.getinfo(name).file_size <= 32 << 20, path.name)
        with z.open(name) as src:
            data = np.loadtxt(src, delimiter=",", dtype=dt, usecols=(0, 4, 6, 7, 8, 10), ndmin=1)
    units = 1_000_000 if month.year >= 2025 else 1000
    start, end = data["start"], data["end"]
    a, b = int(month.timestamp()), int((month + pd.offsets.MonthBegin()).timestamp())
    minute, remainder = np.divmod(start, units * 60)
    require(
        len(start)
        and not remainder.any()
        and (np.diff(minute) > 0).all()
        and start[0] >= a * units
        and start[-1] < b * units,
        f"{path.name} clock",
    )
    # A single truncated bar per asset precedes the 24 March 2023 interruption.
    bad = (end - start) != 60 * units - 1
    outage = int(pd.Timestamp("2023-03-24T12:39:00Z").timestamp()) * units
    require(
        ((start[bad] == outage) & (end[bad] >= outage) & (end[bad] < outage + units * 60 - 1)).all(),
        "unexpected end time",
    )
    bars = np.column_stack([data[k] for k in ("price", "volume", "buy", "count")])[~bad]
    price, value, buy, count = bars.T
    require(
        np.isfinite(bars).all()
        and (price > 0).all()
        and (buy >= 0).all()
        and (value >= buy).all()
        and (count >= 0).all()
        and np.array_equal(count == 0, value == 0),
        "minute data",
    )
    return minute[~bad], bars, int(bad.sum())


def impulses(r: np.ndarray, value: np.ndarray, buy: np.ndarray) -> np.ndarray:
    """Evaluate only shock locations and their 27-minute placebo counterparts."""
    rv = np.einsum("ij,ij->i", r, r)
    rows, cols = np.nonzero(r[:, :55] ** 2 > rv[:, None] / 15)
    size = r[rows, cols]
    w = size**2 / rv[rows]
    pressure = np.zeros(len(w))
    charged = value[rows, cols] > 0
    x, y = rows[charged], cols[charged]
    v = value[x, y]
    flow = (2 * buy[x, y] - v) / v
    ratio = np.sqrt(rv[x] * 60) * v / value.sum(axis=1)[x]
    pressure[charged] = np.maximum(0, r[x, y] * flow) / (abs(r[x, y]) + ratio)

    def response(at):
        move = r[rows, at]
        drift = r[rows[:, None], at[:, None] + np.arange(1, 6)].sum(axis=1)
        return np.clip(np.divide(-drift, move, out=np.zeros_like(move), where=move != 0), 0, 1)

    undo = response(cols)
    placebo = response((cols - 27) % 55)
    z = (w, w * pressure, w * undo, w * pressure * placebo, w * pressure * undo)
    return np.column_stack([np.bincount(rows, weights=s, minlength=len(r)) for s in z])


def mean_window(x: np.ndarray, width: int) -> np.ndarray:
    """Right-aligned complete window. A missing slot invalidates the full window."""
    view = np.lib.stride_tricks.sliding_window_view(x, width)
    return np.pad(view.mean(axis=1), (width - 1, 0), constant_values=np.nan)


def future(v: np.ndarray, h: int) -> np.ndarray:
    # The first observation after the cutoff is the embargo. Start from the second.
    rows = np.lib.stride_tricks.sliding_window_view(v[2:], h)
    y = np.full(len(v), np.nan)
    y[: len(rows)] = np.maximum(1e-8, rows.mean(axis=1) * 8760)
    return y


def raw_hours(cache: Path, manifest: dict, symbol: str, quality: dict, errors: Comparisons):
    n = int((T1 - T0) // HOUR)
    all_rows = np.full((60 * n, 4), np.nan)
    short = 0
    for month in pd.date_range(T0, T1, freq="MS", inclusive="left"):
        name = f"{symbol}-1m-{month:%Y-%m}.zip"
        minute, bars, removed = read_month(cache / name, manifest[name], month)
        all_rows[minute - int(T0.timestamp()) // 60] = bars
        short += removed
    price, volume, buy, count = all_rows.T
    missing = np.isnan(price)
    by_day = missing.reshape(-1, 1440).sum(axis=1)
    ms = {(T0 + pd.Timedelta(days=i)).strftime("%Y-%m-%d"): int(v) for i, v in enumerate(by_day) if v}
    r = np.log(price / np.r_[np.nan, price[:-1]]).reshape(n, 60)
    last = price[4::5]
    r5 = np.log(last / np.r_[np.nan, last[:-1]]).reshape(n, 12)
    valid = np.isfinite(r).all(axis=1)
    require(
        {k: v for k, v in quality.items() if k != "max_abs_return_bp"}
        == {
            "minutes": int((~missing).sum()),
            "hours": n,
            "missing_minutes": int(missing.sum()),
            "short_minutes": short,
            "zero_trades": int((count == 0).sum()),
            "trades": int(np.nansum(count)),
            "flat_returns": int((r == 0).sum()),
            "valid_hours": int(valid.sum()),
            "missing_by_day": ms,
        },
        f"{symbol} archive quality",
    )
    errors.check(
        "max_return_bp", np.nanmax(abs(r)) * 10_000, quality["max_abs_return_bp"], f"{symbol} maximum return"
    )
    rv, rv5 = (r * r).sum(axis=1), (r5 * r5).sum(axis=1)
    rv5[~valid] = np.nan
    values = volume.reshape(n, 60)
    buys = buy.reshape(n, 60)
    cash = values.sum(axis=1)
    cash[~valid] = np.nan
    signed_flow = abs(2 * buys.sum(axis=1) - cash)
    bv = abs(r[:, :-1] * r[:, 1:]).sum(axis=1) * (30 * np.pi / 59)
    down = np.square(r.clip(max=0)).sum(axis=1)
    shock = impulses(r, values, buys)
    logv = [np.log(mean_window(np.maximum(1e-8, rv * 8760), w)) for w in (1, 6, 24, 168)]
    cutoff = pd.date_range(T0, T1, freq="h", inclusive="right")
    start = cutoff + HOUR
    q, d = start.hour * (np.pi / 12), start.dayofweek * (2 * np.pi / 7)

    def divide(a, b):
        return np.divide(a, b, out=np.zeros(len(a)), where=b != 0)

    x = np.column_stack(
        [
            *logv,
            np.sin(q),
            np.cos(q),
            np.sin(d),
            np.cos(d),
            np.maximum(0, rv - bv) / np.maximum(1e-8 / 8760, rv),
            divide(down, rv),
            divide(r.sum(axis=1), np.sqrt(rv)),
            np.log(np.maximum(cash, 1) / np.maximum(1, mean_window(cash, 24))),
            divide(signed_flow, cash),
            shock,
        ]
    )
    return cutoff, rv, rv5, x


def ranked(values, window: int, minimum: int, probabilities: tuple) -> np.ndarray:
    """A sorted Python list over elapsed slots, with explicit linear interpolation."""
    ordered: list[float] = []
    result = np.full((len(values), len(probabilities)), np.nan)
    interpolants = {}
    for i, incoming in enumerate(values.tolist()):
        if i >= window:
            old = values[i - window]
            if np.isfinite(old):
                ordered.pop(bisect_left(ordered, old))
        if np.isfinite(incoming):
            insort(ordered, incoming)
        n = len(ordered)
        if n < minimum:
            continue
        if n not in interpolants:
            z = [(n - 1) * p for p in probabilities]
            interpolants[n] = [(int(k), min(int(k) + 1, n - 1), k - int(k)) for k in z]
        result[i] = [ordered[a] + w * (ordered[b] - ordered[a]) for a, b, w in interpolants[n]]
    return result


def calibrate(y: np.ndarray, point: np.ndarray, h: int, window=1440, minimum=960) -> np.ndarray:
    slots = np.full_like(y, np.nan, dtype=float)
    slots[h + 1 :] = y[: -h - 1] / point[: -h - 1]
    return np.sqrt(ranked(slots, window, minimum, PROBS) * point[:, None])


def certify(x: np.ndarray, y: np.ndarray, fit: dict, label: str, errors: Comparisons | None = None):
    """Certify the supplied coefficients, returning slopes in the original feature units."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-12] = 1.0
    check = (errors or Comparisons()).check
    check("training_center", fit["center"], mu, f"{label} center")
    check("training_scale", fit["scale"], sd, f"{label} scale")
    b = np.asarray(fit["slopes"])
    require(b.shape == mu.shape and np.isfinite(b).all(), f"{label} slopes")
    z = (x - mu) / sd
    err = 1 - y / np.exp(fit["intercept"] + z @ b)
    g = np.r_[err.mean(), z.T @ err / len(y) + ALPHA * b]
    norm = float(abs(g).max())
    require(0 <= fit["gradient"] < 1e-9, f"{label} stored gradient")
    check("stored_gradient", norm, 0, f"{label} QLIKE score equations", atol=1.01e-9, rtol=0)
    check("gradient_difference", norm, fit["gradient"], f"{label} recorded gradient", atol=1e-11, rtol=0)
    return fit["intercept"] - mu @ (b / sd), b / sd, norm


def profile_fit(x: np.ndarray, y: np.ndarray, errors: Comparisons | None = None):
    """Refit slopes independently after solving the intercept equation analytically.

    Profiling leaves log(mean(y exp(-Zb))) + mean(Zb) + .005 b'b.
    Its Hessian is the tilted covariance plus .01 I and is positive definite.
    """
    mu = x.mean(axis=0)
    sd = np.sqrt(((x - mu) ** 2).mean(axis=0))
    sd[sd < 1e-12] = 1.0
    z = (x - mu) / sd
    avg, b = z.mean(axis=0), np.zeros(z.shape[1])
    penalty = ALPHA * np.eye(len(b))
    for _ in range(50):
        weighted = y * np.exp(-(z @ b))
        w = weighted / weighted.sum()
        zbar = w @ z
        grad = avg - zbar + ALPHA * b
        if abs(grad).max() < 1e-12:
            if errors is not None:
                errors.check("profile_gradient", abs(grad).max(), 0, "profile score", atol=1e-12, rtol=0)
            return np.log(weighted.mean()) - mu @ (b / sd), b / sd
        delta = z - zbar
        hess = delta.T @ (delta * w[:, None]) + penalty
        move = -np.linalg.solve(hess, grad)
        change = z @ move
        # Compare profile values with stable arithmetic as the step shrinks.
        for _ in range(50):
            with np.errstate(over="ignore"):
                diff = np.log1p(w @ np.expm1(-change)) + change.mean() + ALPHA * ((b + 0.5 * move) @ move)
            if diff <= 1e-4 * (grad @ move):
                b += move
                break
            move *= 0.5
            change *= 0.5
        else:
            raise ValueError("Profile fit line search failed")
    raise ValueError("Profile fit did not converge")


def replay(
    cutoff: pd.DatetimeIndex,
    x: np.ndarray,
    y: np.ndarray,
    h: int,
    name: str,
    ledger: list[dict] | None = None,
    forecasts: pd.DataFrame | None = None,
    errors: Comparisons | None = None,
) -> tuple[np.ndarray, dict]:
    """Re-estimate all five regressions and the baseline from the raw design alone."""
    errors = errors or Comparisons()
    fit_cols = {
        "har": slice(8),
        "jump": slice(11),
        "controls": slice(16),
        "rotated": slice(17),
        "reversal": [*range(16), 17],
    }
    clocks = cutoff[cutoff >= FIRST]
    ref = TEST + ((clocks - TEST) // (168 * HOUR)) * (168 * HOUR)
    times = ref.unique()
    mature = cutoff + (h + 1) * HOUR
    valid = np.isfinite(x).all(axis=1)
    point = np.full((len(clocks), len(MODELS)), np.nan)
    stats = {"fits": len(times) * len(fit_cols)}
    if forecasts is not None:
        require(forecasts.index.equals(clocks), f"{name} time grid")
        require(pd.DatetimeIndex(forecasts.fit).equals(ref), f"{name} fit calendar")
        require(len(ledger) == len(times), f"{name} fit count")
        certified = np.full_like(point, np.nan)
        stats.update(max_score_norm=0.0, max_refit_log_error=0.0)
    for idx, t in enumerate(times):
        train = np.flatnonzero(valid & np.isfinite(y) & (mature > t - 4320 * HOUR) & (mature <= t))
        label = f"{name} {t}"
        require(len(train) >= 2880, f"{label} training count")
        use = np.flatnonzero((ref == t) & valid[-len(ref) :])
        emit = use + (len(cutoff) - len(clocks))
        point[use, 0] = np.exp(x[emit, 2])
        if forecasts is not None:
            rec = ledger[idx]
            metadata = {
                "cutoff": t.isoformat(),
                "horizon": h,
                "count": len(train),
                "first_origin": cutoff[train[0]].isoformat(),
                "latest_origin": cutoff[train[-1]].isoformat(),
                "latest_label": mature[train[-1]].isoformat(),
            }
            require({k: v for k, v in rec.items() if k != "models"} == metadata, f"{label} training clock")
            require(set(rec["models"]) == set(fit_cols), f"{label} models")
            certified[use, 0] = point[use, 0]
        for col, (model, columns) in enumerate(fit_cols.items(), start=1):
            data, target = x[train][:, columns], y[train]
            a, b = profile_fit(data, target, errors)
            predicted = a + x[emit][:, columns] @ b
            point[use, col] = np.exp(predicted)
            if forecasts is not None:
                proposal = rec["models"][model]
                require(
                    type(proposal["iterations"]) is int and 0 <= proposal["iterations"] < 60,
                    f"{label} solver steps",
                )
                aa, bb, gradient = certify(data, target, proposal, f"{label} {model}", errors)
                proposed = aa + x[emit][:, columns] @ bb
                error = float(abs(proposed - predicted).max(initial=0))
                errors.check(
                    "refit_log_variance", proposed, predicted, f"{label} {model} refit", atol=1e-7, rtol=0
                )
                stats["max_score_norm"] = max(stats["max_score_norm"], gradient)
                stats["max_refit_log_error"] = max(stats["max_refit_log_error"], error)
                certified[use, col] = np.exp(proposed)
    if forecasts is not None:
        errors.check("certified_forecasts", forecasts[list(MODELS)], certified, f"{name} point forecasts")
    return point, stats


def reconstruct(
    directory: Path | None, name: str, h: int, cutoff, x, v, v5, errors: Comparisons | None = None
):
    errors = errors or Comparisons()
    labels = [k + "_" + q for k in RATIOS for q in PROB_COLS]
    panel, fitted = None, None
    if directory is not None:
        panel = pd.read_parquet(directory / f"{name}.parquet")
        fitted = json.loads((directory / f"{name}.json").read_bytes())
        require(list(panel) == [*MODELS, "fit", "y", "y5", "state", *labels], f"{name} fields")
    target = future(v, h)
    point, stats = replay(cutoff, x, target, h, name, fitted, panel, errors)
    n = len(point)
    y = target[-n:]
    y5 = future(v5, h)[-n:]
    past = x[:, 2]
    threshold = ranked(np.r_[np.nan, past[:-1]], 720, 480, (0.75,))[:, 0]
    state = np.where(past > threshold, "high", "ordinary").astype(object)
    state[np.isnan(past) | np.isnan(threshold)] = "unknown"
    qq = np.empty((n, len(RATIOS), len(PROBS)))
    for i, k in enumerate(RATIOS):
        scale = np.ones(n) if k == "unconditional" else point[:, i]
        qq[:, i, :] = calibrate(y, scale, h)
    if panel is not None:
        errors.check("target", panel.y, y, f"{name} target")
        errors.check("target_5m", panel.y5, y5, f"{name} target 5m")
        require(np.array_equal(panel.state, state[-n:]), f"{name} state")
        for k in RATIOS:
            scale = np.ones(n) if k == "unconditional" else panel[k].to_numpy()
            expected = calibrate(y, scale, h)
            values = panel[[k + "_" + q for q in PROB_COLS]]
            errors.check("certified_quantiles", values, expected, f"{name} {k} quantiles")
        errors.check(
            "refit_quantiles", panel[labels], qq.reshape(n, -1), f"{name} independent quantiles", rtol=1e-7
        )
    # Irrespective of optional panel checks, proceed with the independent estimates.
    frame = pd.DataFrame(
        np.column_stack((point, y, y5, qq.reshape(n, -1))),
        columns=[*MODELS, "y", "y5", *labels],
        index=cutoff[-n:] + HOUR,
    )
    frame["state"] = state[-n:]
    stats["origin_rows"] = n
    stats["forecasts"] = int(np.isfinite(point).sum())
    stats["quantiles"] = int(np.isfinite(qq).sum())
    return frame, stats


def check_distribution(frame: pd.DataFrame, report: dict, label: str, errors: Comparisons):
    y = np.sqrt(frame.y.to_numpy()) * 100
    for k in RATIOS:
        info = report[k]
        q = frame[[k + "_" + key for key in PROB_COLS]].to_numpy() * 100
        diff = y[:, None] - q
        loss = np.maximum(diff * PROBS, diff * (np.asarray(PROBS) - 1))
        errors.check(
            "pinball_pp",
            [info["pinball"][key] for key in PROB_COLS],
            loss.mean(axis=0),
            f"{label} {k} pinball",
        )
        errors.check("pinball_pp", info["pinball_pp"], loss.mean(), f"{label} {k} pinball mean")
        errors.check(
            "quantile_hits",
            [info["hit"][key] for key in PROB_COLS],
            (diff <= 0).mean(axis=0),
            f"{label} {k} hit",
            rtol=0,
            atol=0,
        )
        for i, band in enumerate(("90", "80", "50")):
            observed = info["coverage"][band]
            a, b = q[:, i], q[:, -i - 1]
            key = f"{label} {k} {band} interval"
            errors.check("coverage", observed["rate"], ((y >= a) & (y <= b)).mean(), key, atol=0, rtol=0)
            errors.check("width_pp", observed["width_pp"], (b - a).mean(), key)


def loss_frame(p: pd.DataFrame, outcome: str) -> pd.DataFrame:
    d = np.log(p[outcome].to_numpy()[:, None]) - np.log(p[list(MODELS)].to_numpy())
    return pd.DataFrame(np.expm1(d) - d, columns=MODELS, index=p.index)


def check_points(x: pd.DataFrame, report: dict, label: str, errors: Comparisons):
    require(report["n"] == len(x), f"{label} count")
    m = x.mean().to_numpy()
    errors.check("group_loss", [report["means"][k] for k in MODELS], m, f"{label} QLIKE")
    # Absolute tolerance dominates for small within-group contrasts. The two
    # optimizers use 1e-9 and 1e-12 first-order tolerances respectively.
    errors.check(
        "group_delta",
        [report["deltas"][k] for k in MODELS[:-1]],
        m[:-1] - m[-1],
        f"{label} differences",
        atol=1e-10,
    )


def match_public(frames, daily, summary, errors: Comparisons) -> dict:
    observations = 0
    replicated = {k: np.full_like(v, np.nan) for k, v in daily.items()}
    for period, (left, right) in PERIODS.items():
        starts = pd.date_range(left, right, freq="h", inclusive="left", tz="UTC")
        complete = np.ones(len(starts), dtype=bool)
        blocks = {h: [] for h in HORIZONS}
        for (asset, h), frame in frames.items():
            rows = frame.loc[starts]
            complete &= rows.notna().all(axis=1).to_numpy()
            if h > 1:
                complete[-(h - 1) :] = False
            blocks[h].append(rows.assign(asset=asset))
        use = complete.reshape(-1, 24).all(axis=1)
        for i, h in enumerate(HORIZONS):
            p = pd.concat([asset.loc[use.repeat(24)] for asset in blocks[h]])
            report = summary["periods"][period]["panels"][str(h)]
            label = f"{period} {h}h"
            observations += len(p)
            loss = loss_frame(p, "y")
            per_date = loss.groupby(loss.index.normalize()).mean().reindex(starts[::24])
            replicated[period][:, i, :] = per_date.to_numpy()
            errors.check("daily_loss", per_date, daily[period][:, i, :], f"{label} daily loss", atol=1e-8)
            check_points(loss, report, label, errors)
            check_points(loss_frame(p, "y5"), report["five_minute"], label + " 5m", errors)
            actual = p.y.to_numpy()[:, None]
            predicted = p[list(MODELS)].to_numpy()
            errors.check(
                "mae_pp",
                [report["mae_pp"][k] for k in MODELS],
                100 * abs(np.sqrt(actual) - np.sqrt(predicted)).mean(axis=0),
                f"{label} MAE",
            )
            errors.check(
                "variance_ratio",
                [report["variance_ratio"][k] for k in MODELS],
                actual.mean() / predicted.mean(axis=0),
                f"{label} variance ratio",
            )
            check_distribution(p, report["distributions"], label, errors)
            for group, values in (
                ("markets", p.asset),
                ("years", p.index.year),
                ("offsets", p.index.hour % h),
                ("states", p.state),
            ):
                values = np.asarray(values).astype(str)
                keys = set(values)
                require(keys == set(report[group]), f"{label} {group} labels")
                for key in keys:
                    mask = values == key
                    check_points(loss.loc[mask], report[group][key], f"{label} {key}", errors)
                    if group == "states":
                        check_distribution(p.loc[mask], report["by_state"][key], f"{label} {key}", errors)
                    if group in {"markets", "years"} and len(keys) > 1:
                        check_points(
                            loss.loc[~mask],
                            report["exclude_" + group[:-1]][key],
                            f"{label} omit {key}",
                            errors,
                        )
    return {
        "balanced_cases": observations,
        "max_daily_loss_gap": errors.metrics["daily_loss"]["max_abs"],
        "primary": audit_daily(replicated, summary, refit=errors),
    }


def audit_full(cache: Path, panel: Path | None, manifest: dict, daily: dict, summary: dict) -> dict:
    frames, diagnostics = {}, {}
    errors = Comparisons()
    for asset in SYMBOLS:
        cutoff, rv, rv5, x = raw_hours(cache, manifest, asset, summary["data"][asset], errors)
        for h in HORIZONS:
            key = f"{asset}-{h}"
            frames[asset, h], diagnostics[key] = reconstruct(panel, key, h, cutoff, x, rv, rv5, errors)
    return {
        "archives": len(manifest),
        "checked_panel": panel is not None,
        **match_public(frames, daily, summary, errors),
        "comparisons": errors.metrics,
        **{
            k: sum(item[k] for item in diagnostics.values())
            for k in ("fits", "origin_rows", "forecasts", "quantiles")
        },
        "models": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence", type=Path, default=EVIDENCE, help="directory containing daily.csv.gz and summary.json"
    )
    parser.add_argument(
        "--panel", type=Path, help="private directory of forecast Parquet files and JSON fits"
    )
    parser.add_argument("--cache", type=Path, help="private directory containing original monthly ZIP files")
    args = parser.parse_args()
    if args.panel and not args.cache:
        parser.error("--panel requires --cache")
    checked_bytes(STUDY / "design.json", DESIGN)
    manifest = json.loads(checked_bytes(STUDY / "minutes.json", MINUTES))
    summary = json.loads((args.evidence / "summary.json").read_bytes())
    require(
        summary["study"] == "flow-reversal-v1"
        and summary["design"] == DESIGN
        and summary["minute_manifest"] == MINUTES,
        "frozen study",
    )
    data = pd.read_csv(
        args.evidence / "daily.csv.gz", float_precision="round_trip", keep_default_na=False, na_values=[""]
    )
    daily = calendars(data)
    output = {
        "runtime": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "sha256": {
            "audit": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "design": DESIGN,
            "minutes": MINUTES,
            **{
                name: hashlib.sha256((args.evidence / name).read_bytes()).hexdigest()
                for name in ("daily.csv.gz", "summary.json")
            },
        },
        "daily_rows": len(data),
        "draws_per_block": DRAWS,
        "primary": audit_daily(daily, summary),
    }
    if args.cache:
        output["raw"] = audit_full(args.cache, args.panel, manifest, daily, summary)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
