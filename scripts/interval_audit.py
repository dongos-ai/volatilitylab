"""Post hoc interval comparison. Offline by default. --panel rebuilds the sufficient statistics."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1] / "research" / "intraday"
FOLDER = STUDY / "intervals"
BASE = STUDY / "evidence"
DESIGN = "ea2f06bf98348bab492710d17944d438fe5d279b01dede0bac19fc004fa52007"
MODELS = ("reversal", "har", "unconditional", "matched")
INDEX = ["period", "horizon", "date", "state"]
STATES = ("high", "ordinary")
TOTALS = ("covered", "width", "below", "above", "pin10", "pin90")
COLUMNS = ["n", "extra_cases", "max_extra", *(f"{k}_{v}" for k in MODELS for v in TOTALS)]
DRAWS, BLOCK, SEED = 9999, 14, 197407


def check(ok, message):
    if not ok:
        raise ValueError(f"interval audit failed for {message}")


def close(x, y, message):
    check(np.shape(x) == np.shape(y) and np.allclose(x, y, rtol=1e-10, atol=1e-9, equal_nan=True), message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    check(digest(STUDY / "design.json") == DESIGN, "design")
    for name in ("summary.json", "daily.csv.gz"):
        check(f"{digest(BASE / name)}  {name}" in (BASE / "SHA256SUMS").read_text().splitlines(), name)
    summary = json.loads((BASE / "summary.json").read_bytes())
    cal = pd.read_csv(BASE / "daily.csv.gz", usecols=INDEX[:3] + ["included"])
    check(
        cal.included.dtype == bool
        and set(cal.horizon) == {1, 6}
        and set(cal.period) == set(summary["periods"]) == {"primary", "transport"},
        "date mask",
    )
    for name, period in summary["periods"].items():
        dates = pd.date_range(period["start"], period["end_exclusive"], inclusive="left")
        for h in (1, 6):
            d = cal[(cal.period == name) & (cal.horizon == h)]
            check(d.date.tolist() == dates.strftime("%Y-%m-%d").tolist(), "calendar")
            check(d.date[~d.included].tolist() == period["excluded"], "excluded dates")
    return summary["periods"], cal


def daily_index(cal):
    frame = cal.loc[cal.index.repeat(2), INDEX[:3]].assign(state=np.tile(STATES, len(cal)))
    return pd.MultiIndex.from_frame(frame)


def metrics(y, low, high):
    """Annualised volatility percentage points. The interval is closed at both ends."""
    check(np.isfinite([y, low, high]).all() and np.all((low > 0) & (low <= high)), "interval endpoints")
    parts = {
        "covered": ((low <= y) & (y <= high)).astype(int),
        "width": high - low,
        "below": 10 * np.maximum(low - y, 0),
        "above": 10 * np.maximum(y - high, 0),
        "pin10": (0.1 - (y < low)) * (y - low),
        "pin90": (0.9 - (y < high)) * (y - high),
    }
    close(
        parts["width"] + parts["below"] + parts["above"],
        10 * (parts["pin10"] + parts["pin90"]),
        "endpoint identity",
    )
    return parts


def bands(frame, h):
    """Roll over elapsed UTC hours. Gaps stay in their original slots."""
    y = frame.y
    check(
        h in (1, 6)
        and frame.index.equals(pd.date_range(frame.index[0], frame.index[-1], freq="h", tz="UTC")),
        "cutoff grid",
    )
    values = frame[["y", "reversal", "har"]].to_numpy()
    check(not (np.isinf(values) | (values <= 0)).any(), "variance domain")
    check(frame.reversal.notna().equals(frame.har.notna()), "different forecast availability")
    result = {}
    counts = {}
    for name in MODELS:
        if name in ("reversal", "har"):
            past, scale = y / frame[name], frame[name]
        else:
            past = y if name == "unconditional" else y.where(frame.reversal.notna())
            scale = 1
        window = past.shift(h + 1).rolling(1440, min_periods=960)
        counts[name] = window.count()
        bounds = [np.sqrt(window.quantile(q) * scale) for q in (0.1, 0.9)]
        if name != "matched":
            for tag, estimate in zip(("q10", "q90"), bounds, strict=True):
                close(estimate, frame[f"{name}_{tag}"], name + " saved quantile")
        result[name] = bounds
    check(counts["matched"].equals(counts["reversal"]), "calibration support")
    return result, counts["unconditional"] - counts["matched"]


def rebuild(panel: Path, cal):
    manifest = json.loads((panel.parent / "manifest.json").read_bytes())
    check(
        manifest["protocol"] == DESIGN and manifest["source"] == digest(STUDY / "minutes.json"),
        "panel design",
    )
    data = []
    cols = ["y", "reversal", "har", "state", *(m + q for m in MODELS[:3] for q in ("_q10", "_q90"))]
    for h in (1, 6):
        days = cal.loc[(cal.horizon == h) & cal.included]
        start = pd.to_datetime(days.date, utc=True).repeat(24)
        cutoff = pd.DatetimeIndex(start) + pd.to_timedelta(np.tile(np.arange(-1, 23), len(days)), unit="h")
        for asset in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
            file = panel / f"{asset}-{h}.parquet"
            check(digest(file) == manifest["files"][file.name], "panel checksum")
            p = pd.read_parquet(file, columns=cols)
            forecast, extra = bands(p, h)
            sample = p.loc[cutoff]
            y = 100 * np.sqrt(sample.y.to_numpy())
            count = extra.loc[cutoff].to_numpy()
            check(sample.state.isin(STATES).all() and np.all(count >= 0), "sample support")
            fields = {
                "period": days.period.repeat(24).to_numpy(),
                "date": days.date.repeat(24).to_numpy(),
                "horizon": h,
                "state": sample.state.to_numpy(),
                "n": 1,
                "extra_cases": (count > 0).astype(int),
                "max_extra": count.astype(int),
            }
            for m, bounds in forecast.items():
                parts = metrics(y, *(100 * x.loc[cutoff].to_numpy() for x in bounds))
                fields.update({m + "_" + key: v for key, v in parts.items()})
            data.append(pd.DataFrame(fields))
    grouped = (
        pd.concat(data)
        .groupby(INDEX)[COLUMNS]
        .agg({k: "max" if k == "max_extra" else "sum" for k in COLUMNS})
    )
    return grouped.reindex(daily_index(cal), fill_value=0)


def load_daily(path, cal):
    d = pd.read_csv(path, index_col=INDEX, float_precision="round_trip")
    check(list(d) == COLUMNS and d.index.equals(daily_index(cal)), "daily grid")
    check(np.isfinite(d.values).all() and (d.values >= 0).all(), "daily values")
    check(
        np.array_equal(d.n.to_numpy().reshape(-1, 2).sum(axis=1), cal.included * 96), "balanced case counts"
    )
    for name in ["n", "extra_cases", "max_extra", *(k + "_covered" for k in MODELS)]:
        check(d[name].dtype.kind in "iu", "integer counts")
    check(
        (d.extra_cases <= d.n).all()
        and (d.max_extra <= 480).all()
        and (d.extra_cases.eq(0) == d.max_extra.eq(0)).all(),
        "extra observations",
    )
    check((d[d.n == 0] == 0).all().all(), "empty state")
    same = d[d.extra_cases == 0]
    close(same.filter(regex="^matched_"), same.filter(regex="^unconditional_"), "equal history")
    for m in MODELS:
        x = d.filter(regex=f"^{m}_").set_axis(TOTALS, axis=1)
        check((x.covered <= d.n).all() and ((x.covered == d.n) == (x.below + x.above == 0)).all(), "hits")
        close(x.width + x.below + x.above, 10 * (x.pin10 + x.pin90), "daily endpoint identity")
    return d


def intervals(totals, draws=DRAWS, block=BLOCK):
    """Date × group × (case count, numerators). One common resampling path per draw."""
    n, groups, metrics_n = totals.shape
    check(1 <= block <= n and draws > 1 and np.isfinite(totals).all(), "resampling grid")
    rng = np.random.default_rng(SEED)
    means = totals.sum(axis=0)
    check((means[:, 0] > 0).all(), "empty group")
    observed = means[:, 1:] / means[:, :1]
    sample = np.empty((draws, groups, metrics_n - 1))
    for i in range(0, draws, 256):
        batch = sample[i : i + 256]
        starts = rng.integers(n, size=(len(batch), math.ceil(n / block)))
        dates = (starts[:, :, None] + np.arange(block)).reshape(len(batch), -1)[:, :n] % n
        bins = (dates + n * np.arange(len(batch))[:, None]).ravel()
        weights = np.bincount(bins, minlength=len(batch) * n).reshape(len(batch), n)
        pooled = (weights @ totals.reshape(n, -1)).reshape(len(batch), groups, metrics_n)
        check((pooled[:, :, 0] > 0).all(), "zero resampled group count")
        batch[:] = pooled[:, :, 1:] / pooled[:, :, :1]
    basic = 2 * observed - np.quantile(sample, [0.975, 0.025], axis=0)
    return observed, basic.transpose(1, 2, 0)


def group(d, panel, state):
    n = int(d.n.sum())
    if state == "all":
        reference, expected = panel["distributions"], panel["n"]
    else:
        reference, expected = panel["by_state"][state], panel["states"][state]["n"]
    check(n == expected and n > 0, "reported state counts")
    result = {
        "n": n,
        "extra_cases": int(d.extra_cases.sum()),
        "max_extra": int(d.max_extra.max()),
        "models": {},
    }
    cols = [d.n]
    scores = []
    for m in MODELS:
        x = d.filter(regex=f"^{m}_").set_axis(TOTALS, axis=1)
        sums = x.sum() / n
        if m != "matched":
            original = reference[m]
            band = original["coverage"]["80"]
            close(
                [sums.covered, sums.width, sums.pin10, sums.pin90],
                [band["rate"], band["width_pp"], original["pinball"]["q10"], original["pinball"]["q90"]],
                m + " published metrics",
            )
        cols.append(x.covered)
        scores.append(x.width + x.below + x.above)
        result["models"][m] = {
            "width_pp": float(sums.width),
            "below_pp": float(sums.below),
            "above_pp": float(sums.above),
            "score_pp": float(scores[-1].sum() / n),
        }
    cols.extend(x - scores[0] for x in scores[1:])
    return result, np.column_stack(cols)


def summarize(daily, original):
    output = {}
    for period, entry in original.items():
        output[period] = {}
        row_sets, numerators = [], []
        for h in (1, 6):
            output[period][str(h)] = {}
            data = daily.xs((period, h), level=("period", "horizon"))
            pooled = data.groupby("date").sum()
            pooled["max_extra"] = data.max_extra.groupby("date").max()
            for state in ("all", *STATES):
                d = pooled if state == "all" else data.xs(state, level="state")
                g, sums = group(d, entry["panels"][str(h)], state)
                output[period][str(h)][state] = g
                row_sets.append(g)
                numerators.append(sums)
        means, limits = intervals(np.stack(numerators, axis=1))
        for result, values, bounds in zip(row_sets, means, limits, strict=True):
            result["score_gaps"] = {}
            for i, m in enumerate(MODELS):
                result["models"][m].update(coverage=float(values[i]), coverage_ci=bounds[i].tolist())
            for i, m in enumerate(MODELS[1:], len(MODELS)):
                result["score_gaps"][m] = {"mean_pp": float(values[i]), "ci_pp": bounds[i].tolist()}
    return output


def encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def compare(actual, expected):
    if isinstance(expected, dict):
        check(type(actual) is dict and actual.keys() == expected.keys(), "summary fields")
        for k in expected:
            compare(actual[k], expected[k])
    elif isinstance(expected, (float, list)):
        check(type(actual) is type(expected), "summary type")
        close(actual, expected, "summary estimates")
    else:
        check(type(actual) is type(expected) and actual == expected, "summary metadata")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="Private panel subfolder of an intraday run")
    parser.add_argument("--out", type=Path, help="With --panel, write a separate new packet")
    args = parser.parse_args(argv)
    if args.out and (not args.panel or args.out.resolve().is_relative_to(STUDY)):
        parser.error("--out requires --panel and a new folder outside research/intraday")
    original, cal = sources()
    folder = args.out or FOLDER
    daily = folder / "daily.csv.gz"
    summary = folder / "summary.json"
    if args.panel:
        reconstructed = rebuild(args.panel, cal)
    if args.out:
        folder.mkdir(parents=True, exist_ok=False)
        raw = reconstructed.to_csv(float_format="%.15g", lineterminator="\n")
        daily.write_bytes(gzip.compress(raw.encode(), mtime=0))
    data = load_daily(daily, cal)
    if args.panel:
        close(data, reconstructed, "reconstructed daily totals")
    packet = {
        "format": 1,
        "post_hoc": True,
        "nominal": 0.8,
        "score_units": "annualised volatility percentage points",
        "bootstrap": {"days": BLOCK, "draws": DRAWS, "seed": SEED, "level": 0.95, "method": "basic"},
        "sha256": {
            "script": digest(Path(__file__)),
            "study_summary": digest(BASE / "summary.json"),
            "study_calendar": digest(BASE / "daily.csv.gz"),
            "design": DESIGN,
            "daily": digest(daily),
        },
        "periods": summarize(data, original),
    }
    if args.out:
        summary.write_bytes(encode(packet))
    raw = summary.read_bytes()
    recorded = json.loads(raw)
    check(raw == encode(recorded), "canonical encoding")
    compare(recorded, packet)
    label = "Panel reconstruction" if args.panel else "Offline reconciliation"
    print(f"{label} passed for {len(data):,} daily rows and {data.n.sum():,} cases.")
    for period, groups in recorded["periods"].items():
        for h, results in groups.items():
            gaps = results["all"]["score_gaps"]
            print(
                period, h + "h", "minus Reversal (pp)", *(f"{k} {v['mean_pp']:+.3f}" for k, v in gaps.items())
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
