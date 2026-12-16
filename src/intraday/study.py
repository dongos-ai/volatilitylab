"""Replicate a public packet in a fresh directory. Keep raw and per-origin tables private."""

from __future__ import annotations

import gzip
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import ASSETS, HORIZONS, MODELS, PLAN, ROOT, STUDY, digest, encode
from .diagnostics import coefficients, gain_identity, recheck, stale
from .evaluate import PERIODS, balanced, inference, losses_by_day, summarize
from .features import clock
from .sources import load_bars
from .walk import ANCHOR, build_table, warmup

REFERENCE = STUDY / "evidence"
CORE = ("summary.json", "daily.csv.gz", "economics.json")
PUBLIC = (*CORE, "controls.json", "tape.json", "native.json")


def git_version():
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        )
        clean = not subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "native", "scripts"], cwd=ROOT
        )
        return {"revision": rev.strip(), "clean": clean}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "clean": None}


def private(path: Path) -> Path:
    path = path.resolve()
    if path.is_relative_to(STUDY.resolve()):
        raise ValueError("keep private runs and raw inputs outside the published study")
    return path


def fit(cache: Path, out: Path, library: Path | None = None) -> Path:
    out = private(out)
    from threadpoolctl import threadpool_limits

    engine = None
    if library:
        from .native import Engine

        engine = Engine(library)
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=PLAN["study"] + "-", dir=out))
    print("Private run", folder, flush=True)
    panel = folder / "panel"
    panel.mkdir()
    with threadpool_limits(limits=1):
        for symbol in ASSETS:
            bars = load_bars(symbol, cache)
            table = clock(bars, **({"reducer": engine.reduce} if engine else {}))
            for h in HORIZONS:
                p, records = build_table(
                    table, h, warmup(ANCHOR), **({"grid": engine.quantile_grid} if engine else {})
                )
                prefix = panel / f"{symbol}-{h}"
                p.to_parquet(prefix.with_suffix(".parquet"), compression="zstd")
                prefix.with_suffix(".json").write_bytes(encode(records))
                print(f"{symbol} {h}h  {len(p):,} origins  {len(records)} refits", flush=True)
    info = {
        **git_version(),
        "study": PLAN["study"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "protocol": digest(STUDY / "design.json"),
        "source": digest(STUDY / "minutes.json"),
        "backend": "native" if library else "numpy",
        "library_sha256": digest(library) if library else None,
        "files": {f.name: digest(f) for f in sorted(panel.iterdir())},
    }
    (folder / "manifest.json").write_bytes(encode(info))
    return folder


def integrity(folder: Path) -> None:
    observed = json.loads((folder / "manifest.json").read_bytes())
    files = {f"{a}-{h}.{ext}" for a in ASSETS for h in HORIZONS for ext in ("json", "parquet")}
    if (
        observed["study"] != PLAN["study"]
        or observed["backend"] not in ("native", "numpy")
        or (observed["backend"] == "native") != (observed["library_sha256"] is not None)
        or files != {p.name for p in (folder / "panel").iterdir()}
        or any(p.is_symlink() for p in (folder / "panel").iterdir())
        or observed["protocol"] != digest(STUDY / "design.json")
        or observed["source"] != digest(STUDY / "minutes.json")
        or observed["files"] != {f: digest(folder / "panel" / f) for f in sorted(files)}
    ):
        raise ValueError("run ledger or design has changed")


def _quality(bars: pd.DataFrame, table: pd.DataFrame) -> dict:
    minute = bars.close
    ret = np.log(minute / minute.shift(1)).where(minute.index.to_series().diff() == pd.Timedelta(minutes=1))
    return {
        "minutes": len(bars),
        "trades": int(bars.trades.sum()),
        "hours": len(table),
        "missing_minutes": int(table.missing.sum()),
        "short_minutes": int(bars.attrs["quarantined"]),
        "zero_trades": int(table.zero.sum()),
        "flat_returns": int((ret == 0).sum()),
        "max_abs_return_bp": float(ret.abs().max() * 10000),
        "valid_hours": int(table.rv.notna().sum()),
        "missing_by_day": {
            str(d.date()): int(value)
            for d, value in table.missing.groupby((table.index - pd.Timedelta(minutes=1)).floor("D"))
            .sum()
            .items()
            if value
        },
    }


def report(panel: Path, cache: Path, public: Path) -> dict:
    from .economics import evaluate
    from .economics_audit import audit

    public = private(public)
    inputs = {}
    quality = {}
    frames = {}
    fits = {}
    for symbol in ASSETS:
        bars = load_bars(symbol, cache)
        hourly = clock(bars)
        quality[symbol] = _quality(bars, hourly)
        inputs[symbol] = bars[["open", "trades"]].copy()
        for h in HORIZONS:
            prefix = panel / f"{symbol}-{h}"
            p = pd.read_parquet(prefix.with_suffix(".parquet"))
            fitted = json.loads(prefix.with_suffix(".json").read_bytes())
            fits[symbol, h] = fitted
            frames[symbol, h] = p.join(stale(hourly, p, fitted))
    result = {
        "study": PLAN["study"],
        "design": digest(STUDY / "design.json"),
        "minute_manifest": digest(STUDY / "minutes.json"),
        "data": quality,
        "periods": {},
    }
    paths = []
    for period, (left, right) in PERIODS.items():
        start, end = pd.Timestamp(left, tz="UTC"), pd.Timestamp(right, tz="UTC")
        groups, cal = balanced(frames, start, end)
        daily = losses_by_day(groups, cal)
        contrasts = inference(daily, primary=period == "primary")
        paths.append(daily.assign(period=period))
        panels = {}
        for h, p in groups.items():
            stats = summarize(p, h)
            stats["contrasts"] = contrasts[h]
            stats["stale"] = recheck(p)
            stats["coefficients"] = coefficients(fits, ASSETS, h, start, end)
            stats["decomposition"] = {
                k: gain_identity(p.y.to_numpy(), p[k].to_numpy(), p.reversal.to_numpy())
                for k in PLAN["primary"]
            }
            panels[str(h)] = stats
        result["periods"][period] = {
            "start": left,
            "end_exclusive": right,
            "days": int(cal.sum()),
            "excluded": [str(d.date()) for d in cal.index[~cal]],
            "panels": panels,
        }
    paths = pd.concat(paths, ignore_index=True)[["period", "date", "included", "horizon", *MODELS]]
    raw = paths.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.17g", lineterminator="\n")
    hourly_signals = {k: frames[k, 1] for k in ASSETS}
    economic = evaluate(inputs, hourly_signals)
    audit(inputs, hourly_signals, economic)
    public.mkdir(parents=True, exist_ok=False)
    (public / "summary.json").write_bytes(encode(result))
    (public / "daily.csv.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))
    (public / "economics.json").write_bytes(encode(economic))
    return result


def headline(data: dict) -> str:
    lines = [
        "Positive gain means lower reversal loss. Holm covers the first four comparisons.",
        "Period      Hours    N        Reference        Gain        QLIKE difference [95% interval]     Holm p",
    ]
    for period, chunk in data["periods"].items():
        for h, p in chunk["panels"].items():
            for k in PLAN["primary"]:
                c = p["contrasts"][k]
                adjusted = "  —" if c["adjusted_p"] is None else f"{c['adjusted_p']:.4f}"
                lines.append(
                    f"{period:11} {h:>3} {p['n']:>9,}   {k:<13} {c['pct']:+.4f}%    "
                    f"{c['delta']:+.6f} [{c['lo']:+.6f}, {c['hi']:+.6f}]    {adjusted}"
                )
    return "\n".join(lines)
