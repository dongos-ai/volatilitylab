"""Locked replication on two cohorts. Keep target-hour forecasts and source files private."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import HORIZONS, MODELS, PLAN, ROOT, STUDY, digest, encode
from .evaluate import REQUIRED, losses, resample, validate_frame
from .features import HOUR, clock
from .replication_sources import (
    CLOCKS,
    COHORTS,
    PUBLIC,
    Cohort,
    checked_pins,
    load,
    pin_bytes,
)
from .verify import match, read_json, require
from .walk import LAG, build_table, last_refit, warmup

DRAWS = 99_999
TESTS = {"zero": 0.0, "material": 0.01}
TAIL = 0.05 / (2 * len(COHORTS) * len(HORIZONS) * len(TESTS))
FIELDS = ["cohort", "date", "asset", "horizon", "included", *MODELS]
FILES = ("daily.csv.gz", "minutes.json", "summary.json")
LABELS = {"assets": "assets", "earlier": "earlier_exploratory"}


def _calendar(cohort: Cohort, freq: str = "D") -> pd.DatetimeIndex:
    return pd.date_range(cohort.start, cohort.end, inclusive="left", freq=freq, tz="UTC")


def _keys(key: str, cohort: Cohort) -> pd.DataFrame:
    return pd.MultiIndex.from_product(
        [[LABELS[key]], _calendar(cohort).strftime("%Y-%m-%d"), cohort.assets, HORIZONS], names=FIELDS[:4]
    ).to_frame(index=False)


def _score(p: pd.DataFrame, hours: pd.DatetimeIndex, h: int) -> np.ndarray:
    """Compute one daily mean per market. A single incomplete start removes the entire date."""
    validate_frame(p)
    origins = hours - LAG * HOUR
    require(origins.isin(p.index).all(), "missing cutoff")
    f = p.loc[origins]
    require("fit" in f and (f.fit == last_refit(origins)).all(), "unanchored refit")
    complete = f[REQUIRED].notna().all(axis=1).to_numpy() & (hours + h * HOUR <= hours[-1] + HOUR)
    eligible = complete.reshape(-1, 24).all(axis=1)
    result = np.full((len(eligible), len(MODELS)), np.nan)
    values = losses(f.loc[np.repeat(eligible, 24)]).to_numpy()
    require(np.isfinite(values).all(), "nonfinite loss")
    result[eligible] = values.reshape(-1, 24, len(MODELS)).mean(axis=1)
    return result


def _market(
    cohort: Cohort, asset: str, cache: Path, pins: dict, *, sensitivity: bool = False
) -> tuple[np.ndarray, dict]:
    bars = load(cohort, asset, cache, pins, sensitivity=sensitivity)
    hours = _calendar(cohort, "h")
    table = clock(bars, start=pd.Timestamp(cohort.history, tz="UTC"), end=pd.Timestamp(cohort.end, tz="UTC"))
    gaps = table.missing.groupby((table.index - HOUR).floor("D")).sum()
    coverage = {
        "minutes": len(bars),
        "short_minutes": bars.attrs["quarantined"],
        "reversed_minutes": bars.attrs["reversed"],
        "missing_minutes": int(gaps.sum()),
        "missing_by_day": {str(d.date()): int(n) for d, n in gaps.items() if n},
        "zero_trades": int(table.zero.sum()),
        "valid_hours": int(table.rv.notna().sum()),
        "excluded": {},
    }
    del bars
    scores = []
    for h in HORIZONS:
        p, fits = build_table(table, h, warmup(hours[0]))
        require(
            all(
                pd.Timestamp(row["latest_label"]) <= pd.Timestamp(row["cutoff"])
                and row["count"] >= PLAN["min_train"]
                for row in fits
            ),
            "immature label or insufficient fit",
        )
        daily = _score(p, hours, h)
        omitted = _calendar(cohort)[np.isnan(daily[:, 0])]
        coverage["excluded"][str(h)] = omitted.strftime("%Y-%m-%d").tolist()
        scores.append(daily)
    return np.stack(scores, axis=1), coverage


def _relative(means: dict, method: str = "reversal") -> float | None:
    c = means["controls"]
    return float(100 * (1 - means[method] / c)) if c else None


def intervals(daily: np.ndarray) -> dict:
    """Paired Fieller contrasts. Aggregate within dates before a single synchronized block draw."""
    require(daily.ndim == 3 and daily.shape[1:] == (len(HORIZONS), len(MODELS)), "daily dimensions")
    valid = np.isfinite(daily)
    require(
        valid.any() and not np.isinf(daily).any() and (valid == valid[:, :1, :1]).all(),
        "paired horizon calendar",
    )
    c, r = (daily[:, :, MODELS.index(k)] for k in ("controls", "reversal"))
    keys = [(j, label) for j in range(len(HORIZONS)) for label in TESTS]
    series = np.column_stack([(1 - TESTS[label]) * c[:, j] - r[:, j] for j, label in keys])
    center = np.nanmean(series, axis=0)
    errors = resample(series, PLAN["primary_block"], DRAWS, PLAN["seed"]) - center
    lower, upper = center - np.quantile(errors, [1 - TAIL, TAIL], axis=0)
    result = {str(h): {} for h in HORIZONS}
    for i, (j, label) in enumerate(keys):
        verdict = "unresolved"
        if np.nanmean(c[:, j]) > 0:
            if lower[i] > 0:
                verdict = "above"
            elif upper[i] < 0:
                verdict = "below"
        result[str(HORIZONS[j])][label] = {
            "threshold": TESTS[label],
            "delta": float(center[i]),
            "lo": float(lower[i]),
            "hi": float(upper[i]),
            "decision": verdict,
        }
    return result


def _check_coverage(coverage: dict, cohort: Cohort, included: np.ndarray) -> None:
    dates = _calendar(cohort).strftime("%Y-%m-%d")
    history = pd.date_range(cohort.history, cohort.end, inclusive="left", freq="D")
    historical = set(history.strftime("%Y-%m-%d"))
    missing = set()
    require(set(coverage) == set(cohort.assets), "replication asset coverage")
    counts = {"minutes", "short_minutes", "reversed_minutes", "missing_minutes", "zero_trades", "valid_hours"}
    for row in coverage.values():
        require(set(row) == counts | {"missing_by_day", "excluded"}, "source fields")
        gaps = row["missing_by_day"]
        require(
            all(type(row[k]) is int and row[k] >= 0 for k in counts)
            and row["minutes"] + row["missing_minutes"] == len(history) * 1_440
            and row["short_minutes"] + row["reversed_minutes"] <= row["missing_minutes"]
            and row["reversed_minutes"] == int(cohort == COHORTS["earlier"])
            and row["zero_trades"] <= row["minutes"]
            and 0 < row["valid_hours"] < len(history) * 24
            and row["missing_minutes"] / 60
            <= len(history) * 24 - row["valid_hours"]
            <= 2 * row["missing_minutes"] + 1
            and set(gaps) <= historical
            and all(type(x) is int and 1 <= x <= 1_440 for x in gaps.values())
            and sum(gaps.values()) == row["missing_minutes"],
            "replication minute counts",
        )
        require(set(row["excluded"]) == set(map(str, HORIZONS)), "exclusion horizons")
        for h, values in row["excluded"].items():
            require(values == sorted(set(values)) and set(values) <= set(dates), "excluded dates")
            if int(h) > 1:
                require(dates[-1] in values, "horizon crosses boundary")
            missing.update(values)
    require(missing == set(dates[~included]), "common date exclusion")


def _cohort(key: str, day: pd.DataFrame, coverage: dict) -> dict:
    cohort = COHORTS[key]
    require(
        day.iloc[:, :4].reset_index(drop=True).equals(_keys(key, cohort)), "daily calendar or asset order"
    )
    count = len(cohort.assets)
    flags = day.included.to_numpy().reshape(-1, count * len(HORIZONS))
    require(np.isin(flags, [0, 1]).all() and (flags == flags[:, :1]).all(), "mismatched date flags")
    included = flags[:, 0] == 1
    require(included.any() and not included[-1], "invalid scored calendar")
    _check_coverage(coverage, cohort, included)
    cube = day[list(MODELS)].to_numpy(dtype=float).reshape(-1, count, len(HORIZONS), len(MODELS))
    require(
        np.isnan(cube[~included]).all() and np.isfinite(cube[included]).all() and (cube[included] >= 0).all(),
        "daily losses",
    )
    daily = cube.mean(axis=1)
    tests = intervals(daily) if key == "assets" else None
    panels = {}
    for j, h in enumerate(HORIZONS):
        means = dict(zip(MODELS, daily[included, j].mean(axis=0).tolist(), strict=True))
        markets = cube[included, :, j, :].mean(axis=0)
        omitted = {}
        for k, asset in enumerate(cohort.assets):
            subset = np.delete(markets, k, axis=0).mean(axis=0)
            omitted[asset] = _relative(dict(zip(MODELS, subset, strict=True)))
        panels[str(h)] = {
            "n": 24 * count * int(included.sum()),
            "means": means,
            "pct": _relative(means),
            "rotated_pct": _relative(means, "rotated"),
            "exclude_market_pct": omitted,
        }
        if tests is not None:
            panels[str(h)]["tests"] = tests[str(h)]
    return {
        "status": "scored" if tests is not None else "exploratory",
        "assets": list(cohort.assets),
        "history": cohort.history,
        "start": cohort.start,
        "end_exclusive": cohort.end,
        "days": int(included.sum()),
        "excluded": _calendar(cohort)[~included].strftime("%Y-%m-%d").tolist(),
        "coverage": coverage,
        "panels": panels,
    }


def _unresolved() -> dict:
    """The later timestamp sensitivity cannot populate the four original tests."""
    return {
        "status": "unresolved",
        "reason": "end_before_start",
        "disputed_utc": {
            symbol: {"start": f"2020-12-21T{start}Z", "end": f"2020-12-21T{end}Z"}
            for symbol, (start, end) in CLOCKS.items()
        },
        "panels": {
            str(h): {
                "n": 0,
                "tests": {
                    label: {"threshold": q, "delta": None, "lo": None, "hi": None, "decision": "unresolved"}
                    for label, q in TESTS.items()
                },
            }
            for h in HORIZONS
        },
    }


def _summary(day: pd.DataFrame, coverage: dict, pins: dict) -> dict:
    require(
        list(day) == FIELDS
        and set(day.cohort) == set(LABELS.values())
        and pd.api.types.is_integer_dtype(day.included)
        and pd.api.types.is_integer_dtype(day.horizon),
        "replication daily schema",
    )
    return {
        "plan": digest(STUDY / "replication-plan.md"),
        "sensitivity_plan": digest(STUDY / "clock-sensitivity.md"),
        "design": digest(STUDY / "design.json"),
        "sources": {
            path: digest(ROOT / path)
            for path in ("src/intraday/features.py", "src/intraday/walk.py", "src/models/variance.py")
        },
        "archives": len(pins),
        "pins": hashlib.sha256(pin_bytes(pins)).hexdigest(),
        "draws": DRAWS,
        "seed": PLAN["seed"],
        "block_days": PLAN["primary_block"],
        "confidence": 1 - 2 * TAIL,
        "cohorts": {
            "assets": _cohort("assets", day.loc[day.cohort == LABELS["assets"]], coverage["assets"]),
            "earlier": _unresolved(),
        },
        "clock_sensitivity": _cohort(
            "earlier", day.loc[day.cohort == LABELS["earlier"]], coverage["earlier"]
        ),
    }


def replay(cache: Path, pins: dict) -> tuple[pd.DataFrame, dict]:
    """Rebuild the two fixed cohorts directly from provider ZIPs. No original study forecasts."""
    parts = []
    coverage = {}
    for key, cohort in COHORTS.items():
        coverage[key] = {}
        markets = []
        for asset in cohort.assets:
            print(f"Replaying {LABELS[key]} {asset}", flush=True)
            scores, record = _market(cohort, asset, cache, pins, sensitivity=key == "earlier")
            coverage[key][asset] = record
            markets.append(scores)
        cube = np.stack(markets, axis=1)
        include = np.isfinite(cube).all(axis=(1, 2, 3))
        cube[~include] = np.nan
        day = _keys(key, cohort)
        day["included"] = np.repeat(include.astype(int), len(cohort.assets) * len(HORIZONS))
        day[list(MODELS)] = cube.reshape(-1, len(MODELS))
        parts.append(day)
    daily = pd.concat(parts, ignore_index=True)
    return daily, _summary(daily, coverage, pins)


def checksums(folder: Path) -> bytes:
    return "".join(f"{digest(folder / name)}  {name}\n" for name in FILES).encode()


def save(folder: Path, pins: dict, day: pd.DataFrame, packet: dict) -> None:
    folder.mkdir(exist_ok=False, parents=True)
    text = day.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    (folder / "daily.csv.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
    (folder / "summary.json").write_bytes(encode(packet))
    (folder / "minutes.json").write_bytes(pin_bytes(pins))
    (folder / "SHA256SUMS").write_bytes(checksums(folder))


def read_day(folder: Path) -> pd.DataFrame:
    return pd.read_csv(
        folder / "daily.csv.gz", keep_default_na=False, na_values=[""], float_precision="round_trip"
    )


def verify(folder: Path = PUBLIC) -> dict:
    require(
        {p.name for p in folder.iterdir()} == {*FILES, "SHA256SUMS"}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "replication public inventory",
    )
    require(checksums(folder) == (folder / "SHA256SUMS").read_bytes(), "replication SHA256SUMS")
    require(
        digest(folder / "minutes.json") in (STUDY / "clock-sensitivity.md").read_text(encoding="utf8"),
        "source pins differ from the locked sensitivity plan",
    )
    pins = checked_pins(folder / "minutes.json")
    saved = read_json(folder / "summary.json")
    coverage = {
        "assets": saved["cohorts"]["assets"]["coverage"],
        "earlier": saved["clock_sensitivity"]["coverage"],
    }
    match(saved, _summary(read_day(folder), coverage, pins), "replication")
    return saved


def compare(day: pd.DataFrame, packet: dict, saved: dict, folder: Path = PUBLIC) -> None:
    match(packet, saved, "replication replay", replay=True)
    expected = read_day(folder)
    require(day.iloc[:, :5].equals(expected.iloc[:, :5]), "replayed dates and flags")
    require(
        np.allclose(day.iloc[:, 5:], expected.iloc[:, 5:], rtol=1e-8, atol=1e-10, equal_nan=True),
        "replayed daily QLIKE",
    )
