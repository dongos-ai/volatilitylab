"""Score variance and median forecasts on the same cases. Add --panel to replay private forecasts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.interval_audit import STUDY, sources

FILE = STUDY / "point-loss.csv"
DIGEST = "38b9421bbbdcee73da9a74d25019559fcc619affe917b2507bedb47831b9c235"
KEYS = ["period", "horizon", "model"]
COUNTS = ["n", "lower", "wins", "losses"]
VALUES = ["mae_root_pp", "mae_median_pp", "qlike_direct", "qlike_median", "saved", "added"]


def require(ok, label):
    if not ok:
        raise ValueError("point loss: " + label)


def score(y, f, m):
    """Realised variance, predicted variance, predicted median volatility. No annualisation here."""
    require(y.ndim == 1 and y.size > 0 and y.shape == f.shape == m.shape, "unaligned forecasts")
    require(all(np.isfinite(a).all() and (a > 0).all() for a in (y, f, m)), "invalid forecast or target")
    z, b = y / f, m**2 / f
    direct = z - 1 - np.log(z)
    ratio = y / m**2
    median = ratio - 1 - np.log(ratio)
    change = median - direct
    # A lower forecast is favoured for small outcomes but can be very expensive on large ones.
    require(np.allclose(change, z * (1 / b - 1) + np.log(b), atol=1e-11, rtol=1e-10), "loss identity")
    return {
        "n": len(y),
        "lower": int((m < np.sqrt(f)).sum()),
        "wins": int((change < 0).sum()),
        "losses": int((change > 0).sum()),
        "mae_root_pp": 100 * np.abs(np.sqrt(y) - np.sqrt(f)).mean(),
        "mae_median_pp": 100 * np.abs(np.sqrt(y) - m).mean(),
        "qlike_direct": direct.mean(),
        "qlike_median": median.mean(),
        "saved": np.maximum(-change, 0).sum(),
        "added": np.maximum(change, 0).sum(),
    }


def cutoffs(dates):
    starts = pd.to_datetime(dates, utc=True).repeat(24)
    hours = np.tile(np.arange(24), len(dates))
    return pd.DatetimeIndex(starts) + pd.to_timedelta(hours - 1, unit="h")


def rebuild(panel):
    _, cal = sources()
    plan = json.loads((STUDY / "design.json").read_bytes())
    rows = []
    models = plan["models"]
    columns = ["y", *models, *(k + "_q50" for k in models)]
    for (period, h), block in cal.loc[cal.included].groupby(["period", "horizon"]):
        times = cutoffs(block.date)
        parts = []
        for asset in plan["assets"]:
            frame = pd.read_parquet(panel / f"{asset}-{h}.parquet", columns=columns)
            require(frame.index.is_unique and frame.index.name == "cutoff", "cutoff index")
            parts.append(frame.loc[times])
        p = pd.concat(parts)
        for k in models:
            metrics = score(p.y.to_numpy(), p[k].to_numpy(), p[k + "_q50"].to_numpy())
            rows.append(dict(period=period, horizon=h, model=k, **metrics))
    return pd.DataFrame(rows)


def read():
    raw = FILE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "aggregate digest")
    return pd.read_csv(io.BytesIO(raw), float_precision="round_trip")


def reconcile(frame):
    periods, _ = sources()
    expected = []
    for period, cohort in periods.items():
        for h, panel in cohort["panels"].items():
            for model, mae in panel["mae_pp"].items():
                pin = panel["distributions"][model]["pinball"]["q50"]
                expected.append((period, int(h), model, panel["n"], mae, 2 * pin, panel["means"][model]))
    ref = pd.DataFrame(expected, columns=[*KEYS, "n", *VALUES[:3]]).set_index(KEYS).sort_index()
    ranked = frame.set_index(KEYS).sort_index()
    require(list(ranked) == COUNTS + VALUES and ref.index.equals(ranked.index), "unmatched cells")
    require(all(ranked[c].dtype.kind in "iu" for c in COUNTS), "integer counts")
    require(np.isfinite(ranked).all().all() and (ranked >= 0).all().all(), "invalid aggregate")
    require((ranked.n == ref.n).all() and (ranked.lower <= ranked.n).all(), "case counts")
    require((ranked.wins + ranked.losses <= ranked.n).all(), "win and loss counts")
    for col in VALUES[:3]:
        require(np.allclose(ranked[col], ref[col], atol=1e-10, rtol=1e-10), col)
    require(
        np.allclose(
            ranked.qlike_median - ranked.qlike_direct,
            (ranked.added - ranked.saved) / ranked.n,
            atol=1e-11,
            rtol=1e-10,
        ),
        "loss accounting",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="directory with the eight forecast Parquet files")
    args = parser.parse_args()
    reference = read()
    reconcile(reference)
    print("24 matched cells. Both volatility errors and all variance loss totals reconcile.")
    if args.panel:
        calculated = rebuild(args.panel)
        reconcile(calculated)
        pd.testing.assert_frame_equal(calculated[KEYS + COUNTS], reference[KEYS + COUNTS], check_exact=True)
        pd.testing.assert_frame_equal(calculated[VALUES], reference[VALUES], atol=1e-9, rtol=1e-9)
        print(f"Replayed {calculated.n.sum():,} model forecasts and matched the win counts and loss totals.")
    else:
        print("Recomputing individual gains and losses requires --panel.")


if __name__ == "__main__":
    main()
