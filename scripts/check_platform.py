"""Compare existing synthetic results with a fixed release on the same runtime.

This needs a Git checkout containing BASE. No market data or credentials are
used. Run each revision in a fresh process so imports and pools cannot leak
across the comparison. The probes are synthetic SPY cases in the golden test.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import platform
import subprocess
import sys
import tarfile
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "3d87b276db5949c21751bbd998939c72f5d95312"
ROOT = Path(__file__).resolve().parents[1]


def capture(output: Path) -> None:
    """Deliberately import the pipeline only from the requested working directory."""
    sys.path.insert(0, str(Path.cwd()))
    from src import pipeline
    from src.config import ResearchConfig

    if Path(pipeline.__file__).resolve() != Path.cwd() / "src/pipeline.py":
        raise RuntimeError("incorrect pipeline checkout")
    tables = {}

    def keep(key: str, frame: pd.DataFrame) -> None:
        data = frame.to_csv(float_format="%.17g", lineterminator="\n")
        if key in tables and data != tables[key]:
            raise ValueError(f"{key} changed when adding a horizon")
        tables[key] = data

    for horizon in (20, 5):
        cfg = ResearchConfig().with_updates(
            data={"mode": "synthetic", "ticker": "SPY", "start": "2016-01-01", "end": "2026-09-29"},
            horizon=horizon,
        )
        run = pipeline.run_research(cfg, today=date(2026, 9, 29))
        keep("prices", run.prices)
        for h, wf in run.forecasts.items():
            keep(
                f"predictions_h{h}",
                wf.predictions[["y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper"]],
            )
            keep(f"latest_h{h}", pd.DataFrame([[wf.latest.point, wf.latest.lower, wf.latest.upper]]))
            for key in ("holdout_losses", "holdout_comparison"):
                keep(f"{key}_h{h}", getattr(run.evaluations[h], key))
        keep("regime_probabilities", run.regimes.probabilities)
        keep(f"{horizon}/importance", run.importance.table[["feature", "mean_increase", "std_increase"]])
        for name, result in run.backtest.net.items():
            keep(f"equity_{name}", result.daily[["equity", "weight", "cash", "shares"]])
        keep("metrics_net", run.backtest.metrics_net)
    output.write_text(json.dumps(tables, sort_keys=True), encoding="utf-8")


def inspect_portability(original: dict[str, str], *, show_cells: bool) -> None:
    """Describe deviations of the old release from the original macOS floating-point fixture."""
    with gzip.open(ROOT / "tests/fixtures/full_tier_portable.json.gz", "rt", encoding="utf-8") as stream:
        reference = json.load(stream)
    for key, expected in reference.items():
        old, stored = [
            pd.read_csv(io.StringIO(v), index_col=0, float_precision="round_trip")
            for v in (original[key], expected)
        ]
        pd.testing.assert_index_equal(old.index, stored.index)
        pd.testing.assert_index_equal(old.columns, stored.columns)
        for col in old.columns:
            if not pd.api.types.is_numeric_dtype(old[col]):
                pd.testing.assert_series_equal(old[col], stored[col])
                continue
            values = old[col].to_numpy()
            mask = ~np.isclose(values, stored[col].to_numpy(), rtol=1e-10, atol=1e-12, equal_nan=True)
            if mask.any():
                print(f"Platform variation in {key}.{col} on {mask.sum()}/{len(old)} rows.")
                if not show_cells:
                    continue
                # Only the fixed synthetic probe is logged. Limit diagnostics if drift is substantial.
                for i in np.flatnonzero(mask)[:100]:
                    print(
                        f"Reference {key} {col} {i} {old.index[i]} {values[i]:.17g} {stored[col].iloc[i]:.17g}"
                    )


def check(*, show_cells: bool = False) -> None:
    print(platform.system(), platform.machine(), platform.python_version(), np.__version__, flush=True)
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        base = temp / "base"
        subprocess.run(
            ["git", "archive", "-o", str(temp / "base.tar"), BASE, "src", "configs", "design"],
            check=True,
            cwd=ROOT,
        )
        with tarfile.open(temp / "base.tar") as archive:
            archive.extractall(base, filter="data")
        records = []
        for label, source in (("base", base), ("head", ROOT)):
            print(f"Running {label} on synthetic inputs", flush=True)
            path = temp / f"{label}.json"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--capture", str(path)],
                check=True,
                cwd=source,
            )
            print(f"{label} SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
            records.append(json.loads(path.read_bytes()))
        old, new = records
        inspect_portability(old, show_cells=show_cells)
        changed = [k for k in old.keys() | new.keys() if old.get(k) != new.get(k)]
        if changed:
            raise ValueError(f"pre-existing outputs changed on this runtime: {sorted(changed)}")
        print(f"All {len(old)} synthetic tables exactly match {BASE[:7]} at 17 significant digits.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--capture":
        capture(Path(sys.argv[2]))
    elif sys.argv[1:] in ([], ["--show-cells"]):
        check(show_cells="--show-cells" in sys.argv)
    else:
        raise SystemExit("usage: python scripts/check_platform.py [--show-cells]")
