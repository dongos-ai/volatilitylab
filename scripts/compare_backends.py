"""Refit the primary panels twice and compare every output of the two numerical backends offline."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_intraday import Comparisons, require
from src.intraday import ASSETS, HORIZONS, MODELS, PLAN, ROOT, digest
from src.intraday.evaluate import QUANTILE_COLUMNS, validate_frame
from src.intraday.native import compile_engine
from src.intraday.study import fit, integrity, private
from src.intraday.walk import ANCHOR, last_refit, warmup


def compare_panel(reference, native, name, errors):
    for frame in (reference, native):
        validate_frame(frame)
    require(reference.index.equals(native.index), f"{name} cutoff clock")
    require(reference.state.equals(native.state), f"{name} volatility state")
    require(
        reference.fit.equals(native.fit) and (reference.fit == last_refit(reference.index)).all(),
        f"{name} refit",
    )
    for key, cols in (("variance", list(MODELS)), ("outcome", ["y", "y5"]), ("quantile", QUANTILE_COLUMNS)):
        # Comparisons checks missing masks before applying the numerical tolerance.
        errors.check(key, native[cols], reference[cols], f"{name} {key}", atol=1e-11, rtol=1e-9)


def paired_run(cache: Path):
    """Use the same sources, Python environment and estimator for both paths. Only the kernels change."""
    cache = private(cache)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        library = compile_engine(root / "engine.so")
        reference = fit(cache, root)
        native = fit(cache, root, library)
        for folder, backend, fingerprint in ((reference, "numpy", None), (native, "native", digest(library))):
            integrity(folder)
            manifest = json.loads((folder / "manifest.json").read_bytes())
            require(
                manifest["backend"] == backend and manifest["library_sha256"] == fingerprint,
                "backend identity",
            )
        errors = Comparisons()
        grid = pd.date_range(warmup(ANCHOR), pd.Timestamp(PLAN["last_exclusive"], tz="UTC"), freq="h")
        for asset in ASSETS:
            for h in HORIZONS:
                name = f"{asset}-{h}.parquet"
                a, b = (pd.read_parquet(folder / "panel" / name) for folder in (reference, native))
                require(grid.equals(a.index), f"{name} full clock")
                compare_panel(a, b, name, errors)
        return {"cutoffs": len(grid) * len(ASSETS) * len(HORIZONS), "comparisons": errors.metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "data_cache" / "intraday", help="236 pinned monthly minute ZIPs"
    )
    args = parser.parse_args()
    print(json.dumps(paired_run(args.cache), indent=2, allow_nan=False))
