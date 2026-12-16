"""Explicit C++17 build and small ctypes interface. The default estimator needs no compiler."""

from __future__ import annotations

import argparse
import ctypes as ct
import operator
import os
import subprocess
import sys
import tempfile
import threading
import weakref
from pathlib import Path

import numpy as np

from . import PLAN, ROOT
from .features import COLUMNS

SOURCE = ROOT / "native"
DEFAULT = ROOT / "artifacts" / "native" / "libvolatilitylab.so"
PROBS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
BUILD_FLAGS = ("-std=c++17", "-O3", "-DNDEBUG", "-ffp-contract=off", "-fPIC")
_SIZE = ct.c_size_t
_PTR = ct.c_void_p


def compile_engine(target: Path = DEFAULT, *, compiler: str | None = None) -> Path:
    """Build in a private directory first so a failed compilation leaves no partial library."""
    cxx = compiler or os.environ.get("CXX", "c++")
    target = Path(target).absolute()
    if target.suffix not in (".so", ".dylib"):
        raise ValueError("expected an output shared library (.so or .dylib)")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        built = Path(tmp) / target.name
        kind = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run([cxx, *BUILD_FLAGS, kind, str(SOURCE / "engine.cpp"), "-o", str(built)], check=True)
        Engine(built)
        built.replace(target)
    return target


def native_tests(*, sanitize: bool = False) -> None:
    flags = ["-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-pedantic", "-Werror"]
    if sanitize:
        flags.extend(
            (
                "-g",
                "-O1",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all",
            )
        )
    else:
        flags.append("-O3")
    with tempfile.TemporaryDirectory() as tmp:
        executable = Path(tmp) / "reference-tests"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                *flags,
                str(SOURCE / "engine.cpp"),
                str(SOURCE / "tests.cpp"),
                "-o",
                str(executable),
            ],
            check=True,
        )
        subprocess.run([str(executable)], check=True)


class Engine:
    """Stateless callable kernels on shared memory. Do not mutate an array while it is being read."""

    def __init__(self, path: Path = DEFAULT):
        self._lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        lib = self._lib
        lib.vl_version.argtypes = []
        lib.vl_version.restype = ct.c_int
        if lib.vl_version() != 1 or tuple(PLAN["quantiles"]) != PROBS or len(COLUMNS) != 12:
            raise RuntimeError("native ABI or feature settings changed")
        lib.vl_hours.argtypes = [_PTR, _SIZE, _PTR, _SIZE]
        lib.vl_hours.restype = ct.c_int
        lib.vl_create.argtypes = [_SIZE, _SIZE]
        lib.vl_create.restype = _PTR
        lib.vl_destroy.argtypes = [_PTR]
        lib.vl_destroy.restype = None
        lib.vl_update.argtypes = [_PTR, _PTR, _SIZE, _PTR, _SIZE]
        lib.vl_update.restype = ct.c_int
        lib.vl_stats.argtypes = [_PTR, *([ct.POINTER(_SIZE)] * 3)]
        lib.vl_stats.restype = ct.c_int

    def reduce(self, x: np.ndarray) -> np.ndarray:
        """NumPy-compatible hourly features from one prior mark and full minute blocks."""
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or len(x) < 61
            or (len(x) - 1) % 60
            or x.dtype != np.float64
            or not x.flags.c_contiguous
        ):
            raise ValueError("expected contiguous float64 minute blocks with a prior close")
        if not x.flags.aligned:
            x = x.copy()
        result = np.empty(((len(x) - 1) // 60, len(COLUMNS)))
        if self._lib.vl_hours(x.ctypes.data, len(x), result.ctypes.data, result.size):
            raise ValueError("invalid price or volume")
        return result

    def stream(self, window: int, minimum: int) -> Stream:
        return Stream(self, window, minimum)

    def quantile_grid(self, values: np.ndarray, window: int, minimum: int) -> np.ndarray:
        """Drop-in replacement for walk.quantile_grid. Every invocation creates an independent stream."""
        with self.stream(window, minimum) as state:
            return state.update(values)


class Stream:
    """One rolling distribution. Serialize writes to each stream, parallelise across streams."""

    def __init__(self, engine: Engine, window: int, minimum: int):
        window, minimum = operator.index(window), operator.index(minimum)
        if not 1 <= minimum <= window <= np.iinfo(np.uintp).max:
            raise ValueError("invalid rolling window")
        self._lock = threading.Lock()
        self._lib = engine._lib
        self._pointer = self._lib.vl_create(window, minimum)
        if not self._pointer:
            raise MemoryError("cannot initialise quantile stream")
        self._dispose = weakref.finalize(self, self._lib.vl_destroy, self._pointer)

    def __copy__(self):
        raise TypeError("create an independent quantile stream instead of copying state")

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()

    def _require_open(self):
        if not self._dispose.alive:
            raise RuntimeError("closed quantile stream")

    def close(self) -> None:
        with self._lock:
            self._dispose()

    def memory(self) -> dict[str, int]:
        """Current, peak and cumulative allocator requests within this stream's native containers."""
        live, peak, allocations = _SIZE(), _SIZE(), _SIZE()
        with self._lock:
            self._require_open()
            if self._lib.vl_stats(self._pointer, ct.byref(live), ct.byref(peak), ct.byref(allocations)):
                raise RuntimeError("cannot read allocator counters")
        return {"live_bytes": live.value, "peak_bytes": peak.value, "allocation_calls": allocations.value}

    def update(self, values: np.ndarray) -> np.ndarray:
        """Consume zero or more ratios. IEEE NaNs count as missing hours and still age the window."""
        x = np.require(values, dtype=np.float64, requirements=["C", "A"])
        if x.ndim != 1:
            raise ValueError("expected a vector of mature ratios")
        result = np.empty((len(x), len(PROBS)))
        with self._lock:
            self._require_open()
            rc = self._lib.vl_update(self._pointer, x.ctypes.data, x.size, result.ctypes.data, result.size)
            if rc == 1:
                raise ValueError("expected finite ratios or missing observations")
            if rc:
                self._dispose()
                raise MemoryError("native update failed, stream closed")
        return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("build").add_argument("--out", type=Path, default=DEFAULT)
    actions.add_parser("test").add_argument("--sanitize", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "test":
        native_tests(sanitize=args.sanitize)
    else:
        print(compile_engine(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
