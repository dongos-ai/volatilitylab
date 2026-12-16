# What gets faster when all seven quantiles share one tree?

[Forecast design](protocol.md) · [C++17 source](../../native/engine.cpp) · [Python interface](../../src/intraday/native.py) · [Raw measurements](evidence/native.json)

The experiment compares two kernels. Both are optional. Reference estimates use NumPy and pandas. A fresh build of the C++ engine processes exactly the same input arrays. Every run checks the outputs, including the locations of missing observations.

**On one worker, seven rolling quantiles took 28.54 ms in C++ and 343.80 ms in pandas, a 12.05× speedup.** Reducing minute bars to hourly features took 53.80 ms in C++ and 356.56 ms in NumPy, a 6.63× speedup. These timings cover the kernels and their Python call overhead. Downloading and decoding market data, building the grid, fitting models, scoring and rendering are outside the timed region.

### Batch throughput

Each timed batch covers all four markets. The input to the first kernel is 10,339,200 minute slots on a complete UTC grid, including missing markers. The second uses 143,076 hourly slots of realised-to-predicted variance ratios from the one-hour Reversal model. It shifts observations by the two hours separating the information cutoff from maturity. Both include model warm-up and gaps.

| Kernel | Workers | Reference median (ms) | C++ median (ms) | Same-worker speedup | Native scaling from 1 worker | Native slots/s (millions) |
|---|---:|---:|---:|---:|---:|---:|
| Hourly features | 1 | 356.565 | 53.802 | 6.63× | 1.00× | 192.17 |
| Hourly features | 2 | 188.987 | 27.401 | 6.90× | 1.96× | 377.33 |
| Hourly features | 4 | 118.312 | 14.695 | 8.05× | 3.66× | 703.58 |
| Seven quantiles | 1 | 343.804 | 28.536 | 12.05× | 1.00× | 5.01 |
| Seven quantiles | 2 | 219.971 | 15.112 | 14.56× | 1.89× | 9.47 |
| Seven quantiles | 4 | 138.536 | 8.099 | 17.11× | 3.52× | 17.67 |

Apple M3 Pro, arm64 macOS, Apple clang 21.0.0, Python 3.14.11, NumPy 2.5.3 and pandas 3.0.6. The release build uses `-O3 -ffp-contract=off` without fast math. Each market gets its own task in a prestarted thread pool. Tests warm all six configurations, then cycle them through all six positions in forward and reverse order, twice. The 24 wall-clock samples per configuration include task submission, output allocation and collection. Inputs are the same contiguous in-memory arrays in every trial. Validation runs after stopping the timer. Same-worker speedup is the reference median divided by the C++ median at that worker count.

### Native latency and state size

| Kernel | Hours per call | Calls | p50 (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|---:|
| Hourly features | 24 | 7,180 | 9.625 | 11.875 | 13.426 |
| Rolling quantiles | 24 | 5,720 | 8.542 | 9.166 | 11.250 |

This separate single-thread measurement times a Python call with its output allocation and C++ work. Each feature call receives one prior close and 1,440 minute slots. Each quantile stream first consumes one full window, then takes 24 ratios per call. Incomplete tail chunks are checked and excluded from latency summaries. Warm caches and a shared host limit extrapolation. These are offline kernel measurements, with no network or exchange latency.

The maximum absolute difference divided by one plus the absolute reference value was 1.43 × 10⁻¹⁵ for the features and 1.18 × 10⁻¹⁶ for quantiles. The check also requires element-wise agreement within 2 × 10⁻¹² relative and 10⁻¹³ absolute tolerance, with matching NaNs. Differences at a discrete shock threshold can matter on a different data set.

A counting allocator recorded peak live requests of **85,504 bytes per stream** for ring and tree storage, excluding allocator overhead, the fixed-size object, output and input arrays. Across complete streams 1,624 to 1,793 allocation calls occurred, including initial growth and replacing nodes after gaps. The complete benchmark process including data preparation and all workers reached approximately 1.27 GiB of resident memory.

## The whole study

**The full study took 6.97% less time with both native kernels.** Median wall time fell from 55.438 s to 51.575 s, a ratio of 1.075×. The native path finished earlier in all eight pairs. The median of the eight paired savings was 3.918 s.

We timed `python -I scripts/run_intraday.py run --check` in a new process on each run. The only change to the calculation was switching on `--native`. Both paths started with the same 236 archives on disk and a fresh output directory. Each read and checked the archives, rebuilt the UTC grid, produced all six forecasts, estimated seven quantiles, wrote private panels, computed scores and account paths, and checked the results against the release. Process startup, file writes and verification count toward the totals. The initial download, compilation, later removal of temporary files, the independent solver and the extended studies are outside these times.

| Pair | First path | NumPy and pandas (s) | With C++ (s) | Seconds saved |
| ---: | --- | ---: | ---: | ---: |
| 1 | NumPy | 54.824 | 52.021 | +2.803 |
| 2 | C++ | 55.698 | 51.828 | +3.870 |
| 3 | NumPy | 55.210 | 51.449 | +3.761 |
| 4 | C++ | 55.481 | 51.515 | +3.965 |
| 5 | NumPy | 55.776 | 51.634 | +4.143 |
| 6 | C++ | 55.395 | 51.143 | +4.253 |
| 7 | NumPy | 55.357 | 51.666 | +3.690 |
| 8 | C++ | 55.680 | 51.411 | +4.268 |

The [timing record](study-timing.json) includes both excluded warm-ups, nanoseconds for each measured pair, thread limits, source hashes and host details. The order alternates across pairs to balance which implementation runs first. Both commands process one market at a time. Archive parsing, regression, inference and accounting remain common to the two paths. Optimising a few numerical operations can therefore save only part of the total wall time. A shared machine with a warm filesystem cache limits what these measurements say about other systems.

To [repeat the measurement](../../scripts/benchmark_study.py) with a populated cache, run these commands from the root. The first command checks the published timings without fetching or fitting anything. The second performs 18 full study runs, including the two warm-ups, and requires the full environment and C++17.

```sh
python -I scripts/benchmark_study.py --verify
python -I scripts/benchmark_study.py --cache data_cache/intraday --out artifacts/native/study-timing.json
python -I scripts/benchmark_study.py --verify artifacts/native/study-timing.json
```

## Do the forecasts themselves agree?

Two errors can cancel in a daily average. To compare the underlying values, use the full Python environment, a C++17 compiler and the 236 pinned monthly archives in `data_cache/intraday`. The [comparison](../../scripts/compare_backends.py) compiles a temporary library, refits the same estimator with each backend, checks both run manifests and removes the temporary panels when it exits. Nothing is downloaded.

```sh
python -I scripts/compare_backends.py --cache data_cache/intraday
```

The check includes warm-up, missing hours and the final cutoffs whose outcomes have not matured in the archive. All 286,152 market, horizon and cutoff combinations matched on timestamps, weekly refit dates, volatility states and missing-value masks. The counts below cover finite entries on the release host.

| Quantity | Values compared | Largest absolute difference |
| --- | ---: | ---: |
| Predicted variance | 1,706,736 | 3.14 × 10⁻¹² |
| Volatility quantile | 13,572,524 | 9.34 × 10⁻¹³ |
| Variance target, both sampling grids | 572,130 | 6.82 × 10⁻¹³ |

For each value, the allowed discrepancy is 10⁻¹¹ plus 10⁻⁹ times the absolute reference. The quantile count includes the unconditional baseline. Both paths share the model fitter. The [separate solver](independent-audit.md) addresses errors the two paths might share.

## Why one tree is enough

A stream receives historical realised-to-forecast variance ratios as each outcome becomes available. The cutoff logic stays in [the rolling estimator](../../src/intraday/walk.py). The engine sees one number per hour, including a missing marker when that hour cannot be scored.

The last 1,440 slots live in a ring. A balanced search tree holds only the finite values in these slots, using the slot ID to distinguish ties. When a finite observation expires, the implementation extracts its node. A finite replacement reuses the same storage. A missing replacement lets the old node go and still advances the clock. The implementation emits missing values below 960 valid ratios.

Each probability p has a cursor at the lower interpolation rank, floor((n − 1)p), where n is the current count of valid ratios. An insertion or erasure can only change a retained element's rank by one. The desired rank moves by at most one as well. The implementation adjusts the cursor or its neighbour locally, then interpolates with the successor. It maintains the cursors even during warm-up. A whole window of gaps empties the tree and the first subsequent observation resets every cursor.

For a window of W slots, the ring and tree use O(W) space. Each update makes at most one removal and one insertion in the balanced tree, plus a bounded number of iterator steps per quantile. A step to a neighbouring rank may traverse several tree levels. For the seven fixed quantiles, the update takes O(log W) amortised time, including growth of the ring during warm-up. The pandas reference invokes the compiled rolling quantile routine separately at each of the seven probabilities. Both use linear interpolation. There is no approximate sketch, offline sorting of future observations or extra training data.

For the second kernel the C++ loop holds one hour of log returns, accumulates one- and five-minute variation and sums shock characteristics. It computes five-minute response fractions only at the needed indices. A chunk uses one prior close and a whole number of hours, with NaN placeholders on a fixed minute grid. To start the next chunk, pass the previous chunk's last mark as its first row. The reference [NumPy code](../../src/intraday/features.py) reduces up to 2,048 hours together in vectorised batches.

## Reproduction

On macOS or Linux, use a C++17 compiler with the standard polymorphic memory resource library. No extra Python extension build tooling is necessary. From the repository root in the full Python environment, run

```sh
python -m src.intraday.native build
python -m src.intraday.native test --sanitize
python -m pytest -q tests/test_intraday_native.py tests/test_intraday_native_benchmark.py
python scripts/benchmark_native.py --verify
```

The offline check validates source hashes, calendar sample sizes, raw timing vectors, ratios, percentile calculations and the memory summary. It cannot establish that a newer computer will see the same speedup. With the pinned minute ZIPs already in the study cache, measure a new run in an unused file.

```sh
python scripts/benchmark_native.py --cache data_cache/intraday --out artifacts/native/measurements.json
python scripts/benchmark_native.py --verify artifacts/native/measurements.json
```

Use one stream for each independent time series. The wrapper serializes calls to a shared handle and releases the Python interpreter lock during the native work. Callers must keep their chunks in chronological order and leave array contents untouched during a call.

```python
from src.intraday.native import Engine

engine = Engine()
with engine.stream(1440, 960) as ratios:
    for chunk in mature_hourly_ratios:
        quantiles = ratios.update(chunk)  # (hours, 7), the caller applies the forecast scale
```

The [C++ test](../../native/tests.cpp) sorts every test window from scratch after splitting a stream at random positions. Tests include runs of gaps, ties, invalid update buffers, one-element windows and a hand-constructed reversal. [Python tests](../../tests/test_intraday_native.py) cover independent streams, missing bars, no new allocations when a finite window is full, and a synthetic refit through both implementations. Address and undefined-behaviour sanitizers exercise the C++ reference tests in a separate build.
