"""Results cache and research jobs (same semantics as the former interface's results cache).

Caching rules (unchanged)
-------------------------
* Finished results are kept in memory keyed by :func:`cache_key` (data mode + config hash), at
  most ``max_size`` of them (``AQRT_MAX_CACHED_RESULTS``, default :data:`DEFAULT_MAX_CACHED_RESULTS`,
  at least :data:`MIN_CACHED_RESULTS`; see :func:`max_cached_results`), least recently used first
  out. A ResearchResult is plain data, so views, charts and exports never recompute anything.
* "run" reuses the stored result of an identical configuration; "retrain" always recomputes (the
  Parquet data cache is still used); "refresh" recomputes with ``refresh=True`` so market data
  are downloaded again. The decision is the pure function :func:`plan_execution`.
* The pipeline is looked up as ``src.pipeline.run_research`` at call time, so tests can
  substitute a counting wrapper.

Jobs
----
Research runs execute on ONE worker thread, one at a time; a submission while a job is queued or
running is refused (``busy``). Progress from the pipeline's callback is written under a lock and
every change bumps the job's ``version`` (the SSE stream polls it). Failures become a
:class:`~src.api.models.Message` exactly like the former ``state._run_pipeline``: provider
failures carry :data:`PROVIDER_ADVICE` and never switch to synthetic data; unexpected exceptions
are logged with their traceback. The browser gets that traceback and the exception text only
when ``AQRT_ERROR_DETAILS`` is on (:attr:`src.settings.Settings.error_details`); otherwise it gets
a plain message (:data:`UNEXPECTED_RUN_TEXT`) that names no exception, file or server path.
Writing artifacts or the experiment store after a successful run only produces warnings. The
registry keeps the last :data:`MAX_JOBS` jobs.

Watchlist batches
-----------------
A batch analyses up to :data:`MAX_WATCHLIST_TICKERS` tickers with the same settings, ONE AT A
TIME on the same worker, with the ``run`` semantics above (a stored result of an identical
configuration is reused without recomputation). A batch and a single job exclude each other:
while either is queued or running, both ``submit`` and ``submit_batch`` answer ``busy``. A
ticker whose run fails becomes a failed row with a plain message and the batch continues.
Batch results are stored in the results cache WITHOUT becoming the active run, so a comparison
never changes the run the other views show. Progress is ``(rows finished + current row's
fraction) / rows``. The registry keeps the last :data:`MAX_BATCHES` batches.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import traceback
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src import pipeline as pipeline_module
from src.api.models import Job, Message, RunResponse, WatchlistBatch, WatchlistIndex, WatchlistResponse, WatchlistRow
from src.config import ResearchConfig
from src.data.cache import ParquetCache
from src.data.errors import (
    DataProviderError,
    DataQualityError,
    InsufficientHistoryError,
    InvalidTickerError,
    ResearchError,
    TickerNotFoundError,
)

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult
    from src.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_MAX_CACHED_RESULTS: int = 12
MIN_CACHED_RESULTS: int = 3
MAX_CACHED_RESULTS_CAP: int = 100
MAX_CACHED_RESULTS_ENV = "AQRT_MAX_CACHED_RESULTS"
#: Default size of a :class:`ResultCache` (the application reads ``AQRT_MAX_CACHED_RESULTS``).
MAX_CACHED_RESULTS: int = DEFAULT_MAX_CACHED_RESULTS
MAX_JOBS: int = 20
MAX_BATCHES: int = 10
MAX_WATCHLIST_TICKERS: int = 10

ACTION_RUN = "run"
ACTION_REFRESH = "refresh"
ACTION_RETRAIN = "retrain"
ACTIONS: tuple[str, ...] = (ACTION_RUN, ACTION_REFRESH, ACTION_RETRAIN)

PROVIDER_ADVICE: tuple[str, ...] = (
    "Try again in a few minutes; free data services sometimes rate-limit or fail temporarily.",
    "To continue offline, press “Try the offline demo (synthetic data)”, or open More settings in the research "
    "setup, choose “Synthetic demo data (offline)” as the data source and press Analyse. VolatilityLab never "
    "switches to synthetic data on its own.",
)
#: Plain texts of unexpected failures when error details are off (the public default): what
#: happened and what to do, without the exception, file names or server paths (all in the log).
UNEXPECTED_RUN_TEXT = ("An unexpected error stopped the research run. It was logged on the server; please try again "
                       "later.")
UNEXPECTED_START_TEXT = ("The research job could not be started. The error was logged on the server; please try "
                         "again later.")
UNEXPECTED_BATCH_TEXT = ("An unexpected error stopped the comparison. It was logged on the server; please try again "
                         "later.")
UNEXPECTED_BATCH_START_TEXT = ("The comparison could not be started. The error was logged on the server; please try "
                               "again later.")

JobRunner = Callable[[Callable[[], None]], None]
PipelineFn = Callable[..., "ResearchResult"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def exception_note(exc: BaseException, error_details: bool) -> str:
    """`` (RuntimeError: text)`` to append to a message when error details are on, else ``""``
    (the exception text can carry file names and server paths)."""
    return f" ({type(exc).__name__}: {exc})" if error_details else ""


def max_cached_results(environ: Mapping[str, str] | None = None) -> int:
    """Size of the results cache from ``AQRT_MAX_CACHED_RESULTS``.

    Default :data:`DEFAULT_MAX_CACHED_RESULTS` (12, enough for a full watchlist next to the run
    being viewed); values below :data:`MIN_CACHED_RESULTS` (3) are raised to 3 and values above
    :data:`MAX_CACHED_RESULTS_CAP` (100) lowered to it; a value that is not an integer falls back
    to the default (with a warning in the log).
    """
    env = os.environ if environ is None else environ
    raw = env.get(MAX_CACHED_RESULTS_ENV)
    if raw is None or not str(raw).strip():
        return DEFAULT_MAX_CACHED_RESULTS
    try:
        value = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not an integer; using %d", MAX_CACHED_RESULTS_ENV, raw, DEFAULT_MAX_CACHED_RESULTS)
        return DEFAULT_MAX_CACHED_RESULTS
    return min(max(value, MIN_CACHED_RESULTS), MAX_CACHED_RESULTS_CAP)


def _analysis_of(ticker: str | None) -> str:
    return f"An analysis of {ticker}" if ticker else "An analysis"


def busy_text(ticker: str | None = None, then: str = "try again") -> str:
    """Plain text of a refusal while a single research job is queued or running (no internal ids)."""
    return (f"{_analysis_of(ticker)} is still running (analyses run one at a time). Wait for it to finish, then "
            f"{then}. Nothing new was started.")


def busy_response(running_job_id: str, hints: Iterable[str] = (), ticker: str | None = None) -> RunResponse:
    """The 409 ``busy`` answer to a submission while job ``running_job_id`` (of ``ticker``) is queued
    or running. The job id is in ``job_id``; the message names the ticker, not the id."""
    return RunResponse(status="busy", job_id=running_job_id, hints=[str(h) for h in hints], messages=[Message(
        kind="info", title="An analysis is already in progress", text=busy_text(ticker))])


def batch_busy_text(n_tickers: int | None = None) -> str:
    """Plain text of a refusal while a watchlist comparison of ``n_tickers`` is queued or running."""
    what = ("A comparison" if not n_tickers
            else f"A comparison of {n_tickers} ticker{'' if n_tickers == 1 else 's'}")
    return (f"{what} is still running (analyses run one at a time). Wait for it to finish, then try again. "
            "Nothing new was started.")


def batch_busy_response(batch_id: str, hints: Iterable[str] = (), n_tickers: int | None = None) -> RunResponse:
    """The 409 ``busy`` answer to ``POST /api/runs`` while watchlist batch ``batch_id`` (of
    ``n_tickers`` tickers) is queued or running. ``RunResponse`` has no ``batch_id`` field, so
    ``job_id`` is null and the message says that a comparison is running."""
    return RunResponse(status="busy", job_id=None, hints=[str(h) for h in hints], messages=[Message(
        kind="info", title="A comparison is in progress", text=batch_busy_text(n_tickers))])


def watchlist_busy_response(job_id: str | None = None, batch_id: str | None = None, ticker: str | None = None,
                            n_tickers: int | None = None) -> WatchlistResponse:
    """The 409 ``busy`` answer to ``POST /api/watchlist`` (a job of ``ticker`` or another batch of
    ``n_tickers`` is running). The ids are in ``job_id`` / ``batch_id``; the text names no id."""
    if batch_id is not None:
        return WatchlistResponse(status="busy", batch_id=batch_id, errors=[batch_busy_text(n_tickers)])
    return WatchlistResponse(status="busy", job_id=job_id, errors=[busy_text(ticker, "press Compare again")])


def describe_run(result: "ResearchResult") -> str:
    """Plain identification of a run for messages: ticker, data kind and horizon (no run id)."""
    kind = "synthetic demo data" if result.is_synthetic else "market data"
    return f"{result.ticker}, {kind}, next {int(result.config.horizon)} trading days"


def tier_message(result: "ResearchResult") -> Message | None:
    """The plain tier notice added after a finished short-history or basic analysis (never silent:
    the explanation says what is and is not included and why); ``None`` for a full analysis."""
    from src.api import tiers

    info = tiers.tier_info(result)
    if info.tier == "full":
        return None
    text = info.explanation or f"This is a {info.label.lower()} of {result.ticker}."
    return Message(kind="warning" if info.tier == "short" else "info", title=info.label, text=text)


NO_USABLE_DATA_TITLE = "No usable price data"
NO_USABLE_DATA_ADVICE = ("The listing may be delisted, or Yahoo Finance returned only incomplete bars. Check the "
                         "symbol or try again later; nothing was substituted.")


def failure_message(exc: BaseException, *, error_details: bool = False) -> Message:
    """The user-facing :class:`Message` for an exception raised by the research pipeline.

    Research errors (provider, ticker, history, data quality) carry their own plain text. Any
    other exception is unexpected: it is logged with its traceback, and the message carries the
    exception text and traceback only when ``error_details`` is on; otherwise it is
    :data:`UNEXPECTED_RUN_TEXT` with ``details=None``."""
    if isinstance(exc, DataProviderError):
        logger.warning("data provider failure: %s", exc)
        return Message(kind="error", title="The market-data provider failed", text=str(exc),
                       extra=list(PROVIDER_ADVICE))
    if isinstance(exc, TickerNotFoundError):
        return Message(kind="error", title="No data for this ticker", text=str(exc),
                       extra=["Check the symbol. VolatilityLab never substitutes a different ticker."])
    if isinstance(exc, InvalidTickerError):
        return Message(kind="error", title="Invalid ticker", text=str(exc))
    if isinstance(exc, InsufficientHistoryError):
        return Message(kind="error", title="Not enough price history", text=str(exc))
    if isinstance(exc, DataQualityError) and getattr(getattr(exc, "report", None), "n_clean", None) == 0:
        # e.g. a delisted listing whose only bars have no prices: say what the user can do
        return Message(kind="error", title=NO_USABLE_DATA_TITLE,
                       text=f"{str(exc).rstrip()} {NO_USABLE_DATA_ADVICE}")
    if isinstance(exc, ResearchError):
        return Message(kind="error", title="The research run could not be completed", text=str(exc))
    logger.error("unexpected failure in the research pipeline", exc_info=exc)
    if not error_details:
        return Message(kind="error", title="Unexpected error", text=UNEXPECTED_RUN_TEXT, details=None)
    return Message(kind="error", title="Unexpected error",
                   text=f"An unexpected error stopped the research run ({type(exc).__name__}: {exc}).",
                   details="".join(traceback.format_exception(exc)))


# ---------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------
def cache_key(config: ResearchConfig) -> str:
    """Cache key: the data mode plus the configuration hash."""
    return f"{config.data.mode}:{config.config_hash()}"


def plan_execution(action: str, key: str, cached_keys: Any) -> tuple[bool, bool]:
    """``(compute, refresh)`` for an action.

    * ``run``: compute only if no result for ``key`` is stored; never refresh the data.
    * ``retrain``: always compute; reuse cached data (``refresh=False``).
    * ``refresh``: always compute with ``refresh=True`` (download the data again).
    """
    if action == ACTION_RUN:
        return key not in cached_keys, False
    if action == ACTION_RETRAIN:
        return True, False
    if action == ACTION_REFRESH:
        return True, True
    raise ValueError(f"unknown action {action!r}")


# ---------------------------------------------------------------------------------------
# Results cache
# ---------------------------------------------------------------------------------------
@dataclass
class RunRecord:
    """A finished research run kept in memory."""

    key: str
    result: "ResearchResult"
    artifact_dir: str | None = None
    recorded_in_store: bool = False
    stored_at: str = field(default_factory=_now)
    messages: list[Message] = field(default_factory=list)


class ResultCache:
    """Thread-safe LRU of :class:`RunRecord` (at most ``max_size``) plus the active key.

    ``on_evict(record)`` is called (outside the lock) for every evicted record.
    """

    def __init__(self, max_size: int = MAX_CACHED_RESULTS,
                 on_evict: Callable[[RunRecord], None] | None = None) -> None:
        self.max_size = int(max_size)
        self._records: OrderedDict[str, RunRecord] = OrderedDict()
        self._active: str | None = None
        self._lock = threading.RLock()
        self._on_evict = on_evict

    def keys(self) -> list[str]:
        """Keys, least recently used first."""
        with self._lock:
            return list(self._records.keys())

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._records

    def records(self) -> list[RunRecord]:
        """Records, least recently used first."""
        with self._lock:
            return list(self._records.values())

    def get(self, key: str) -> RunRecord | None:
        with self._lock:
            return self._records.get(key)

    def by_run_id(self, run_id: str) -> RunRecord | None:
        with self._lock:
            for record in self._records.values():
                if record.result.run_id == run_id:
                    return record
        return None

    def store(self, record: RunRecord, activate: bool = True) -> list[RunRecord]:
        """Store ``record`` as the most recently used result and, unless ``activate`` is False, make
        it the active one (LRU eviction). Watchlist batches store with ``activate=False`` so a
        comparison never changes the run the other views show.

        A different record stored under the same key (a retrained or refreshed result) replaces the
        old one, which is then reported to ``on_evict`` like an evicted record.
        """
        evicted: list[RunRecord] = []
        with self._lock:
            replaced = self._records.get(record.key)
            if replaced is not None and replaced is not record:
                evicted.append(replaced)
            self._records[record.key] = record
            self._records.move_to_end(record.key)
            while len(self._records) > self.max_size:
                key, old = self._records.popitem(last=False)
                logger.info("evicted cached result %s (%s)", key, old.result.run_id)
                evicted.append(old)
            if activate:
                self._active = record.key
        for old in evicted:
            if self._on_evict is not None:
                try:
                    self._on_evict(old)
                except Exception:  # noqa: BLE001 - eviction bookkeeping must not break a run
                    logger.exception("eviction callback failed")
        return evicted

    def activate(self, run_id: str) -> RunRecord | None:
        """Make the stored run ``run_id`` active (and most recently used); ``None`` if not stored."""
        with self._lock:
            record = self.by_run_id(run_id)
            if record is None:
                return None
            self._records.move_to_end(record.key)
            self._active = record.key
            return record

    def active(self) -> RunRecord | None:
        with self._lock:
            return None if self._active is None else self._records.get(self._active)

    @property
    def active_key(self) -> str | None:
        with self._lock:
            return self._active if self._active in self._records else None


# ---------------------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------------------
class SingleWorkerRunner:
    """Executes submitted callables on one daemon worker thread, in order (FIFO)."""

    def __init__(self, name: str = "aqrt-research-worker") -> None:
        self._name = name
        self._queue: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def __call__(self, fn: Callable[[], None]) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
                self._thread.start()
        self._queue.put(fn)

    def _loop(self) -> None:
        while True:
            fn = self._queue.get()
            if fn is None:
                return
            try:
                fn()
            except Exception:  # noqa: BLE001 - the job function reports its own failures
                logger.exception("research job raised outside its error handling")

    def shutdown(self, timeout: float | None = 5.0) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            self._queue.put(None)
            thread.join(timeout)


def run_inline(fn: Callable[[], None]) -> None:
    """Runner that executes the job immediately in the calling thread (tests, scripts)."""
    fn()


# ---------------------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------------------
@dataclass
class _JobState:
    job_id: str
    action: str
    config: ResearchConfig
    key: str
    refresh: bool
    hints: list[str]
    status: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    run_id: str | None = None
    error: Message | None = None
    messages: list[Message] = field(default_factory=list)
    created_at: str = field(default_factory=_now)
    finished_at: str | None = None
    version: int = 0

    def to_model(self) -> Job:
        return Job(
            job_id=self.job_id, status=self.status, action=self.action, ticker=self.config.data.ticker,
            mode=self.config.data.mode, progress=self.progress, message=self.message, run_id=self.run_id,
            error=self.error, messages=list(self.messages), created_at=self.created_at,
            finished_at=self.finished_at,
        )

    @property
    def finished(self) -> bool:
        return self.status in ("succeeded", "failed")


@dataclass
class _RowState:
    """One ticker of a watchlist batch. ``values`` holds the glance-derived WatchlistRow numbers."""

    ticker: str
    config: ResearchConfig
    key: str
    hints: list[str] = field(default_factory=list)
    status: str = "pending"
    run_id: str | None = None
    error: str | None = None
    values: dict[str, Any] = field(default_factory=dict)

    def to_model(self) -> WatchlistRow:
        base: dict[str, Any] = dict.fromkeys(WatchlistRow.model_fields)
        base.update(ticker=self.ticker, status=self.status, run_id=self.run_id, error=self.error,
                    is_synthetic=self.config.data.mode == "synthetic")
        base.update({k: v for k, v in self.values.items() if k in WatchlistRow.model_fields})
        return WatchlistRow.model_validate(base)


@dataclass
class _BatchState:
    batch_id: str
    horizon: int
    mode: str
    rows: list[_RowState]
    status: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    created_at: str = field(default_factory=_now)
    finished_at: str | None = None
    version: int = 0

    def to_model(self) -> WatchlistBatch:
        return WatchlistBatch(batch_id=self.batch_id, status=self.status, horizon=self.horizon, mode=self.mode,
                              progress=self.progress, message=self.message, created_at=self.created_at,
                              finished_at=self.finished_at, rows=[r.to_model() for r in self.rows])

    @property
    def finished(self) -> bool:
        return self.status in ("done", "failed")


def row_error_text(message: Message, hints: Iterable[str] = ()) -> str:
    """A failed row's plain reason: the failure title and text, the first piece of advice and hints.

    The title is left out when the text already starts with it ("Not enough price history for
    XAIW: ..." is not prefixed with "Not enough price history: ")."""
    text = message.text or ""
    head = text if (not message.title or text.startswith(message.title)) else f"{message.title}: {text}"
    parts = [head]
    parts += list(message.extra[:1]) + [str(h) for h in hints]
    return " ".join(p.strip() for p in parts if p and p.strip())


class JobManager:
    """Submits research jobs, tracks their progress and owns the results cache."""

    def __init__(self, settings: "Settings", cache: ResultCache | None = None, runner: JobRunner | None = None,
                 pipeline_fn: PipelineFn | None = None, max_jobs: int = MAX_JOBS,
                 max_batches: int = MAX_BATCHES) -> None:
        self.settings = settings
        #: Show exception texts and tracebacks to the browser (``AQRT_ERROR_DETAILS``; off by default).
        self.error_details = bool(getattr(settings, "error_details", False))
        self.cache = cache if cache is not None else ResultCache()
        self._runner: JobRunner = runner if runner is not None else SingleWorkerRunner()
        self._pipeline_fn = pipeline_fn
        self._max_jobs = int(max_jobs)
        self._max_batches = int(max_batches)
        self._jobs: OrderedDict[str, _JobState] = OrderedDict()
        self._batches: OrderedDict[str, _BatchState] = OrderedDict()
        self._lock = threading.RLock()
        self._busy: str | None = None
        self._busy_batch: str | None = None
        self.pipeline_calls = 0

    # -- queries --------------------------------------------------------------------------
    def busy_batch_id(self) -> str | None:
        """The watchlist batch that is queued or running, if any."""
        with self._lock:
            return self._busy_batch

    def get_batch(self, batch_id: str) -> WatchlistBatch | None:
        with self._lock:
            batch = self._batches.get(batch_id)
            return None if batch is None else batch.to_model()

    def batch_snapshot(self, batch_id: str) -> tuple[int, WatchlistBatch, bool] | None:
        """``(version, batch, finished)`` read atomically; ``None`` for an unknown batch."""
        with self._lock:
            batch = self._batches.get(batch_id)
            if batch is None:
                return None
            return batch.version, batch.to_model(), batch.finished

    def watchlist_index(self) -> WatchlistIndex:
        """The queued/running batch (if any) and the other kept batches, newest first."""
        with self._lock:
            active = self._batches.get(self._busy_batch) if self._busy_batch is not None else None
            recent = [b.to_model() for b in reversed(self._batches.values()) if b is not active]
            return WatchlistIndex(active=None if active is None else active.to_model(), recent=recent)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else job.to_model()

    def snapshot(self, job_id: str) -> tuple[int, Job, bool] | None:
        """``(version, job, finished)`` read atomically; ``None`` for an unknown job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return job.version, job.to_model(), job.finished

    def busy_job_id(self) -> str | None:
        with self._lock:
            return self._busy

    def job_ticker(self, job_id: str | None) -> str | None:
        """The ticker of job ``job_id`` (``None`` for an unknown job), for plain busy messages."""
        with self._lock:
            job = self._jobs.get(job_id) if job_id is not None else None
            return None if job is None else str(job.config.data.ticker)

    def batch_size(self, batch_id: str | None) -> int | None:
        """The number of tickers of batch ``batch_id`` (``None`` for an unknown batch)."""
        with self._lock:
            batch = self._batches.get(batch_id) if batch_id is not None else None
            return None if batch is None else len(batch.rows)

    def jobs(self) -> list[Job]:
        with self._lock:
            return [j.to_model() for j in self._jobs.values()]

    def shutdown(self, timeout: float | None = 1.0) -> None:
        """Stop the worker thread (a running job is not interrupted; the thread is a daemon)."""
        stop = getattr(self._runner, "shutdown", None)
        if callable(stop):
            stop(timeout)

    # -- submission -----------------------------------------------------------------------
    def submit(self, config: ResearchConfig, action: str, hints: Iterable[str] = ()) -> tuple[int, RunResponse]:
        """Carry out ``action`` for ``config``: reuse a stored result (200 ``cached``), start a job
        (202 ``queued``) or refuse because a job is already running (409 ``busy``)."""
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}; expected one of {ACTIONS}")
        hints = [str(h) for h in hints]
        key = cache_key(config)
        with self._lock:
            if self._busy is not None:
                return 409, busy_response(self._busy, hints, ticker=self.job_ticker(self._busy))
            if self._busy_batch is not None:
                return 409, batch_busy_response(self._busy_batch, hints, n_tickers=self.batch_size(self._busy_batch))
            compute, refresh = plan_execution(action, key, self.cache.keys())
            if not compute:
                record = self.cache.get(key)
                if record is not None:
                    self.cache.store(record)
                    messages = [Message(
                        kind="info",
                        text=(f"Showing the stored result for these identical settings ({describe_run(record.result)}); "
                              "nothing was recomputed. To recompute it, open More settings and press “Retrain "
                              "models”, or “Refresh data” to download the data again first."))]
                    messages += [Message(kind="info", text=h) for h in hints
                                 if not any(h in m.text for m in messages)]
                    record.messages = messages
                    return 200, RunResponse(status="cached", run_id=record.result.run_id, hints=hints,
                                            messages=messages)
                compute, refresh = True, False  # evicted between the check and the lookup
            job = _JobState(job_id=uuid.uuid4().hex[:12], action=action, config=config, key=key, refresh=refresh,
                            hints=hints)
            self._jobs[job.job_id] = job
            self._prune_jobs()
            self._busy = job.job_id
            response = RunResponse(status="queued", job_id=job.job_id, hints=hints)
        try:
            self._runner(lambda: self._execute(job))
        except Exception as exc:  # noqa: BLE001 - e.g. the worker thread could not start
            logger.exception("could not start research job %s", job.job_id)
            if self.error_details:
                error = Message(kind="error", title="Unexpected error",
                                text=f"The research job could not be started ({type(exc).__name__}: {exc}).",
                                details=traceback.format_exc())
            else:
                error = Message(kind="error", title="Unexpected error", text=UNEXPECTED_START_TEXT, details=None)
            self._finish(job, error=error)
        return 202, response

    def _prune_jobs(self) -> None:
        while len(self._jobs) > self._max_jobs:
            for job_id, job in self._jobs.items():
                if job.finished:
                    del self._jobs[job_id]
                    break
            else:
                return

    # -- execution ------------------------------------------------------------------------
    def _update(self, job: _JobState, **changes: Any) -> None:
        with self._lock:
            for name, value in changes.items():
                setattr(job, name, value)
            job.version += 1

    def _finish(self, job: _JobState, error: Message | None = None, run_id: str | None = None,
                messages: list[Message] | None = None) -> None:
        with self._lock:
            job.status = "failed" if error is not None else "succeeded"
            job.error = error
            job.run_id = run_id
            job.messages = list(messages or [])
            job.finished_at = _now()
            if error is None:
                job.progress = 1.0
                job.message = f"Research complete: {run_id}"
            else:
                job.message = "Research run failed"
            job.version += 1
            if self._busy == job.job_id:
                self._busy = None

    def _pipeline(self) -> PipelineFn:
        # Looked up at call time so tests can substitute src.pipeline.run_research.
        return self._pipeline_fn if self._pipeline_fn is not None else pipeline_module.run_research

    def _execute(self, job: _JobState) -> None:
        try:
            self._execute_inner(job)
        except Exception as exc:  # noqa: BLE001 - a job must never stay "running"
            logger.exception("research job %s failed outside the pipeline", job.job_id)
            if self.error_details:
                error = Message(kind="error", title="Unexpected error",
                                text=f"An unexpected error stopped the research run ({type(exc).__name__}: {exc}).",
                                details=traceback.format_exc())
            else:
                error = Message(kind="error", title="Unexpected error", text=UNEXPECTED_RUN_TEXT, details=None)
            self._finish(job, error=error)

    def _execute_inner(self, job: _JobState) -> None:
        config = job.config
        what = "synthetic demo data" if config.data.mode == "synthetic" else "market data"
        verb = "Downloading fresh data and running" if job.refresh else "Running"
        self._update(job, status="running", progress=0.0,
                     message=f"{verb} research for {config.data.ticker} ({what})…")
        previous = self.cache.active()
        cache = ParquetCache(self.settings.cache_dir) if config.data.mode == "market" else None

        def progress(frac: float, msg: str) -> None:
            try:
                value = min(max(float(frac), 0.0), 1.0)
            except (TypeError, ValueError):
                value = job.progress
            self._update(job, progress=value, message=str(msg))

        with self._lock:
            self.pipeline_calls += 1
        result = None
        error: Message | None = None
        try:
            result = self._pipeline()(config, cache=cache, refresh=job.refresh, progress=progress)
        except Exception as exc:  # noqa: BLE001 - reported to the user (details only with AQRT_ERROR_DETAILS)
            error = failure_message(exc, error_details=self.error_details)

        if result is None:
            messages: list[Message] = []
            if previous is not None:
                messages.append(Message(kind="info", text=(
                    f"The views still show the previous analysis ({describe_run(previous.result)}).")))
            self._finish(job, error=error or Message(kind="error", title="Unexpected error",
                                                     text="The research pipeline returned no result."),
                         messages=messages)
            return

        messages = []
        record = RunRecord(key=job.key, result=result)
        self._update(job, progress=1.0, message="Saving artifacts and recording the run")
        persist(record, self.settings, messages)
        timing = result.timings.get("total_s") if isinstance(result.timings, dict) else None
        done = (f"{result.ticker} analysis finished" + (f" in {timing:.1f} s" if timing else "")
                + f" (run {result.run_id}).")
        if job.action == ACTION_REFRESH and config.data.mode == "synthetic":
            done += " Synthetic data are generated deterministically, so refreshing regenerated the same series."
        messages.insert(0, Message(kind="success", text=done))
        notice = tier_message(result)
        if notice is not None:
            messages.insert(1, notice)
        messages += [Message(kind="info", text=h) for h in job.hints if not any(h in m.text for m in messages)]
        record.messages = list(messages)
        self.cache.store(record)
        self._finish(job, run_id=result.run_id, messages=messages)

    # -- watchlist batches ----------------------------------------------------------------
    def submit_batch(self, rows: Iterable[tuple[str, ResearchConfig, Iterable[str]]], horizon: int,
                     mode: str) -> tuple[int, WatchlistResponse]:
        """Queue a watchlist batch of ``(ticker, config, hints)`` rows (202 ``queued``) or refuse
        because a job or another batch is queued or running (409 ``busy``)."""
        states = [_RowState(ticker=t, config=c, key=cache_key(c), hints=[str(h) for h in hints])
                  for t, c, hints in rows]
        if not states:
            raise ValueError("a watchlist batch needs at least one ticker")
        with self._lock:
            if self._busy is not None:
                return 409, watchlist_busy_response(job_id=self._busy, ticker=self.job_ticker(self._busy))
            if self._busy_batch is not None:
                return 409, watchlist_busy_response(batch_id=self._busy_batch,
                                                    n_tickers=self.batch_size(self._busy_batch))
            batch = _BatchState(batch_id=uuid.uuid4().hex[:12], horizon=int(horizon), mode=str(mode), rows=states)
            self._batches[batch.batch_id] = batch
            self._prune_batches()
            self._busy_batch = batch.batch_id
            response = WatchlistResponse(status="queued", batch_id=batch.batch_id)
        try:
            self._runner(lambda: self._execute_batch(batch))
        except Exception as exc:  # noqa: BLE001 - e.g. the worker thread could not start
            logger.exception("could not start watchlist batch %s", batch.batch_id)
            self._finish_batch(batch, failed=True, message=(
                f"The comparison could not be started ({type(exc).__name__}: {exc})." if self.error_details
                else UNEXPECTED_BATCH_START_TEXT))
        return 202, response

    def _prune_batches(self) -> None:
        while len(self._batches) > self._max_batches:
            for batch_id, batch in self._batches.items():
                if batch.finished:
                    del self._batches[batch_id]
                    break
            else:
                return

    def _update_batch(self, batch: _BatchState, row: _RowState | None = None,
                      row_changes: Mapping[str, Any] | None = None, **changes: Any) -> None:
        with self._lock:
            if row is not None:
                for name, value in dict(row_changes or {}).items():
                    setattr(row, name, value)
            for name, value in changes.items():
                setattr(batch, name, value)
            batch.version += 1

    def _finish_batch(self, batch: _BatchState, failed: bool, message: str) -> None:
        with self._lock:
            for row in batch.rows:
                if row.status in ("pending", "running"):
                    row.status = "failed"
                    row.error = row.error or "Not analysed: the comparison stopped before this ticker."
            batch.status = "failed" if failed else "done"
            batch.message = message
            batch.finished_at = _now()
            if not failed:
                batch.progress = 1.0
            batch.version += 1
            if self._busy_batch == batch.batch_id:
                self._busy_batch = None

    def _execute_batch(self, batch: _BatchState) -> None:
        try:
            self._execute_batch_inner(batch)
        except Exception as exc:  # noqa: BLE001 - a batch must never stay "running"
            logger.exception("watchlist batch %s failed outside the pipeline", batch.batch_id)
            self._finish_batch(batch, failed=True, message=(
                f"An unexpected error stopped the comparison ({type(exc).__name__}: {exc})." if self.error_details
                else UNEXPECTED_BATCH_TEXT))

    def _execute_batch_inner(self, batch: _BatchState) -> None:
        from src.api.watchlist import row_values

        n = len(batch.rows)
        what = "synthetic demo data" if batch.mode == "synthetic" else "market data"
        self._update_batch(batch, status="running", progress=0.0,
                           message=f"Comparing {n} ticker{'s' if n != 1 else ''} ({what}), one at a time…")
        for i, row in enumerate(batch.rows):
            label = f"{row.ticker} ({i + 1} of {n})"
            self._update_batch(batch, row, {"status": "running"}, progress=i / n, message=f"{label}: starting")
            compute, _ = plan_execution(ACTION_RUN, row.key, self.cache.keys())
            record = None if compute else self.cache.get(row.key)
            if record is not None:
                self.cache.store(record, activate=False)  # reuse: most recently used, not active
            else:
                record = self._run_row(batch, row, i, n, label)
                if record is None:
                    continue
            try:
                values = row_values(record.result, batch.horizon)
            except Exception as exc:  # noqa: BLE001 - the run exists; say why the row has no numbers
                logger.exception("could not summarise run %s for batch %s", record.result.run_id, batch.batch_id)
                self._update_batch(batch, row, {"status": "failed", "run_id": record.result.run_id, "error": (
                    "The analysis finished, but its summary could not be built"
                    f"{exception_note(exc, self.error_details)}. Open the run to see the full analysis.")},
                    progress=(i + 1) / n)
                continue
            self._update_batch(batch, row, {"status": "done", "run_id": record.result.run_id, "values": values,
                                            "error": None}, progress=(i + 1) / n, message=f"{label}: done")
        done = sum(r.status == "done" for r in batch.rows)
        failed = n - done
        summary = f"Compared {n} ticker{'s' if n != 1 else ''}: {done} done"
        summary += f", {failed} failed." if failed else "."
        self._finish_batch(batch, failed=done == 0, message=summary)

    def _run_row(self, batch: _BatchState, row: _RowState, i: int, n: int, label: str) -> RunRecord | None:
        """Run the pipeline for one row (``run`` semantics); a failure marks the row and returns None."""
        config = row.config
        cache = ParquetCache(self.settings.cache_dir) if config.data.mode == "market" else None

        def progress(frac: float, msg: str) -> None:
            try:
                value = min(max(float(frac), 0.0), 1.0)
            except (TypeError, ValueError):
                value = 0.0
            self._update_batch(batch, progress=(i + value) / n, message=f"{label}: {msg}")

        with self._lock:
            self.pipeline_calls += 1
        try:
            result = self._pipeline()(config, cache=cache, refresh=False, progress=progress)
        except Exception as exc:  # noqa: BLE001 - becomes a failed row; the batch continues
            error = failure_message(exc, error_details=self.error_details)
            self._update_batch(batch, row, {"status": "failed", "error": row_error_text(error, row.hints)},
                               progress=(i + 1) / n, message=f"{label}: failed")
            return None
        if result is None:
            self._update_batch(batch, row, {"status": "failed", "error": "The research pipeline returned no result."},
                               progress=(i + 1) / n, message=f"{label}: failed")
            return None
        record = RunRecord(key=row.key, result=result)
        messages: list[Message] = []
        persist(record, self.settings, messages)
        timing = result.timings.get("total_s") if isinstance(result.timings, dict) else None
        n = len(batch.rows)
        messages.insert(0, Message(kind="success", text=(
            f"{result.ticker} analysis finished" + (f" in {timing:.1f} s" if timing else "")
            + f" (run {result.run_id}) as part of a comparison of {n} ticker{'' if n == 1 else 's'}.")))
        notice = tier_message(result)
        if notice is not None:
            messages.insert(1, notice)
        record.messages = messages
        self.cache.store(record, activate=False)
        return record


def persist(record: RunRecord, settings: "Settings", messages: list[Message]) -> None:
    """Write the run's artifacts and record it in the experiment store (warnings on failure).

    The warnings name the folder, the store file and the exception only with error details on
    (``settings.error_details``): those are server paths. The log always has them."""
    from src.reporting.artifacts import save_run_artifacts
    from src.reporting.store import ExperimentStore

    result = record.result
    details = bool(getattr(settings, "error_details", False))
    try:
        record.artifact_dir = str(save_run_artifacts(result, settings.artifact_dir))
    except Exception as exc:  # noqa: BLE001 - a disk problem must not hide the results
        logger.exception("could not write artifacts of run %s", result.run_id)
        where = f" to {settings.artifact_dir}{exception_note(exc, True)}" if details else " on the server"
        messages.append(Message(kind="warning", text=(
            f"The run finished, but its artifacts could not be written{where}. The downloads in Notes & downloads "
            "still work.")))
    try:
        ExperimentStore(settings.experiment_db).record_run(result.manifest)
        record.recorded_in_store = True
    except Exception as exc:  # noqa: BLE001
        logger.exception("could not record run %s in the experiment store", result.run_id)
        where = f" {settings.experiment_db}{exception_note(exc, True)}" if details else ""
        messages.append(Message(kind="warning", text=(
            f"The run finished, but it could not be recorded in the experiment store{where}.")))


__all__ = [
    "ACTIONS",
    "ACTION_REFRESH",
    "ACTION_RETRAIN",
    "ACTION_RUN",
    "DEFAULT_MAX_CACHED_RESULTS",
    "JobManager",
    "MAX_BATCHES",
    "MAX_CACHED_RESULTS",
    "MAX_CACHED_RESULTS_CAP",
    "MAX_JOBS",
    "MAX_WATCHLIST_TICKERS",
    "MIN_CACHED_RESULTS",
    "NO_USABLE_DATA_ADVICE",
    "NO_USABLE_DATA_TITLE",
    "PROVIDER_ADVICE",
    "ResultCache",
    "RunRecord",
    "SingleWorkerRunner",
    "UNEXPECTED_BATCH_START_TEXT",
    "UNEXPECTED_BATCH_TEXT",
    "UNEXPECTED_RUN_TEXT",
    "UNEXPECTED_START_TEXT",
    "batch_busy_response",
    "batch_busy_text",
    "busy_response",
    "busy_text",
    "cache_key",
    "describe_run",
    "exception_note",
    "failure_message",
    "max_cached_results",
    "persist",
    "plan_execution",
    "row_error_text",
    "run_inline",
    "tier_message",
    "watchlist_busy_response",
]
