"""FastAPI application: JSON API under ``/api`` plus the built frontend (``web/dist``).

``create_app(settings=None, *, job_runner=None, pipeline_fn=None, dist_dir=None)`` builds an
independent app (its own results cache and job manager), so tests can inject temporary
directories, a synchronous job runner (:func:`src.api.jobs.run_inline`) or a stub pipeline.

Error contract
--------------
``POST /api/runs`` answers with a :class:`~src.api.models.RunResponse` for 200/202/409/422 and
``POST /api/watchlist`` with a :class:`~src.api.models.WatchlistResponse` for 202/409/422. Every
other non-2xx response is an :class:`~src.api.models.ApiError` ``{status, error: Message}``:
unknown routes and runs are 404, invalid query parameters 400, unexpected failures 500. An
unexpected failure is logged with its traceback; the answer carries the exception text and the
traceback (``error.details``) only with ``AQRT_ERROR_DETAILS`` on
(:attr:`src.settings.Settings.error_details`), otherwise a plain text with ``details: null``, so
the public site never shows server paths.

Payloads
--------
View payloads, charts, scenes and exports are pure functions of a cached ResearchResult. Each
is validated once against its Pydantic model when built, serialised, and kept in a small LRU
keyed by ``(run_id, kind, parameters)``; entries of a run are dropped when the run leaves the
results cache. Charts are ``fig.to_json()`` verbatim.

Analysis tiers
--------------
A run is a full, short-history or basic analysis (:mod:`src.api.tiers`). ``RunHeader`` carries
the tier and ``available_views``; a view, chart, scene or export the run's tier does not have is
a 404 ``ApiError`` whose message (kind ``"info"``, title "Not available in this analysis") says
in plain words what is missing and why, with the tier explanation in ``error.extra``. That check
comes before any parameter check, so e.g. ``/forecasts?horizon=7`` of a basic analysis is a 404,
not a 400.

Symbol search
-------------
``GET /api/tickers/search`` (:mod:`src.api.search`): built-in list first, then Yahoo Finance's
search (stocks and ETFs only), never blocking a download for more than about two seconds.

Visitor limits
--------------
:mod:`src.api.ratelimit` (``AQRT_RATE_LIMITS``): research runs that would compute, comparisons
that would compute and symbol searches by public visitors are token-bucket limited; over the
limit the answer is a 429 ``ApiError`` with ``Retry-After`` (also for ``POST /api/runs`` and
``POST /api/watchlist``). Reusing a stored result is free; reads are never limited.
"""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Body, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.gzip import GZipMiddleware

from src.api import __version__, charts, downloads, forms, scenes, tiers, views, watchlist
from src.api.search import DEFAULT_LIMIT, MAX_LIMIT, SearchQueryError, TickerSearch
from src.api.jobs import (
    JobManager,
    JobRunner,
    PipelineFn,
    ResultCache,
    RunRecord,
    batch_busy_response,
    busy_response,
    cache_key,
    describe_run,
    max_cached_results,
    plan_execution,
    watchlist_busy_response,
)
from src.api.ratelimit import RateLimitConfig, RateLimiter, too_many_requests
from src.api.models import (
    ApiError,
    BacktestView,
    ForecastsView,
    GlanceView,
    Health,
    ImportanceView,
    Job,
    Message,
    Meta,
    NotesView,
    OverviewView,
    RegimeSpaceScene,
    RegimesView,
    RunHeader,
    RunRequest,
    RunResponse,
    RunsIndex,
    TickerSearchResponse,
    TickerValidation,
    TradeLog,
    VolatilityLandscapeScene,
    WatchlistBatch,
    WatchlistIndex,
    WatchlistRequest,
    WatchlistResponse,
)
from src.config import load_default_config
from src.settings import PROJECT_ROOT, Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_DIST_DIR = PROJECT_ROOT / "web" / "dist"
SSE_POLL_S = 0.1
SSE_HEARTBEAT_S = 10.0
PAYLOAD_CACHE_SIZE = 256
IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
NO_CACHE = "no-cache"
#: The text of a 500 when error details are off (the default): no exception text, no paths.
UNEXPECTED_REQUEST_TEXT = "The server could not complete this request. The error was logged on the server."
#: OpenAPI entry of the visitor-limit answer (src/api/ratelimit.py) of the limited endpoints.
LIMITED_RESPONSE: dict[int | str, dict[str, Any]] = {429: {
    "model": ApiError, "description": "Visitor limit of the public site reached: nothing was started; the "
                                      "`Retry-After` header gives the wait in seconds."}}
STATIC_MEDIA_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".json": "application/json",
    ".map": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif", ".ico": "image/x-icon",
    ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf", ".otf": "font/otf",
    ".txt": "text/plain; charset=utf-8", ".wasm": "application/wasm", ".webmanifest": "application/manifest+json",
}
NOT_BUILT_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VolatilityLab</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #121417; color: #E6E8EB; font: 16px/1.5 "Segoe UI", system-ui, sans-serif; }
  main { max-width: 42rem; margin: 0 auto; padding: 48px 16px; }
  h1 { font-size: 24px; font-weight: 600; margin: 0 0 12px; }
  p { color: #9AA3AE; }
  code, pre { font-family: Consolas, "Cascadia Mono", monospace; color: #E6E8EB; }
  pre { background: #1A1D22; border: 1px solid #2D323A; border-radius: 8px; padding: 12px 16px; overflow-x: auto; }
  a { color: #8FE3DA; }
</style>
</head>
<body>
<main>
<h1>The frontend has not been built yet</h1>
<p>The API is running (see <a href="/api/health">/api/health</a> and <a href="/docs">/docs</a>), but the web
interface in <code>web/dist</code> was not found. Build it once with Node.js 22 or later:</p>
<pre>npm --prefix web ci
npm --prefix web run build</pre>
<p>Then reload this page. For development, run <code>npm --prefix web run dev</code> instead; it proxies
<code>/api</code> to this server.</p>
<p>Research and education only. Not investment advice. End-of-day data, not live prices.</p>
</main>
</body>
</html>
"""


class ApiProblem(Exception):
    """Raise inside an endpoint to answer with an :class:`ApiError` body."""

    def __init__(self, status: int, title: str, text: str, details: str | None = None,
                 kind: Literal["info", "warning", "error"] = "error", extra: list[str] | None = None) -> None:
        super().__init__(text)
        self.status = int(status)
        self.title = title
        self.text = text
        self.details = details
        self.kind = kind
        self.extra = list(extra or [])


def error_response(status: int, title: str, text: str, details: str | None = None,
                   kind: Literal["info", "warning", "error"] = "error", extra: list[str] | None = None) -> JSONResponse:
    body = ApiError(status=status, error=Message(kind=kind, title=title, text=text, details=details,
                                                 extra=list(extra or [])))
    return JSONResponse(status_code=status, content=body.model_dump(mode="json"))


def unavailable(result: Any, reason: str) -> ApiProblem:
    """The 404 for a view, chart, scene or export the run's analysis tier does not have."""
    return ApiProblem(404, tiers.UNAVAILABLE_TITLE, reason, kind="info", extra=tiers.explanation_extra(result))


def json_bytes_response(data: bytes, status: int = 200) -> Response:
    return Response(content=data, status_code=status, media_type="application/json")


class PayloadCache:
    """Thread-safe LRU of serialised payloads keyed by ``(run_id, kind, key)``."""

    def __init__(self, max_entries: int = PAYLOAD_CACHE_SIZE) -> None:
        self.max_entries = int(max_entries)
        self._data: OrderedDict[tuple[str, str, Any], bytes] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get_or_build(self, run_id: str, kind: str, key: Any, build: Callable[[], bytes]) -> bytes:
        k = (run_id, kind, key)
        with self._lock:
            if k in self._data:
                self._data.move_to_end(k)
                self.hits += 1
                return self._data[k]
            self.misses += 1
        data = build()
        with self._lock:
            self._data[k] = data
            self._data.move_to_end(k)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
        return data

    def drop_run(self, run_id: str) -> None:
        with self._lock:
            for k in [k for k in self._data if k[0] == run_id]:
                del self._data[k]

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def _validation_messages(exc: RequestValidationError | ValidationError) -> list[str]:
    out = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", ()) if p not in ("query", "path", "body")]
        name = ".".join(loc) or "request"
        out.append(f"Invalid value for '{name}': {err.get('msg', 'invalid value')}.")
    return out


def _is_run_submission(request: Request) -> bool:
    return request.method == "POST" and request.url.path.rstrip("/") == "/api/runs"


def _is_watchlist_submission(request: Request) -> bool:
    return request.method == "POST" and request.url.path.rstrip("/") == "/api/watchlist"


def create_app(settings: Settings | None = None, *, job_runner: JobRunner | None = None,
               pipeline_fn: PipelineFn | None = None, dist_dir: str | Path | None = None,
               max_cached: int | None = None, ticker_search: TickerSearch | None = None,
               rate_limiter: RateLimiter | None = None) -> FastAPI:
    """Build the application. ``job_runner`` executes research jobs and watchlist batches (default:
    one worker thread); ``pipeline_fn`` replaces ``src.pipeline.run_research`` (default: looked up at
    call time); ``dist_dir`` is the built frontend (default ``web/dist``); ``max_cached`` is the size
    of the results cache (default: ``AQRT_MAX_CACHED_RESULTS``, see
    :func:`src.api.jobs.max_cached_results`); ``ticker_search`` is the symbol search service (default:
    a new :class:`~src.api.search.TickerSearch` with its own cache); ``rate_limiter`` holds the visitor
    limits (default: :class:`~src.api.ratelimit.RateLimiter` for ``settings.rate_limits`` and the
    ``AQRT_LIMIT_*`` variables)."""
    settings = settings or get_settings()
    error_details = bool(getattr(settings, "error_details", False))
    searcher = ticker_search if ticker_search is not None else TickerSearch()
    limiter = rate_limiter if rate_limiter is not None else RateLimiter(
        RateLimitConfig.from_env(getattr(settings, "rate_limits", None)))
    payloads = PayloadCache()
    size = max_cached_results() if max_cached is None else int(max_cached)
    cache = ResultCache(max_size=size, on_evict=lambda record: payloads.drop_run(record.result.run_id))
    manager = JobManager(settings, cache=cache, runner=job_runner, pipeline_fn=pipeline_fn)
    dist = Path(dist_dir) if dist_dir is not None else DEFAULT_DIST_DIR

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.shutdown()

    app = FastAPI(title=f"{forms.APP_NAME} API", version=__version__, lifespan=lifespan,
                  description=(f"JSON API of {forms.APP_NAME}. Research and education only; not "
                               "investment advice. End-of-day data, not live prices."))
    app.state.settings = settings
    app.state.jobs = manager
    app.state.cache = cache
    app.state.payloads = payloads
    app.state.ticker_search = searcher
    app.state.rate_limiter = limiter
    app.state.dist_dir = dist
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    def frontend_built() -> bool:
        return (dist / "index.html").is_file()

    # -- error handlers -------------------------------------------------------------------
    @app.exception_handler(ApiProblem)
    async def _api_problem(request: Request, exc: ApiProblem) -> JSONResponse:
        return error_response(exc.status, exc.title, exc.text, exc.details, exc.kind, exc.extra)

    @app.exception_handler(charts.ChartError)
    async def _chart_error(request: Request, exc: charts.ChartError) -> JSONResponse:
        kind = exc.kind if exc.kind in ("info", "warning", "error") else "error"
        return error_response(exc.status, exc.title, exc.text, kind=kind, extra=exc.extra)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        titles = {404: "Not found", 405: "Method not allowed"}
        text = str(exc.detail) if exc.detail else titles.get(exc.status_code, "Request failed")
        if exc.status_code == 404 and text == "Not Found":
            text = f"There is nothing at {request.url.path}."
        return error_response(exc.status_code, titles.get(exc.status_code, "Request failed"), text)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        if _is_run_submission(request):
            body = RunResponse(status="invalid", errors=forms.field_errors_from_validation(exc))
            return JSONResponse(status_code=422, content=body.model_dump(mode="json"))
        if _is_watchlist_submission(request):
            body = WatchlistResponse(status="invalid", errors=watchlist.request_errors(exc))
            return JSONResponse(status_code=422, content=body.model_dump(mode="json"))
        return error_response(400, "Invalid request", " ".join(_validation_messages(exc)))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        if not error_details:
            return error_response(500, "Unexpected server error", UNEXPECTED_REQUEST_TEXT)
        return error_response(500, "Unexpected server error",
                              f"The server could not complete this request ({type(exc).__name__}: {exc}).",
                              details="".join(traceback.format_exception(exc)))

    # -- helpers --------------------------------------------------------------------------
    def record_or_404(run_id: str) -> RunRecord:
        record = cache.by_run_id(run_id)
        if record is None:
            raise ApiProblem(404, "Run not available", (
                f"This analysis is no longer loaded: the server keeps the {cache.max_size} most recent results. It is "
                "still listed in Notes & downloads and its files are in the artifacts folder. Press Analyse with the "
                "same settings to recompute it (identical numbers)."))
        return record

    def horizon_or_400(record: RunRecord, horizon: int | None) -> int:
        """The requested horizon (default: the run's selected one) if the run computed it."""
        result = record.result
        h = int(result.config.horizon if horizon is None else horizon)
        available = tiers.computed_horizons(result)
        if h not in available:
            raise ApiProblem(400, "Invalid request", (
                f"Horizon {h} was not computed in run {result.run_id} (available: "
                f"{', '.join(map(str, available))})."))
        return h

    def view_or_404(record: RunRecord, view: str) -> None:
        """404 with the plain reason when the run's analysis tier has no content for ``view``."""
        reason = tiers.view_unavailable(record.result, view)
        if reason is not None:
            raise unavailable(record.result, reason)

    def model_payload(record: RunRecord, kind: str, key: Any, build: Callable[[], Any]) -> Response:
        data = payloads.get_or_build(record.result.run_id, kind, key,
                                     lambda: build().model_dump_json().encode("utf-8"))
        return json_bytes_response(data)

    def sse_response(snapshot: Callable[[], tuple[int, Any, bool] | None], request: Request) -> StreamingResponse:
        """Server-Sent Events: ``data: <model JSON>`` on every change of ``snapshot()`` (``(version, model,
        finished)``) until it reports finished; ``: keepalive`` comments every ~10 s without changes."""

        async def stream():
            last_version = -1
            last_sent = time.monotonic()
            while True:
                snap = snapshot()
                if snap is None:
                    return
                version, model, finished = snap
                now = time.monotonic()
                if version != last_version:
                    last_version = version
                    last_sent = now
                    yield f"data: {model.model_dump_json()}\n\n"
                    if finished:
                        return
                elif now - last_sent >= SSE_HEARTBEAT_S:
                    last_sent = now
                    yield ": keepalive\n\n"
                if await request.is_disconnected():
                    return
                await asyncio.sleep(SSE_POLL_S)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # -- health, meta, tickers ------------------------------------------------------------
    @app.get("/api/health", response_model=Health, tags=["meta"])
    def health() -> Health:
        return Health(status="ok", version=__version__, frontend_built=frontend_built())

    @app.get("/api/meta", response_model=Meta, tags=["meta"])
    def meta() -> Response:
        payload = forms.meta_payload(settings.default_mode, frontend_built(), base=load_default_config())
        return json_bytes_response(payload.model_dump_json().encode("utf-8"))

    @app.get("/api/tickers/validate", response_model=TickerValidation, tags=["meta"])
    def validate_ticker(symbol: str = Query("", max_length=64)) -> TickerValidation:
        return forms.validate_ticker(symbol)

    @app.get("/api/tickers/search", response_model=TickerSearchResponse, tags=["meta"], responses=LIMITED_RESPONSE)
    def search_tickers(http_request: Request,
                       q: str = Query(..., max_length=200, description="Company name or symbol (1-40 characters)"),
                       limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT)) -> TickerSearchResponse | Response:
        decision = limiter.acquire(limiter.search_charges(limiter.visitor(http_request)))
        if not decision.allowed:
            return too_many_requests(decision, "search")
        try:
            return searcher.search(q, limit)
        except SearchQueryError as exc:
            raise ApiProblem(400, "Invalid request", str(exc)) from exc

    # -- runs and jobs --------------------------------------------------------------------
    @app.post("/api/runs", response_model=RunResponse, tags=["runs"],
              responses={200: {"model": RunResponse}, 202: {"model": RunResponse}, 409: {"model": RunResponse},
                         422: {"model": RunResponse}, **LIMITED_RESPONSE},
              openapi_extra={"requestBody": {"content": {"application/json": {
                  "schema": RunRequest.model_json_schema()}},
                  "required": True}})
    def submit_run(http_request: Request, payload: Any = Body(default=None)) -> JSONResponse:
        def reply(status: int, body: RunResponse) -> JSONResponse:
            return JSONResponse(status_code=status, content=body.model_dump(mode="json"))

        def invalid(errors: list[str], hints: list[str] | None = None) -> JSONResponse:
            messages = []
            previous = cache.active()
            if previous is not None:
                messages.append(Message(kind="info", text=(
                    f"Nothing was run. The views still show the previous analysis ({describe_run(previous.result)}).")))
            return reply(422, RunResponse(status="invalid", errors=errors, hints=list(hints or []), messages=messages))

        try:
            request = RunRequest.model_validate(payload if payload is not None else {})
        except ValidationError as exc:
            return invalid(forms.field_errors_from_validation(exc))
        running = manager.busy_job_id()
        if running is not None:
            # Fast path: nothing can start while a job runs, so answer before any further work.
            # (manager.submit checks again under its lock, so a race still ends in a 409.)
            return reply(409, busy_response(running, ticker=manager.job_ticker(running)))
        batch = manager.busy_batch_id()
        if batch is not None:  # a watchlist comparison uses the same single worker
            return reply(409, batch_busy_response(batch, n_tickers=manager.batch_size(batch)))
        config, errors, hints = forms.inputs_to_config(request.inputs, base=load_default_config())
        if errors or config is None:
            return invalid(errors, hints)
        # Visitor limits: only a submission that would compute counts (reusing a stored result is free).
        computes, _ = plan_execution(request.action, cache_key(config), cache.keys())
        decision = limiter.acquire(limiter.run_charges(limiter.visitor(http_request),
                                                       market=config.data.mode == "market") if computes else [])
        if not decision.allowed:
            return too_many_requests(decision, "run")
        status, body = manager.submit(config, request.action, hints)
        if body.status != "queued":
            limiter.refund(decision)  # nothing started after all (busy, or the cache answered)
        return reply(status, body)

    @app.get("/api/jobs/{job_id}", response_model=Job, tags=["runs"])
    def get_job(job_id: str) -> Job:
        job = manager.get(job_id)
        if job is None:
            raise ApiProblem(404, "Job not found", f"There is no research job {job_id} (the server keeps the last "
                                                   "20 jobs).")
        return job

    @app.get("/api/jobs/{job_id}/events", tags=["runs"],
             responses={200: {"content": {"text/event-stream": {}},
                              "description": "Server-Sent Events: `data: <Job JSON>` on every change until the job "
                                             "finishes; `: keepalive` comments every ~10 s."}})
    async def job_events(job_id: str, request: Request) -> StreamingResponse:
        if manager.snapshot(job_id) is None:
            raise ApiProblem(404, "Job not found", f"There is no research job {job_id}.")
        return sse_response(lambda: manager.snapshot(job_id), request)

    # -- watchlist / compare --------------------------------------------------------------
    @app.post("/api/watchlist", response_model=WatchlistResponse, tags=["watchlist"], status_code=202,
              responses={202: {"model": WatchlistResponse}, 409: {"model": WatchlistResponse},
                         422: {"model": WatchlistResponse}, **LIMITED_RESPONSE},
              openapi_extra={"requestBody": {"content": {"application/json": {
                  "schema": WatchlistRequest.model_json_schema()}}, "required": True}})
    def submit_watchlist(http_request: Request, payload: Any = Body(default=None)) -> JSONResponse:
        def reply(status: int, body: WatchlistResponse) -> JSONResponse:
            return JSONResponse(status_code=status, content=body.model_dump(mode="json"))

        try:
            request = WatchlistRequest.model_validate(payload if payload is not None else {})
        except ValidationError as exc:
            return reply(422, WatchlistResponse(status="invalid", errors=watchlist.request_errors(exc)))
        # Fast path (manager.submit_batch checks again under its lock).
        running, batch = manager.busy_job_id(), manager.busy_batch_id()
        if running is not None or batch is not None:
            return reply(409, watchlist_busy_response(job_id=running, batch_id=batch,
                                                      ticker=manager.job_ticker(running),
                                                      n_tickers=manager.batch_size(batch)))
        rows, errors = watchlist.plan_rows(request, base=load_default_config())
        if errors:
            return reply(422, WatchlistResponse(status="invalid", errors=errors))
        # Visitor limits: a comparison counts when at least one ticker would compute; each ticker that
        # would compute with market data counts toward the shared market-data limit.
        stored = set(cache.keys())
        new = [config for _, config, _ in rows if cache_key(config) not in stored]
        decision = limiter.acquire(limiter.compare_charges(
            limiter.visitor(http_request), market_runs=sum(c.data.mode == "market" for c in new)) if new else [])
        if not decision.allowed:
            return too_many_requests(decision, "compare")
        status, body = manager.submit_batch(rows, int(request.inputs.horizon), request.inputs.mode)
        if body.status != "queued":
            limiter.refund(decision)
        return reply(status, body)

    @app.get("/api/watchlist", response_model=WatchlistIndex, tags=["watchlist"])
    def list_watchlist() -> WatchlistIndex:
        return manager.watchlist_index()

    @app.get("/api/watchlist/{batch_id}", response_model=WatchlistBatch, tags=["watchlist"])
    def get_watchlist(batch_id: str) -> WatchlistBatch:
        batch = manager.get_batch(batch_id)
        if batch is None:
            raise ApiProblem(404, "Comparison not found", f"There is no watchlist comparison {batch_id} (the server "
                                                          "keeps the last 10).")
        return batch

    @app.get("/api/watchlist/{batch_id}/events", tags=["watchlist"],
             responses={200: {"content": {"text/event-stream": {}},
                              "description": "Server-Sent Events: `data: <WatchlistBatch JSON>` on every change until "
                                             "the batch finishes; `: keepalive` comments every ~10 s."}})
    async def watchlist_events(batch_id: str, request: Request) -> StreamingResponse:
        if manager.batch_snapshot(batch_id) is None:
            raise ApiProblem(404, "Comparison not found", f"There is no watchlist comparison {batch_id}.")
        return sse_response(lambda: manager.batch_snapshot(batch_id), request)

    @app.get("/api/runs", response_model=RunsIndex, tags=["runs"])
    def list_runs() -> RunsIndex:
        return views.runs_index(cache, settings)

    @app.get("/api/runs/{run_id}", response_model=RunHeader, tags=["runs"])
    def run_header(run_id: str) -> RunHeader:
        record = record_or_404(run_id)
        cache.activate(run_id)
        return views.run_header(record)

    # -- views ----------------------------------------------------------------------------
    @app.get("/api/runs/{run_id}/glance", response_model=GlanceView, tags=["views"])
    def glance_view(run_id: str, horizon: int | None = Query(None)) -> Response:
        record = record_or_404(run_id)
        h = horizon_or_400(record, horizon)
        return model_payload(record, "glance", h, lambda: views.glance(record.result, h))

    @app.get("/api/runs/{run_id}/overview", response_model=OverviewView, tags=["views"])
    def overview_view(run_id: str) -> Response:
        record = record_or_404(run_id)
        return model_payload(record, "overview", None, lambda: views.overview(record.result))

    @app.get("/api/runs/{run_id}/forecasts", response_model=ForecastsView, tags=["views"])
    def forecasts_view(run_id: str, horizon: int | None = Query(None)) -> Response:
        record = record_or_404(run_id)
        view_or_404(record, "forecasts")
        h = horizon_or_400(record, horizon)
        return model_payload(record, "forecasts", h, lambda: views.forecasts(record.result, h))

    @app.get("/api/runs/{run_id}/regimes", response_model=RegimesView, tags=["views"])
    def regimes_view(run_id: str) -> Response:
        record = record_or_404(run_id)
        view_or_404(record, "regimes")
        return model_payload(record, "regimes", None, lambda: views.regimes(record.result))

    @app.get("/api/runs/{run_id}/importance", response_model=ImportanceView, tags=["views"])
    def importance_view(run_id: str) -> Response:
        record = record_or_404(run_id)
        view_or_404(record, "importance")
        return model_payload(record, "importance", None, lambda: views.importance(record.result))

    @app.get("/api/runs/{run_id}/backtest", response_model=BacktestView, tags=["views"])
    def backtest_view(run_id: str) -> Response:
        record = record_or_404(run_id)
        view_or_404(record, "backtest")
        return model_payload(record, "backtest", None, lambda: views.backtest(record.result))

    @app.get("/api/runs/{run_id}/backtest/trades", response_model=TradeLog, tags=["views"])
    def trades_view(run_id: str, strategy: str = Query("vt_ml")) -> Response:
        record = record_or_404(run_id)
        view_or_404(record, "backtest")
        known = [s for s in charts.STRATEGIES if s in record.result.backtest.net]
        if strategy not in known:
            raise ApiProblem(400, "Invalid request", f"Unknown strategy {strategy!r}; expected one of "
                                                     f"{', '.join(known)}.")
        return model_payload(record, "trades", strategy, lambda: views.trade_log(record.result, strategy))

    @app.get("/api/runs/{run_id}/notes", response_model=NotesView, tags=["views"])
    def notes_view(run_id: str) -> Response:
        record = record_or_404(run_id)
        # The history table changes as runs are recorded, so it is rebuilt on every request.
        cached = payloads.get_or_build(record.result.run_id, "notes", None, lambda: views.notes(
            record.result, settings, cache).model_dump_json().encode("utf-8"))
        view = NotesView.model_validate_json(cached)
        view = view.model_copy(update={"recent_runs": views.history_table(settings, cache, limit=20,
                                                                          table_id="recent_runs")})
        return json_bytes_response(view.model_dump_json().encode("utf-8"))

    # -- charts, scenes, exports ------------------------------------------------------------
    @app.get("/api/runs/{run_id}/charts/{chart_id}", tags=["charts"],
             responses={200: {"content": {"application/json": {}},
                              "description": "Plotly figure JSON (fig.to_json())"}})
    def chart(run_id: str, chart_id: str, horizon: int | None = Query(None),
              metric: str | None = Query(None, max_length=32), segment: Literal["holdout", "dev"] | None = Query(None),
              top_n: int | None = Query(None, ge=1, le=100),
              window: Literal["All", "5y", "2y", "1y"] = Query("All"), log: bool = Query(False),
              baselines: bool = Query(True), retrospective: bool = Query(False)) -> Response:
        if chart_id not in charts.BUILDERS:
            raise ApiProblem(404, "Unknown chart", f"There is no chart called {chart_id!r}.")
        record = record_or_404(run_id)
        reason = tiers.chart_unavailable(record.result, chart_id)
        if reason is not None:
            raise unavailable(record.result, reason)
        if horizon is not None:
            horizon_or_400(record, horizon)
        params = charts.ChartParams(horizon=horizon, metric=metric, segment=segment, top_n=top_n, window=window,
                                    log=log, baselines=baselines, retrospective=retrospective)
        data = payloads.get_or_build(record.result.run_id, f"chart:{chart_id}", params.cache_key(),
                                     lambda: charts.chart_json(record.result, chart_id, params).encode("utf-8"))
        return json_bytes_response(data)

    @app.get("/api/runs/{run_id}/scenes/{scene_id}", response_model=VolatilityLandscapeScene | RegimeSpaceScene,
             tags=["charts"])
    def scene(run_id: str, scene_id: str, horizon: int | None = Query(None)) -> Response:
        if scene_id not in scenes.SCENE_IDS:
            raise ApiProblem(404, "Unknown scene", f"There is no scene called {scene_id!r}; expected one of "
                                                   f"{', '.join(scenes.SCENE_IDS)}.")
        record = record_or_404(run_id)
        reason = tiers.scene_unavailable(record.result, scene_id)
        if reason is not None:
            raise unavailable(record.result, reason)
        if scene_id == "volatility_landscape":
            h = horizon_or_400(record, horizon)
            return model_payload(record, "scene:volatility_landscape", h,
                                 lambda: scenes.volatility_landscape(record.result, h))
        return model_payload(record, "scene:regime_space", None, lambda: scenes.regime_space(record.result))

    @app.get("/api/runs/{run_id}/exports/{name}", tags=["exports"],
             responses={200: {"content": {"text/csv": {}, "application/json": {}, "text/markdown": {},
                                          "application/zip": {}}, "description": "The export file"}})
    def export(run_id: str, name: str) -> Response:
        record = record_or_404(run_id)
        result = record.result
        reason = downloads.unavailable_reason(result, name)
        if reason is not None:
            raise unavailable(result, reason)
        if name not in downloads.export_names(result):
            raise ApiProblem(404, "Unknown export", f"There is no export called {name!r} for run {run_id}; expected "
                                                    f"one of {', '.join(downloads.export_names(result))}.")
        filename, media_type = downloads.export_meta(result, name)
        data = payloads.get_or_build(result.run_id, "export", name, lambda: downloads.export_bytes(result, name)[0])
        return Response(content=data, media_type=media_type,
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    # -- frontend -------------------------------------------------------------------------
    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend(full_path: str) -> Response:
        if full_path == "api" or full_path.startswith("api/"):
            raise ApiProblem(404, "Not found", f"There is no API endpoint at /{full_path}.")
        last = full_path.rsplit("/", 1)[-1]
        looks_like_file = "." in last
        index = dist / "index.html"
        if not index.is_file():
            if looks_like_file:
                raise ApiProblem(404, "Not found", f"There is no file at /{full_path}; the frontend is not built.")
            return HTMLResponse(NOT_BUILT_HTML, headers={"Cache-Control": NO_CACHE})
        if full_path:
            root = dist.resolve()
            target = (root / full_path).resolve()
            if target.is_file() and target.is_relative_to(root):
                immutable = target.relative_to(root).parts[:1] == ("assets",)
                media_type = STATIC_MEDIA_TYPES.get(target.suffix.lower()) or (
                    mimetypes.guess_type(target.name)[0] or "application/octet-stream")
                return FileResponse(target, media_type=media_type,
                                    headers={"Cache-Control": IMMUTABLE_CACHE if immutable else NO_CACHE})
            if looks_like_file:
                raise ApiProblem(404, "Not found", f"There is no file at /{full_path}.")
        return FileResponse(index, media_type=STATIC_MEDIA_TYPES[".html"], headers={"Cache-Control": NO_CACHE})

    return app


__all__ = ["ApiProblem", "DEFAULT_DIST_DIR", "NOT_BUILT_HTML", "PayloadCache", "create_app", "error_response",
           "unavailable"]
