"""Visitor limits for the public site: in-memory, thread-safe token buckets.

VolatilityLab runs on one PC and is published through a Cloudflare named tunnel: the local
``cloudflared`` connects to ``127.0.0.1`` and adds the ``CF-Connecting-IP`` header with the
visitor's address. These limits keep the PC (one research worker) and its IP address (Yahoo
Finance rate-limits by IP) available for everyone. Nothing here touches the research numbers.

Who is a visitor (:func:`visitor_key`)
--------------------------------------
* The direct peer is loopback (``127.0.0.0/8``, ``::1``; also no peer address, i.e. a Unix
  socket, and Starlette's in-process test transport) AND ``CF-Connecting-IP`` is present: the
  request was forwarded by the local cloudflared, so the key is that header's IP.
* The direct peer is NOT loopback: the key is the peer's IP and any ``CF-Connecting-IP`` header is
  ignored (it could be sent by anyone). When uvicorn's proxy-header handling has already
  replaced the peer by the ``X-Forwarded-For`` address (it trusts 127.0.0.1 by default), that is
  the same visitor address Cloudflare reports.
* Loopback WITHOUT the header but with Cloudflare's own request headers (``CF-Ray``, or
  ``CDN-Loop`` naming cloudflare): the request came through the tunnel, but the visitor's address
  was removed (for example by the zone's "Remove visitor IP headers" Managed Transform). It is
  limited under one shared key (:data:`INVALID_FORWARDED_KEY`), never treated as local use.
* Loopback WITHOUT any of these headers is local use on this PC: never limited in ``public`` mode.

IPv6 addresses are keyed by their /64 network (one household or server usually holds a whole
/64), IPv4-mapped IPv6 addresses by their IPv4 address.

Modes (``AQRT_RATE_LIMITS``, :class:`src.settings.Settings.rate_limits`): ``public`` (default:
limit forwarded and remote traffic only), ``all`` (limit everyone including local use, for
testing; local requests share the key ``local``) and ``off``.

What is limited (defaults; every number can be changed with the variables in :data:`LIMIT_ENV`)
-------------------------------------------------------------------------------------------------
* ``runs``: ``POST /api/runs`` that would compute (a new job): 12 per hour per visitor, burst 4.
  Reusing a stored result of identical settings (200 ``cached``) is free, and a submission that
  ends up not starting anything (409 ``busy``) is refunded.
* ``compares``: ``POST /api/watchlist`` that would compute at least one ticker: 4 per hour per
  visitor, burst 2 (each batch still has at most 10 tickers).
* ``searches``: ``GET /api/tickers/search``: 60 per minute per visitor, burst 20, plus
  ``searches_global``: 240 per minute across all visitors, burst 60.
* ``market_runs_global``: market-data runs started by visitors, across all of them: 120 per
  hour, burst 30. A single analysis costs 1; a comparison costs the number of its tickers that
  would compute with market data.

Reads of finished results, charts, exports, job and batch progress, health, meta and static
files are never limited. A value of 0 per period switches that one limit off.

A refused request is an HTTP 429 ``ApiError`` (title "Please wait a moment", a plain text that
says when the next start is possible and that nothing was started) with a ``Retry-After`` header
in whole seconds; see :func:`too_many_requests`. The text does not promise that earlier results
stay loaded: the results cache is shared by every visitor, so other visitors' runs can evict them.

Memory
------
Each limit keeps its buckets in a least-recently-used map. A bucket untouched for as long as an
empty bucket needs to refill completely is dropped (it would be full again, so nothing is lost),
and at most :attr:`RateLimitConfig.max_visitors` buckets are kept per limit (the least recently
used visitor is forgotten first, which only ever gives that visitor a fresh, full bucket).
"""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from fastapi import Request
from fastapi.responses import JSONResponse

from src.api.models import ApiError, Message
from src.settings import DEFAULT_RATE_LIMITS, rate_limit_mode

logger = logging.getLogger(__name__)

CF_CONNECTING_IP = "cf-connecting-ip"
#: Headers Cloudflare adds to every proxied request (a request carrying them came through the tunnel).
CF_RAY = "cf-ray"
CDN_LOOP = "cdn-loop"
GLOBAL_KEY = "*"
LOCAL_KEY = "local"
INVALID_FORWARDED_KEY = "forwarded:unreadable"
#: Peer names that are not network addresses but in-process transports (Starlette's TestClient).
IN_PROCESS_PEERS: frozenset[str] = frozenset({"testclient"})

MINUTE = 60.0
HOUR = 3600.0

RUNS = "runs"
COMPARES = "compares"
SEARCHES = "searches"
SEARCHES_GLOBAL = "searches_global"
MARKET_RUNS_GLOBAL = "market_runs_global"

#: limit -> (per-period variable, burst variable, period in seconds, default per period, default burst)
LIMIT_ENV: dict[str, tuple[str, str, float, int, int]] = {
    RUNS: ("AQRT_LIMIT_RUNS_PER_HOUR", "AQRT_LIMIT_RUNS_BURST", HOUR, 12, 4),
    COMPARES: ("AQRT_LIMIT_COMPARES_PER_HOUR", "AQRT_LIMIT_COMPARES_BURST", HOUR, 4, 2),
    SEARCHES: ("AQRT_LIMIT_SEARCHES_PER_MINUTE", "AQRT_LIMIT_SEARCHES_BURST", MINUTE, 60, 20),
    SEARCHES_GLOBAL: ("AQRT_LIMIT_SEARCHES_GLOBAL_PER_MINUTE", "AQRT_LIMIT_SEARCHES_GLOBAL_BURST", MINUTE, 240, 60),
    MARKET_RUNS_GLOBAL: ("AQRT_LIMIT_MARKET_RUNS_GLOBAL_PER_HOUR", "AQRT_LIMIT_MARKET_RUNS_GLOBAL_BURST", HOUR,
                         120, 30),
}
MAX_VISITORS_ENV = "AQRT_LIMIT_MAX_VISITORS"
DEFAULT_MAX_VISITORS = 10_000
MAX_SETTING = 1_000_000

LIMIT_TITLE = "Please wait a moment"
Action = Literal["run", "compare", "search"]


# ---------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Limit:
    """``amount`` tokens per ``period_s`` seconds, at most ``burst`` saved up (``amount`` 0 = off)."""

    amount: int
    period_s: float
    burst: int

    @property
    def enabled(self) -> bool:
        return self.amount > 0 and self.burst > 0 and self.period_s > 0

    @property
    def rate_per_s(self) -> float:
        return self.amount / self.period_s

    @property
    def refill_s(self) -> float:
        """Seconds an empty bucket needs to be full again."""
        return self.burst / self.rate_per_s


def default_limits() -> dict[str, Limit]:
    return {name: Limit(amount, period, burst) for name, (_, _, period, amount, burst) in LIMIT_ENV.items()}


def _env_int(env: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not an integer; using %d", name, raw, default)
        return default
    if value < minimum:
        logger.warning("%s=%r is below %d; using %d", name, raw, minimum, default)
        return default
    return min(value, MAX_SETTING)


@dataclass(frozen=True)
class RateLimitConfig:
    """The mode (``public`` / ``all`` / ``off``), one :class:`Limit` per limit name (a missing or
    disabled one is not enforced) and the bound on buckets kept per limit."""

    mode: str = DEFAULT_RATE_LIMITS
    limits: Mapping[str, Limit] = field(default_factory=default_limits)
    max_visitors: int = DEFAULT_MAX_VISITORS

    @classmethod
    def from_env(cls, mode: str | None = None, environ: Mapping[str, str] | None = None) -> RateLimitConfig:
        """Limits from the ``AQRT_LIMIT_*`` variables (:data:`LIMIT_ENV`); ``mode`` defaults to
        ``AQRT_RATE_LIMITS``. An unreadable or negative number means that limit's default."""
        env = os.environ if environ is None else environ
        resolved = rate_limit_mode(env.get("AQRT_RATE_LIMITS") if mode is None else mode)
        limits: dict[str, Limit] = {}
        for name, (amount_env, burst_env, period, amount, burst) in LIMIT_ENV.items():
            limits[name] = Limit(_env_int(env, amount_env, amount, 0), period, _env_int(env, burst_env, burst, 1))
        return cls(mode=resolved, limits=limits, max_visitors=_env_int(env, MAX_VISITORS_ENV, DEFAULT_MAX_VISITORS, 1))


# ---------------------------------------------------------------------------------------
# Visitors
# ---------------------------------------------------------------------------------------
def _parse_ip(raw: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if raw is None:
        return None
    text = raw.strip()
    if text.startswith("[") and "]" in text:
        text = text[1:text.index("]")]
    text = text.split("%", 1)[0]  # IPv6 zone id
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def is_local_peer(host: str | None) -> bool:
    """True for a loopback address, no address (Unix socket) and in-process test transports."""
    if host is None or not host.strip() or host in IN_PROCESS_PEERS:
        return True
    ip = _parse_ip(host)
    return ip is not None and ip.is_loopback


def address_key(raw: str) -> str | None:
    """The bucket key of an IP address: IPv4 as is, IPv6 as its /64 network; None if not an IP."""
    ip = _parse_ip(raw)
    if ip is None:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        return str(ipaddress.IPv6Network(f"{ip}/64", strict=False))
    return str(ip)


def came_through_cloudflare(headers: Mapping[str, str] | None) -> bool:
    """True when ``headers`` (lower-case names, or Starlette ``Headers``) carry Cloudflare's own
    request headers: a non-empty ``CF-Ray``, or a ``CDN-Loop`` value that names cloudflare."""
    if headers is None:
        return False
    if str(headers.get(CF_RAY) or "").strip():
        return True
    getlist = getattr(headers, "getlist", None)
    loops = getlist(CDN_LOOP) if callable(getlist) else [headers.get(CDN_LOOP) or ""]
    return any("cloudflare" in str(value).lower() for value in loops)


def visitor_key(peer: str | None, cf_connecting_ip: str | None, mode: str = DEFAULT_RATE_LIMITS,
                via_cloudflare: bool = False) -> str | None:
    """The bucket key of a request, or ``None`` when it is not limited (see the module docstring).
    ``via_cloudflare``: the request carries Cloudflare's own headers (:func:`came_through_cloudflare`)."""
    mode = rate_limit_mode(mode)
    if mode == "off":
        return None
    if peer is None or is_local_peer(peer):
        if cf_connecting_ip is not None and cf_connecting_ip.strip():
            # Forwarded by the cloudflared on this PC; an unreadable value still counts (shared key).
            return address_key(cf_connecting_ip) or INVALID_FORWARDED_KEY
        if via_cloudflare:
            # Through the tunnel, but Cloudflare sent no visitor address (e.g. the "Remove visitor IP
            # headers" transform): limited under one shared key, never unlimited local use.
            return INVALID_FORWARDED_KEY
        return None if mode == "public" else LOCAL_KEY
    return address_key(peer) or f"peer:{peer.strip()[:64]}"


# ---------------------------------------------------------------------------------------
# Buckets
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Charge:
    """``cost`` tokens of limit ``limit`` for bucket ``key`` (a visitor or :data:`GLOBAL_KEY`)."""

    limit: str
    key: str
    cost: int = 1


@dataclass(frozen=True)
class Decision:
    """The answer of :meth:`RateLimiter.acquire`. When refused, ``limit``/``cost`` name the charge
    with the longest wait and ``retry_after_s`` is that wait."""

    allowed: bool
    charges: tuple[Charge, ...] = ()
    retry_after_s: float = 0.0
    limit: str | None = None
    cost: int = 0

    @property
    def retry_after(self) -> int:
        """Whole seconds for the ``Retry-After`` header (at least 1)."""
        return max(1, math.ceil(self.retry_after_s - 1e-6))


ALLOWED = Decision(allowed=True)


class _Buckets:
    """The token buckets of one limit, least recently used first (not thread-safe on its own)."""

    def __init__(self, limit: Limit, max_keys: int) -> None:
        self.limit = limit
        self.max_keys = max(1, int(max_keys))
        self._levels: OrderedDict[str, tuple[float, float]] = OrderedDict()  # key -> (tokens, at)

    def __len__(self) -> int:
        return len(self._levels)

    def level(self, key: str, now: float) -> float:
        entry = self._levels.get(key)
        if entry is None:
            return float(self.limit.burst)
        tokens, at = entry
        return min(float(self.limit.burst), tokens + max(0.0, now - at) * self.limit.rate_per_s)

    def wait(self, key: str, cost: int, now: float) -> float:
        missing = cost - self.level(key, now)
        return 0.0 if missing <= 1e-9 else missing / self.limit.rate_per_s

    def take(self, key: str, cost: int, now: float) -> None:
        self._levels[key] = (self.level(key, now) - cost, now)
        self._levels.move_to_end(key)
        self._evict(now)

    def give(self, key: str, cost: int, now: float) -> None:
        if key not in self._levels:
            return  # already forgotten, i.e. full
        level = self.level(key, now) + cost
        if level >= self.limit.burst - 1e-9:
            del self._levels[key]
        else:
            self._levels[key] = (level, now)

    def _evict(self, now: float) -> None:
        # Every bucket of a limit refills at the same speed, so the least recently used one is
        # also the first to be full again: drop from the front while idle or over the bound.
        refill = self.limit.refill_s
        while self._levels:
            key, (_, at) = next(iter(self._levels.items()))
            if len(self._levels) > self.max_keys or now - at >= refill:
                del self._levels[key]
            else:
                break


class RateLimiter:
    """Thread-safe token buckets for :data:`RUNS`, :data:`COMPARES`, :data:`SEARCHES` and the global
    :data:`SEARCHES_GLOBAL` and :data:`MARKET_RUNS_GLOBAL` limits. ``clock`` returns seconds
    (monotonic by default; tests inject their own)."""

    def __init__(self, config: RateLimitConfig | None = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config if config is not None else RateLimitConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._tables: dict[str, _Buckets] = {
            name: _Buckets(limit, self.config.max_visitors)
            for name, limit in self.config.limits.items() if limit.enabled
        }
        self.refusals: Counter[str] = Counter()

    @property
    def mode(self) -> str:
        return self.config.mode

    def visitor(self, request: Request) -> str | None:
        """The bucket key of ``request`` (``None``: not limited)."""
        client = request.client
        return visitor_key(client.host if client is not None else None, request.headers.get(CF_CONNECTING_IP),
                           self.config.mode, via_cloudflare=came_through_cloudflare(request.headers))

    # -- charges of the limited endpoints ---------------------------------------------------
    def _active(self, charges: Sequence[Charge]) -> list[Charge]:
        return [c for c in charges if c.cost > 0 and c.limit in self._tables]

    def run_charges(self, visitor: str | None, *, market: bool) -> list[Charge]:
        """A research run that computes: one of the visitor's runs, and one global market-data run."""
        if visitor is None:
            return []
        return self._active([Charge(RUNS, visitor), Charge(MARKET_RUNS_GLOBAL, GLOBAL_KEY, 1 if market else 0)])

    def compare_charges(self, visitor: str | None, *, market_runs: int) -> list[Charge]:
        """A comparison that computes: one of the visitor's comparisons, and ``market_runs`` global
        market-data runs (its tickers that compute with market data)."""
        if visitor is None:
            return []
        return self._active([Charge(COMPARES, visitor), Charge(MARKET_RUNS_GLOBAL, GLOBAL_KEY, int(market_runs))])

    def search_charges(self, visitor: str | None) -> list[Charge]:
        if visitor is None:
            return []
        return self._active([Charge(SEARCHES, visitor), Charge(SEARCHES_GLOBAL, GLOBAL_KEY)])

    # -- buckets ----------------------------------------------------------------------------
    def acquire(self, charges: Sequence[Charge]) -> Decision:
        """Take every charge at once, or none of them when any bucket lacks the tokens."""
        active = tuple(self._active(charges))
        if not active:
            return ALLOWED
        with self._lock:
            now = self._clock()
            worst: tuple[float, Charge] | None = None
            for charge in active:
                table = self._tables[charge.limit]
                wait = table.wait(charge.key, min(charge.cost, table.limit.burst), now)
                if wait > 0 and (worst is None or wait > worst[0]):
                    worst = (wait, charge)
            if worst is not None:
                self.refusals[worst[1].limit] += 1
                logger.info("visitor limit %r reached (next start in %.0f s)", worst[1].limit, worst[0])
                return Decision(allowed=False, charges=active, retry_after_s=worst[0], limit=worst[1].limit,
                                cost=worst[1].cost)
            for charge in active:
                table = self._tables[charge.limit]
                table.take(charge.key, min(charge.cost, table.limit.burst), now)
        return Decision(allowed=True, charges=active)

    def refund(self, decision: Decision) -> None:
        """Give back the tokens of an allowed decision whose request started nothing after all."""
        if not decision.allowed or not decision.charges:
            return
        with self._lock:
            now = self._clock()
            for charge in decision.charges:
                table = self._tables.get(charge.limit)
                if table is not None:
                    table.give(charge.key, min(charge.cost, table.limit.burst), now)

    def tokens(self, limit: str, key: str) -> float | None:
        """Tokens bucket ``key`` of ``limit`` holds now (``None`` when that limit is off)."""
        with self._lock:
            table = self._tables.get(limit)
            return None if table is None else table.level(key, self._clock())

    def bucket_count(self, limit: str | None = None) -> int:
        """Buckets currently kept (for one limit, or all of them)."""
        with self._lock:
            if limit is not None:
                table = self._tables.get(limit)
                return 0 if table is None else len(table)
            return sum(len(t) for t in self._tables.values())


# ---------------------------------------------------------------------------------------
# The 429 answer
# ---------------------------------------------------------------------------------------
def wait_phrase(seconds: float) -> str:
    """'in a few seconds', 'in about 25 seconds', 'in about a minute', 'in about 7 minutes', ..."""
    s = max(1, math.ceil(seconds - 1e-6))
    if s < 10:
        return "in a few seconds"
    if s < 55:
        return f"in about {math.ceil(s / 5) * 5} seconds"
    if s < 90:
        return "in about a minute"
    if s < 90 * 60:
        return f"in about {math.ceil(s / 60)} minutes"
    hours = math.ceil(s / 3600)
    return "in about an hour" if hours <= 1 else f"in about {hours} hours"


SHARED_MARKET_TEXT = ("This free public site limits how many market-data analyses all visitors together can start "
                      "each hour, so the free data provider keeps answering.")
SEARCH_TAIL = "Meanwhile the built-in list still works, and you can type any symbol."
#: The end of every refused start: accurate on a shared public site (no promise about older results).
NOTHING_STARTED = "Nothing was started; what you are viewing now is unchanged."


def limit_text(decision: Decision, action: Action) -> str:
    """The plain explanation of a refusal: what is limited, when the next start is possible and that
    nothing was started (:data:`NOTHING_STARTED`). No internal ids, no visitor address, and no
    promise that earlier results stay loaded (the results cache is shared by every visitor)."""
    when = wait_phrase(decision.retry_after_s)
    if decision.limit == MARKET_RUNS_GLOBAL:
        if action == "compare":
            fewer = " Comparing fewer tickers may start sooner." if decision.cost > 1 else ""
            return f"{SHARED_MARKET_TEXT} You can start this comparison {when}.{fewer} {NOTHING_STARTED}"
        return (f"{SHARED_MARKET_TEXT} You can start another analysis {when}. Analyses with synthetic demo data are "
                f"not counted in this shared limit. {NOTHING_STARTED}")
    if decision.limit == COMPARES:
        return ("This free public site limits how often new comparisons can start so it stays available for everyone. "
                f"You can start another comparison {when}. {NOTHING_STARTED}")
    if decision.limit == SEARCHES_GLOBAL:
        return ("Many visitors are searching right now, and this free public site limits how often it asks the data "
                f"provider, so online symbol search is paused. You can search online again {when}. {SEARCH_TAIL}")
    if decision.limit == SEARCHES:
        return ("This free public site limits how often symbol search can ask the data provider. You can search "
                f"online again {when}. {SEARCH_TAIL}")
    return ("This free public site limits how often new analyses can start so it stays available for everyone. "
            f"You can start another analysis {when}. {NOTHING_STARTED}")


def limit_message(decision: Decision, action: Action) -> Message:
    return Message(kind="warning", title=LIMIT_TITLE, text=limit_text(decision, action))


def too_many_requests(decision: Decision, action: Action) -> JSONResponse:
    """HTTP 429 with an :class:`~src.api.models.ApiError` body, ``Retry-After`` (whole seconds) and
    ``Cache-Control: no-store``."""
    body = ApiError(status=429, error=limit_message(decision, action))
    return JSONResponse(status_code=429, content=body.model_dump(mode="json"),
                        headers={"Retry-After": str(decision.retry_after), "Cache-Control": "no-store"})


__all__ = [
    "ALLOWED",
    "CDN_LOOP",
    "CF_CONNECTING_IP",
    "CF_RAY",
    "COMPARES",
    "Charge",
    "Decision",
    "GLOBAL_KEY",
    "LIMIT_ENV",
    "LIMIT_TITLE",
    "Limit",
    "MARKET_RUNS_GLOBAL",
    "NOTHING_STARTED",
    "RUNS",
    "RateLimitConfig",
    "RateLimiter",
    "SEARCHES",
    "SEARCHES_GLOBAL",
    "address_key",
    "came_through_cloudflare",
    "default_limits",
    "is_local_peer",
    "limit_message",
    "limit_text",
    "too_many_requests",
    "visitor_key",
    "wait_phrase",
]
