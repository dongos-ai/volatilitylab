"""Visitor limits of the public site (``src/api/ratelimit.py`` and its wiring in ``src/api/app.py``).

Checks: the visitor key (traffic forwarded by the local cloudflared is keyed by CF-Connecting-IP,
a remote peer by its own address whatever header it sends, local use without the header is
unlimited in "public" mode), the token-bucket math with an injected clock, atomic multi-bucket
charges and refunds, idle eviction and the size bound, thread safety, the 429 answers (Retry-After
and plain text) of runs, comparisons and searches, cached reuse being free, reads never being
limited, the "off" and "all" modes and the global search and market-data caps. Also: tunnel
requests that arrive without a visitor address are still limited, uvicorn's proxy-header trust
gives the same key, and ``FORWARDED_ALLOW_IPS=*`` is refused while the limits are on.

No research is computed: the pipeline is a stub that fails at once (a queued job is what counts),
and stored results are lightweight stand-ins.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import forms
from src.api import models as M
from src.api import ratelimit as rl
from src.api.app import create_app
from src.api.jobs import RunRecord, busy_response, cache_key, run_inline
from src.api.ratelimit import (
    COMPARES,
    GLOBAL_KEY,
    MARKET_RUNS_GLOBAL,
    RUNS,
    SEARCHES,
    SEARCHES_GLOBAL,
    Charge,
    Limit,
    RateLimitConfig,
    RateLimiter,
    visitor_key,
    wait_phrase,
)
from src.api.search import TickerSearch
from src.config import load_default_config
from src.data.errors import InsufficientHistoryError
from src.settings import Settings, get_settings, rate_limit_mode

REMOTE = ("203.0.113.7", 50000)
OTHER_REMOTE = ("203.0.113.8", 50000)
LOOPBACK = ("127.0.0.1", 50000)


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def failing_pipeline(config, **kwargs):
    """A research job that ends at once without computing anything."""
    raise InsufficientHistoryError(f"stub: nothing computed for {config.data.ticker}")


def limiter(mode: str = "public", clock: Clock | None = None, **limits: Limit) -> RateLimiter:
    merged = {**rl.default_limits(), **limits}
    return RateLimiter(RateLimitConfig(mode=mode, limits=merged), clock=clock or Clock())


def make_app(tmp_path: Path, lim: RateLimiter, *, runner=run_inline):
    settings = Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="synthetic")
    return create_app(settings, job_runner=runner, pipeline_fn=failing_pipeline, dist_dir=tmp_path / "no_dist",
                      ticker_search=TickerSearch(enabled=False), rate_limiter=lim)


def client(app, peer=REMOTE, headers: dict | None = None) -> TestClient:
    return TestClient(app, client=peer, headers=headers)


def inputs_for(c: TestClient, **changes) -> dict:
    inputs = c.get("/api/meta").json()["defaults"]
    inputs.update({"mode": "synthetic", "horizon": 20})
    inputs.update(changes)
    return inputs


def run(c: TestClient, inputs: dict, action: str = "run"):
    return c.post("/api/runs", json={"inputs": inputs, "action": action})


def compare(c: TestClient, tickers: list[str], inputs: dict):
    return c.post("/api/watchlist", json={"tickers": tickers, "inputs": inputs})


def store_fake_result(app, inputs: dict, run_id: str) -> None:
    """Put a stand-in result for ``inputs`` into the results cache (as if it had been computed)."""
    config, errors, _ = forms.inputs_to_config(M.FormInputs.model_validate(inputs), base=load_default_config())
    assert not errors and config is not None
    result = SimpleNamespace(run_id=run_id, ticker=config.data.ticker, is_synthetic=config.data.mode == "synthetic",
                             config=config)
    app.state.cache.store(RunRecord(key=cache_key(config), result=result), activate=False)


def assert_limited(resp, retry_after: int, *phrases: str) -> dict:
    assert resp.status_code == 429, resp.text
    assert resp.headers["retry-after"] == str(retry_after)
    assert resp.headers["cache-control"] == "no-store"
    body = M.ApiError.model_validate(resp.json())
    assert body.status == 429 and body.error.title == "Please wait a moment" and body.error.kind == "warning"
    for phrase in phrases:
        assert phrase in body.error.text, body.error.text
    for word in ("buy", "sell", "hold", "Traceback"):
        assert word not in body.error.text
    # The results cache is shared by every visitor, so the text promises nothing about older results.
    assert body.error.text.endswith(rl.NOTHING_STARTED) or "symbol" in body.error.text, body.error.text
    assert "stay available" not in body.error.text and "already ran" not in body.error.text
    return resp.json()


# ---------------------------------------------------------------------------------------
# Visitor key
# ---------------------------------------------------------------------------------------
def test_traffic_forwarded_by_the_local_cloudflared_is_keyed_by_cf_connecting_ip() -> None:
    for peer in ("127.0.0.1", "127.0.0.53", "::1", "::ffff:127.0.0.1", "testclient", None):
        assert visitor_key(peer, "198.51.100.4") == "198.51.100.4", peer
        assert visitor_key(peer, " 198.51.100.4 ") == "198.51.100.4", peer
    assert visitor_key("127.0.0.1", "2001:db8:1:2::5") == "2001:db8:1:2::/64"
    # An unreadable forwarded address is still limited (one shared bucket), never treated as local.
    assert visitor_key("127.0.0.1", "not-an-ip") == rl.INVALID_FORWARDED_KEY


def test_tunnel_traffic_without_a_visitor_address_is_still_limited() -> None:
    # Cloudflare's "Remove visitor IP headers" transform drops CF-Connecting-IP and X-Forwarded-For,
    # but every proxied request still carries CF-Ray and CDN-Loop: one shared bucket, never local use.
    assert rl.came_through_cloudflare({"cf-ray": "8c2a1b3c4d5e6f70-AMS"})
    assert rl.came_through_cloudflare({"cdn-loop": "cloudflare"})
    assert rl.came_through_cloudflare({"cdn-loop": "Cloudflare; loops=1"})
    for headers in ({}, None, {"cf-ray": "  "}, {"cdn-loop": "some-other-cdn"}, {"host": "volatilitylab.ai"}):
        assert not rl.came_through_cloudflare(headers), headers
    for peer in ("127.0.0.1", "::1", "testclient", None):
        assert visitor_key(peer, None, via_cloudflare=True) == rl.INVALID_FORWARDED_KEY
        assert visitor_key(peer, None, "all", via_cloudflare=True) == rl.INVALID_FORWARDED_KEY
        assert visitor_key(peer, None, "off", via_cloudflare=True) is None
        assert visitor_key(peer, "198.51.100.4", via_cloudflare=True) == "198.51.100.4"  # the address wins
    assert visitor_key("203.0.113.7", None, via_cloudflare=True) == "203.0.113.7"


def test_a_remote_peer_is_keyed_by_its_own_address_and_its_header_is_ignored() -> None:
    assert visitor_key("203.0.113.7", None) == "203.0.113.7"
    assert visitor_key("203.0.113.7", "198.51.100.4") == "203.0.113.7"
    assert visitor_key("203.0.113.7", "127.0.0.1") == "203.0.113.7"
    assert visitor_key("192.168.1.20", "198.51.100.4") == "192.168.1.20"  # a LAN peer is not loopback
    assert visitor_key("::ffff:203.0.113.7", None) == "203.0.113.7"
    # IPv6: one /64 is one visitor.
    assert visitor_key("2001:db8:1:2::5", None) == visitor_key("2001:db8:1:2:abcd::9", None) == "2001:db8:1:2::/64"
    assert visitor_key("2001:db8:1:3::5", None) != visitor_key("2001:db8:1:2::5", None)


def test_local_use_without_the_header_is_never_limited_in_public_mode() -> None:
    for peer in ("127.0.0.1", "::1", "testclient", None):
        assert visitor_key(peer, None) is None
        assert visitor_key(peer, "") is None
        assert visitor_key(peer, None, "public") is None
        assert visitor_key(peer, None, "all") == rl.LOCAL_KEY
        assert visitor_key(peer, "198.51.100.4", "off") is None
    assert visitor_key("203.0.113.7", None, "off") is None
    assert visitor_key("203.0.113.7", None, "all") == "203.0.113.7"
    assert visitor_key("127.0.0.1", "198.51.100.4", "all") == "198.51.100.4"
    assert visitor_key("127.0.0.1", None, "nonsense") is None  # an unknown mode means "public"


def test_mode_setting_and_limit_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [rate_limit_mode(v) for v in ("ALL", " off ", "public", "", None, "of", "true")] == [
        "all", "off", "public", "public", "public", "public", "public"]
    monkeypatch.setattr("src.settings._load_dotenv", lambda: None)
    monkeypatch.delenv("AQRT_RATE_LIMITS", raising=False)
    assert get_settings().rate_limits == "public"
    assert Settings(cache_dir=Path("c"), artifact_dir=Path("a"), default_mode="market").rate_limits == "public"
    monkeypatch.setenv("AQRT_RATE_LIMITS", "Off")
    assert get_settings().rate_limits == "off"

    defaults = RateLimitConfig.from_env(environ={})
    assert defaults.mode == "public" and defaults.max_visitors == rl.DEFAULT_MAX_VISITORS
    assert defaults.limits == {
        RUNS: Limit(12, 3600.0, 4), COMPARES: Limit(4, 3600.0, 2), SEARCHES: Limit(60, 60.0, 20),
        SEARCHES_GLOBAL: Limit(240, 60.0, 60), MARKET_RUNS_GLOBAL: Limit(120, 3600.0, 30)}
    custom = RateLimitConfig.from_env(environ={
        "AQRT_RATE_LIMITS": "all", "AQRT_LIMIT_RUNS_PER_HOUR": "30", "AQRT_LIMIT_RUNS_BURST": "6",
        "AQRT_LIMIT_COMPARES_PER_HOUR": "abc", "AQRT_LIMIT_COMPARES_BURST": "0",
        "AQRT_LIMIT_SEARCHES_GLOBAL_PER_MINUTE": "0", "AQRT_LIMIT_MAX_VISITORS": "500"})
    assert custom.mode == "all" and custom.max_visitors == 500
    assert custom.limits[RUNS] == Limit(30, 3600.0, 6)
    assert custom.limits[COMPARES] == Limit(4, 3600.0, 2)  # unreadable or too small: the default
    assert not custom.limits[SEARCHES_GLOBAL].enabled  # 0 per period switches that limit off
    assert RateLimitConfig.from_env("off", environ={"AQRT_RATE_LIMITS": "all"}).mode == "off"
    lim = RateLimiter(custom, clock=Clock())
    assert lim.search_charges("v") == [Charge(SEARCHES, "v")]
    assert lim.tokens(SEARCHES_GLOBAL, GLOBAL_KEY) is None and lim.tokens(RUNS, "v") == 6


def test_the_app_builds_its_limiter_from_the_settings(tmp_path: Path) -> None:
    for mode in ("public", "all", "off"):
        settings = Settings(cache_dir=tmp_path / "c", artifact_dir=tmp_path / "a", default_mode="synthetic",
                            rate_limits=mode)
        assert create_app(settings, dist_dir=tmp_path / "x").state.rate_limiter.mode == mode


# ---------------------------------------------------------------------------------------
# Token buckets
# ---------------------------------------------------------------------------------------
def test_bucket_math_with_an_injected_clock() -> None:
    clock = Clock()
    lim = limiter(clock=clock)
    charges = lim.run_charges("v", market=False)
    assert charges == [Charge(RUNS, "v")]
    assert [lim.acquire(charges).allowed for _ in range(4)] == [True] * 4  # the burst
    refused = lim.acquire(charges)
    assert not refused.allowed and refused.limit == RUNS and refused.retry_after == 300  # 12 per hour
    clock.advance(299)
    assert lim.acquire(charges).retry_after == 1
    clock.advance(1)
    assert lim.acquire(charges).allowed
    assert lim.acquire(charges).retry_after == 300
    clock.advance(10 * 3600)  # refilling stops at the burst
    assert [lim.acquire(charges).allowed for _ in range(5)] == [True] * 4 + [False]
    assert lim.acquire(lim.run_charges("someone else", market=False)).allowed  # buckets are per visitor
    assert lim.refusals[RUNS] == 4
    assert wait_phrase(refused.retry_after_s) == "in about 5 minutes"


def test_charges_are_taken_together_or_not_at_all_and_refunds_restore_them() -> None:
    clock = Clock()
    lim = limiter(clock=clock, market_runs_global=Limit(120, 3600.0, 2))
    assert lim.run_charges("a", market=True) == [Charge(RUNS, "a"), Charge(MARKET_RUNS_GLOBAL, GLOBAL_KEY)]
    assert lim.acquire(lim.run_charges("a", market=True)).allowed
    assert lim.acquire(lim.run_charges("b", market=True)).allowed
    refused = lim.acquire(lim.run_charges("c", market=True))  # the shared market-data cap is empty
    assert not refused.allowed and refused.limit == MARKET_RUNS_GLOBAL and refused.retry_after == 30
    # c's own bucket was not touched: four synthetic runs still fit (synthetic runs skip the shared cap).
    assert [lim.acquire(lim.run_charges("c", market=False)).allowed for _ in range(5)] == [True] * 4 + [False]

    granted = lim.acquire(lim.run_charges("d", market=False))
    assert granted.allowed
    lim.refund(granted)
    assert [lim.acquire(lim.run_charges("d", market=False)).allowed for _ in range(5)] == [True] * 4 + [False]
    lim.refund(refused)  # a refused decision took nothing, so there is nothing to give back
    assert not lim.acquire(lim.run_charges("d", market=False)).allowed
    # A comparison's market cost is capped at the bucket size, so it can always start eventually.
    clock.advance(3600)
    assert lim.acquire(lim.compare_charges("e", market_runs=10)).allowed


def test_idle_buckets_are_dropped_and_the_number_of_visitors_is_bounded() -> None:
    clock = Clock()
    lim = RateLimiter(RateLimitConfig(limits=rl.default_limits(), max_visitors=3), clock=clock)
    for i in range(5):
        lim.acquire(lim.run_charges(f"v{i}", market=False))
    assert lim.bucket_count(RUNS) == 3  # the least recently used visitors were forgotten
    clock.advance(Limit(12, 3600.0, 4).refill_s)  # 20 minutes: every bucket is full again
    lim.acquire(lim.run_charges("late", market=False))
    assert lim.bucket_count(RUNS) == 1
    # A full bucket that is refunded to the top is dropped at once.
    granted = lim.acquire(lim.search_charges("s"))
    assert lim.bucket_count(SEARCHES) == 1 and lim.bucket_count(SEARCHES_GLOBAL) == 1
    lim.refund(granted)
    assert lim.bucket_count(SEARCHES) == 0 and lim.bucket_count(SEARCHES_GLOBAL) == 0


def test_the_limiter_is_thread_safe() -> None:
    lim = limiter(clock=Clock())
    results: list[bool] = []
    guard = threading.Lock()
    start = threading.Barrier(32)

    def worker() -> None:
        start.wait()
        allowed = lim.acquire(lim.run_charges("same visitor", market=True)).allowed
        with guard:
            results.append(allowed)

    threads = [threading.Thread(target=worker) for _ in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 32 and sum(results) == 4


def test_wait_phrases() -> None:
    assert [wait_phrase(s) for s in (0.2, 9, 12, 50, 61, 89, 300, 420.5, 900, 3600, 4 * 3600)] == [
        "in a few seconds", "in a few seconds", "in about 15 seconds", "in about 50 seconds", "in about a minute",
        "in about a minute", "in about 5 minutes", "in about 8 minutes", "in about 15 minutes",
        "in about 60 minutes", "in about 4 hours"]


# ---------------------------------------------------------------------------------------
# The endpoints
# ---------------------------------------------------------------------------------------
def test_new_runs_are_limited_per_visitor_with_a_plain_429(tmp_path: Path) -> None:
    clock = Clock()
    app = make_app(tmp_path, limiter(clock=clock))
    c = client(app)
    for seed in range(4):
        resp = run(c, inputs_for(c, synthetic_seed=seed))
        assert resp.status_code == 202 and resp.json()["status"] == "queued", resp.text
    body = assert_limited(run(c, inputs_for(c, synthetic_seed=99)), 300,
                          "This free public site limits how often new analyses can start",
                          "You can start another analysis in about 5 minutes.",
                          "Nothing was started; what you are viewing now is unchanged.")
    assert body["error"]["extra"] == [] and body["error"]["details"] is None
    assert app.state.jobs.pipeline_calls == 4  # the refused request started nothing
    other = client(app, OTHER_REMOTE)  # another visitor has a bucket of their own
    assert run(other, inputs_for(other, synthetic_seed=99)).status_code == 202
    clock.advance(300)
    assert run(c, inputs_for(c, synthetic_seed=99)).status_code == 202
    # Invalid settings are answered as before (422) and cost nothing.
    clock.advance(3600)
    bad = run(c, inputs_for(c, ticker="NOT A TICKER!!"))
    assert bad.status_code == 422 and bad.json()["status"] == "invalid"
    assert [run(c, inputs_for(c, synthetic_seed=s)).status_code for s in range(10, 15)] == [202] * 4 + [429]


def test_reusing_a_stored_result_is_free(tmp_path: Path) -> None:
    app = make_app(tmp_path, limiter())
    c = client(app)
    stored = inputs_for(c, synthetic_seed=7)
    store_fake_result(app, stored, "stored-run")
    for seed in range(4):
        assert run(c, inputs_for(c, synthetic_seed=seed)).status_code == 202
    assert run(c, inputs_for(c, synthetic_seed=50)).status_code == 429
    for _ in range(5):  # identical settings: the stored result, no job, no token
        again = run(c, stored)
        assert again.status_code == 200 and again.json()["status"] == "cached"
        assert again.json()["run_id"] == "stored-run"
    assert_limited(run(c, stored, "retrain"), 300)  # retraining computes, so it counts
    assert_limited(run(c, stored, "refresh"), 300)


def test_traffic_through_the_tunnel_is_limited_per_forwarded_visitor(tmp_path: Path) -> None:
    app = make_app(tmp_path, limiter())
    alice = client(app, LOOPBACK, {"CF-Connecting-IP": "198.51.100.4"})
    bob = client(app, LOOPBACK, {"CF-Connecting-IP": "198.51.100.5"})
    assert [run(alice, inputs_for(alice, synthetic_seed=s)).status_code for s in range(5)] == [202] * 4 + [429]
    assert run(bob, inputs_for(bob, synthetic_seed=20)).status_code == 202
    # A remote peer cannot pick a fresh bucket by sending the header itself.
    spoofer = client(app, REMOTE)
    statuses = [spoofer.post("/api/runs", json={"inputs": inputs_for(spoofer, synthetic_seed=30 + s), "action": "run"},
                             headers={"CF-Connecting-IP": f"198.51.100.{100 + s}"}).status_code for s in range(5)]
    assert statuses == [202] * 4 + [429]
    # The owner on this PC (loopback, no header) is never limited in "public" mode.
    owner = client(app, LOOPBACK)
    assert [run(owner, inputs_for(owner, synthetic_seed=40 + s)).status_code for s in range(10)] == [202] * 10
    assert app.state.rate_limiter.bucket_count(RUNS) == 3


def test_tunnel_requests_whose_visitor_address_was_removed_share_one_limit(tmp_path: Path) -> None:
    app = make_app(tmp_path, limiter())
    stripped = {"Host": "volatilitylab.ai", "Cf-Ray": "8c2a1b3c4d5e6f70-AMS", "CDN-Loop": "cloudflare"}
    first, second = client(app, LOOPBACK, stripped), client(app, LOOPBACK, {"CDN-Loop": "cloudflare; loops=1"})
    assert [run(first, inputs_for(first, synthetic_seed=s)).status_code for s in range(3)] == [202] * 3
    assert [run(second, inputs_for(second, synthetic_seed=10 + s)).status_code for s in range(2)] == [202, 429]
    searches = [first.get("/api/tickers/search", params={"q": "app"}).status_code for _ in range(25)]
    assert searches == [200] * 20 + [429] * 5
    # The owner on this PC sends none of Cloudflare's headers and stays unlimited.
    owner = client(app, LOOPBACK)
    assert [run(owner, inputs_for(owner, synthetic_seed=40 + s)).status_code for s in range(6)] == [202] * 6
    assert app.state.rate_limiter.tokens(RUNS, rl.INVALID_FORWARDED_KEY) is not None


def _tunnel_statuses(tmp_path: Path, trusted: str) -> list[int]:
    """30 searches shaped like tunnel traffic through uvicorn's proxy-header middleware: peer
    127.0.0.1, a fixed CF-Connecting-IP, and an X-Forwarded-For whose LEFT part the visitor writes
    (a new address each time) and whose right-most part Cloudflare appended."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    app = make_app(tmp_path, limiter())
    wrapped = ProxyHeadersMiddleware(app, trusted_hosts=trusted)
    c = TestClient(wrapped, client=LOOPBACK)
    return [c.get("/api/tickers/search", params={"q": "app"},
                  headers={"CF-Connecting-IP": "198.51.100.9", "X-Forwarded-For": f"10.0.{i}.1, 198.51.100.9"}
                  ).status_code for i in range(30)]


def test_uvicorns_default_proxy_trust_keeps_one_key_per_visitor(tmp_path: Path) -> None:
    from src.api.__main__ import DEFAULT_FORWARDED_ALLOW_IPS

    # The default trust uses the right-most (Cloudflare-appended) address: the visitor's own bucket.
    assert _tunnel_statuses(tmp_path / "default", DEFAULT_FORWARDED_ALLOW_IPS) == [200] * 20 + [429] * 10
    # Why "*" must never be used: uvicorn then takes the visitor-written left-most entry.
    assert _tunnel_statuses(tmp_path / "star", "*") == [200] * 30


def test_forwarded_allow_ips_star_is_refused_while_the_limits_are_on(tmp_path: Path,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    from src.api.__main__ import DEFAULT_FORWARDED_ALLOW_IPS, forwarded_allow_ips

    def settings(mode: str) -> Settings:
        return Settings(cache_dir=tmp_path / "c", artifact_dir=tmp_path / "a", default_mode="market", rate_limits=mode)

    assert DEFAULT_FORWARDED_ALLOW_IPS == "127.0.0.1,::1"
    with caplog.at_level("WARNING", logger="aqrt.api"):
        assert forwarded_allow_ips(settings("public"), {"FORWARDED_ALLOW_IPS": "*"}) == DEFAULT_FORWARDED_ALLOW_IPS
        assert forwarded_allow_ips(settings("all"), {"FORWARDED_ALLOW_IPS": " * "}) == DEFAULT_FORWARDED_ALLOW_IPS
    assert "FORWARDED_ALLOW_IPS=* is ignored" in caplog.text
    # Anything else is left to uvicorn (it reads FORWARDED_ALLOW_IPS itself); "off" has no limits to protect.
    for env in ({}, {"FORWARDED_ALLOW_IPS": "172.17.0.1"}, {"FORWARDED_ALLOW_IPS": "127.0.0.1,::1"}):
        assert forwarded_allow_ips(settings("public"), env) is None
    assert forwarded_allow_ips(settings("off"), {"FORWARDED_ALLOW_IPS": "*"}) is None


def test_off_and_all_modes(tmp_path: Path) -> None:
    off = make_app(tmp_path / "off", limiter("off"))
    c = client(off)
    assert [run(c, inputs_for(c, synthetic_seed=s)).status_code for s in range(8)] == [202] * 8
    assert [c.get("/api/tickers/search", params={"q": "app"}).status_code for _ in range(30)] == [200] * 30
    assert off.state.rate_limiter.bucket_count() == 0

    everyone = make_app(tmp_path / "all", limiter("all"))
    owner = client(everyone, LOOPBACK)
    assert [run(owner, inputs_for(owner, synthetic_seed=s)).status_code for s in range(5)] == [202] * 4 + [429]
    in_process = TestClient(everyone)  # the default test transport is local use too
    assert run(in_process, inputs_for(in_process, synthetic_seed=9)).status_code == 429  # same "local" bucket


def test_busy_answers_and_refused_submissions_cost_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    queued: list = []
    app = make_app(tmp_path, limiter(), runner=queued.append)  # jobs stay queued: the worker is busy
    c = client(app)
    assert run(c, inputs_for(c, synthetic_seed=1)).status_code == 202
    for seed in range(2, 8):
        busy = run(c, inputs_for(c, synthetic_seed=seed))
        assert busy.status_code == 409 and busy.json()["status"] == "busy"
    assert app.state.rate_limiter.tokens(RUNS, REMOTE[0]) == 3  # only the started job counted

    # A submission that loses a race (busy under the manager's lock) gets its token back.
    free = make_app(tmp_path / "race", limiter())
    monkeypatch.setattr(free.state.jobs, "submit", lambda *a, **k: (409, busy_response("someone-else")))
    c = client(free)
    assert [run(c, inputs_for(c, synthetic_seed=s)).status_code for s in range(6)] == [409] * 6
    assert free.state.rate_limiter.bucket_count(RUNS) == 0  # refunded to full, so forgotten


def test_comparisons_are_limited_per_visitor(tmp_path: Path) -> None:
    clock = Clock()
    app = make_app(tmp_path, limiter(clock=clock))
    c = client(app)
    template = inputs_for(c)
    assert compare(c, ["SPY", "QQQ"], template).status_code == 202
    assert compare(c, ["IWM"], template).status_code == 202
    assert_limited(compare(c, ["DIA"], template), 900,
                   "This free public site limits how often new comparisons can start",
                   "You can start another comparison in about 15 minutes.",
                   "Nothing was started; what you are viewing now is unchanged.")
    # Invalid lists are still a 422 and cost nothing.
    invalid = compare(c, [], template)
    assert invalid.status_code == 422 and invalid.json()["status"] == "invalid"
    # A comparison whose every ticker is already stored computes nothing, so it is free.
    for ticker in ("AAPL", "MSFT"):
        store_fake_result(app, {**template, "ticker": ticker}, f"stored-{ticker}")
    assert compare(c, ["AAPL", "MSFT"], template).status_code == 202
    clock.advance(900)
    assert compare(c, ["DIA"], template).status_code == 202


def test_the_shared_market_data_cap_counts_every_ticker_that_would_download(tmp_path: Path) -> None:
    clock = Clock()
    app = make_app(tmp_path, limiter(clock=clock, market_runs_global=Limit(120, 3600.0, 5)))
    a, b = client(app), client(app, OTHER_REMOTE)
    market = inputs_for(a, mode="market")
    assert compare(a, ["SPY", "QQQ", "IWM"], market).status_code == 202  # 3 of the 5 shared market runs
    assert_limited(compare(b, ["AAPL", "MSFT", "NVDA"], market), 30,
                   "all visitors together", "You can start this comparison in about 30 seconds.",
                   "Comparing fewer tickers may start sooner.")
    assert compare(b, ["AAPL", "MSFT"], market).status_code == 202  # b's own comparisons were not used up
    assert_limited(run(b, {**market, "ticker": "TSLA"}), 30, "You can start another analysis in about 30 seconds.",
                   "synthetic demo data are not counted in this shared limit")
    assert run(b, inputs_for(b, synthetic_seed=3)).status_code == 202  # synthetic data skip the shared cap
    clock.advance(30)
    assert run(b, {**market, "ticker": "TSLA"}).status_code == 202


def test_symbol_search_is_limited_per_visitor_and_globally(tmp_path: Path) -> None:
    clock = Clock()
    # A small shared cap for the test: 60 per minute (one a second) across everyone, burst 30.
    app = make_app(tmp_path, limiter(clock=clock, searches_global=Limit(60, 60.0, 30)))
    c = client(app)
    assert [c.get("/api/tickers/search", params={"q": "app"}).status_code for _ in range(20)] == [200] * 20
    assert_limited(c.get("/api/tickers/search", params={"q": "app"}), 1,
                   "limits how often symbol search can ask the data provider",
                   "the built-in list still works, and you can type any symbol")
    clock.advance(1)  # 60 per minute per visitor: one more search a second (the shared cap is back to 11)
    assert c.get("/api/tickers/search", params={"q": "app"}).status_code == 200
    # Ten more searches by five other visitors use up the shared cap.
    others = [client(app, (f"203.0.113.{20 + i}", 50000)) for i in range(5)]
    statuses = [o.get("/api/tickers/search", params={"q": "ms"}).status_code for o in others for _ in range(2)]
    assert statuses == [200] * 10
    assert_limited(client(app, ("203.0.113.99", 50000)).get("/api/tickers/search", params={"q": "ms"}), 1,
                   "Many visitors are searching right now", "You can search online again in a few seconds.")
    # The owner on this PC is not limited and does not use up the shared cap.
    owner = client(app, LOOPBACK)
    assert [owner.get("/api/tickers/search", params={"q": "ms"}).status_code for _ in range(40)] == [200] * 40


def test_reads_are_never_limited(tmp_path: Path) -> None:
    clock = Clock()
    app = make_app(tmp_path, limiter(clock=clock, searches=Limit(60, 60.0, 1)))
    c = client(app)
    job_id = None
    for seed in range(5):
        resp = run(c, inputs_for(c, synthetic_seed=seed))
        job_id = resp.json().get("job_id") or job_id
    assert run(c, inputs_for(c, synthetic_seed=9)).status_code == 429
    assert compare(c, ["SPY"], inputs_for(c)).status_code == 202
    assert compare(c, ["QQQ"], inputs_for(c)).status_code == 202
    assert compare(c, ["IWM"], inputs_for(c)).status_code == 429
    c.get("/api/tickers/search", params={"q": "app"})
    assert c.get("/api/tickers/search", params={"q": "app"}).status_code == 429
    batch_id = c.get("/api/watchlist").json()["recent"][0]["batch_id"]
    paths = ["/api/health", "/api/meta", "/api/runs", "/api/watchlist", f"/api/watchlist/{batch_id}",
             f"/api/jobs/{job_id}", "/api/tickers/validate?symbol=SPY", "/api/runs/unknown-run/overview",
             "/api/runs/unknown-run/charts/price_volatility", "/api/runs/unknown-run/exports/report.md", "/",
             "/compare", "/openapi.json"]
    for _ in range(30):
        for path in paths:
            assert c.get(path).status_code != 429, path
    assert c.get("/api/health").status_code == 200 and c.get(f"/api/jobs/{job_id}").status_code == 200


def test_openapi_documents_the_429_answers(tmp_path: Path) -> None:
    spec = client(make_app(tmp_path, limiter())).get("/openapi.json").json()
    for path, method in (("/api/runs", "post"), ("/api/watchlist", "post"), ("/api/tickers/search", "get")):
        assert "429" in spec["paths"][path][method]["responses"], path
    assert "429" not in spec["paths"]["/api/runs/{run_id}"]["get"]["responses"]
