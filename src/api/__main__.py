"""``python -m src.api [--host HOST] [--port PORT]``: serve the API and the built frontend.

Defaults come from :func:`src.settings.get_settings` (``AQRT_HOST``, default ``127.0.0.1``;
``AQRT_PORT``, default ``8000``). The server never listens on all interfaces unless asked to
explicitly (for example ``--host 0.0.0.0`` inside a container).

``FORWARDED_ALLOW_IPS=*`` is refused while the visitor limits are on: uvicorn would then take the
LEFT-most ``X-Forwarded-For`` entry, which the visitor writes (Cloudflare appends the real address
to whatever the visitor sends), so every request could claim a new address. The server then keeps
uvicorn's default ``127.0.0.1,::1`` and logs a warning (:func:`forwarded_allow_ips`).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace

from src.settings import Settings, get_settings

logger = logging.getLogger("aqrt.api")

#: uvicorn's own default for ``forwarded_allow_ips``: trust ``X-Forwarded-For`` from this PC only.
DEFAULT_FORWARDED_ALLOW_IPS = "127.0.0.1,::1"


def forwarded_allow_ips(settings: Settings, environ: Mapping[str, str] | None = None) -> str | None:
    """The ``forwarded_allow_ips`` to pass to uvicorn: ``None`` (uvicorn reads ``FORWARDED_ALLOW_IPS``
    itself) unless that variable is ``*`` while the visitor limits are on; then
    :data:`DEFAULT_FORWARDED_ALLOW_IPS`, with a warning, because ``*`` makes uvicorn use the
    visitor-written left-most ``X-Forwarded-For`` entry and the per-visitor limits stop working."""
    env = os.environ if environ is None else environ
    if str(env.get("FORWARDED_ALLOW_IPS") or "").strip() != "*" or settings.rate_limits == "off":
        return None
    logger.warning("FORWARDED_ALLOW_IPS=* is ignored while the visitor limits are on (AQRT_RATE_LIMITS=%s): "
                   "uvicorn would use the visitor-written left-most X-Forwarded-For address. Using %s instead; "
                   "set FORWARDED_ALLOW_IPS to the exact address cloudflared connects from.",
                   settings.rate_limits, DEFAULT_FORWARDED_ALLOW_IPS)
    return DEFAULT_FORWARDED_ALLOW_IPS


def parse_args(argv: Sequence[str] | None = None, settings: Settings | None = None) -> argparse.Namespace:
    settings = settings or get_settings()
    parser = argparse.ArgumentParser(prog="python -m src.api",
                                     description="Serve VolatilityLab (API + built frontend).")
    parser.add_argument("--host", default=settings.host,
                        help=f"interface to bind (default {settings.host}; AQRT_HOST)")
    parser.add_argument("--port", type=int, default=settings.port, help=f"port (default {settings.port}; AQRT_PORT)")
    parser.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"],
                        help="log level (default info)")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error(f"--port must be between 1 and 65535, got {args.port}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    import uvicorn

    from src.api.app import create_app

    settings = get_settings()
    args = parse_args(argv, settings)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = replace(settings, host=args.host, port=args.port)
    app = create_app(settings)
    shown = f"[{args.host}]" if ":" in args.host else args.host
    logger.info("VolatilityLab: serving on http://%s:%d (API under /api, docs at /docs)", shown, args.port)
    if not app.state.dist_dir.joinpath("index.html").is_file():
        logger.info("web/dist was not found; build the frontend with: npm --prefix web ci && npm --prefix web run build")
    trusted = forwarded_allow_ips(settings)
    extra = {} if trusted is None else {"forwarded_allow_ips": trusted}
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, **extra)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
