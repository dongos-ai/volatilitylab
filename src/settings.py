"""Runtime settings read from environment variables (see .env.example).

No credentials are needed for the default configuration. If a ``.env`` file exists in the
project root it is loaded with python-dotenv when available; otherwise plain environment
variables (or the defaults below) are used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv  # optional dependency
    except ImportError:
        return
    load_dotenv(env_file, override=False)


DEFAULT_HOST: str = "127.0.0.1"  # never all interfaces by default; containers pass --host explicitly
DEFAULT_PORT: int = 8000
#: ``AQRT_RATE_LIMITS`` (visitor limits of the public site, src/api/ratelimit.py): "public" limits
#: traffic forwarded by the local cloudflared and remote peers (local use stays unlimited), "all"
#: limits everyone including local use (for testing), "off" disables the limits.
RATE_LIMIT_MODES: tuple[str, ...] = ("public", "all", "off")
DEFAULT_RATE_LIMITS: str = "public"
#: ``AQRT_ERROR_DETAILS``: only these values (case-insensitive) show the Python traceback and the
#: exception text of unexpected failures to the browser. Off by default, because the public site
#: must not reveal server paths; the log always has the full traceback.
TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes"})


@dataclass(frozen=True)
class Settings:
    cache_dir: Path
    artifact_dir: Path
    default_mode: str
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    rate_limits: str = DEFAULT_RATE_LIMITS
    error_details: bool = False

    @property
    def experiment_db(self) -> Path:
        return self.artifact_dir / "experiments.sqlite"


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _port(raw: str | None) -> int:
    """``AQRT_PORT`` as an int in 1..65535; anything else falls back to :data:`DEFAULT_PORT`."""
    try:
        port = int(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_PORT
    return port if 1 <= port <= 65535 else DEFAULT_PORT


def rate_limit_mode(raw: str | None) -> str:
    """``AQRT_RATE_LIMITS`` as one of :data:`RATE_LIMIT_MODES` (case-insensitive); anything else,
    including an empty value, means :data:`DEFAULT_RATE_LIMITS` so a typo never removes the limits."""
    value = str(raw or "").strip().lower()
    return value if value in RATE_LIMIT_MODES else DEFAULT_RATE_LIMITS


def env_flag(raw: str | None) -> bool:
    """True only for ``1``, ``true`` or ``yes`` (case-insensitive, surrounding spaces ignored)."""
    return str(raw or "").strip().lower() in TRUE_VALUES


def get_settings() -> Settings:
    _load_dotenv()
    mode = os.environ.get("AQRT_DEFAULT_MODE", "market").strip().lower()
    if mode not in {"market", "synthetic"}:
        mode = "market"
    return Settings(
        cache_dir=_resolve(os.environ.get("AQRT_CACHE_DIR", "data_cache")),
        artifact_dir=_resolve(os.environ.get("AQRT_ARTIFACT_DIR", "artifacts")),
        default_mode=mode,
        host=os.environ.get("AQRT_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST,
        port=_port(os.environ.get("AQRT_PORT")),
        rate_limits=rate_limit_mode(os.environ.get("AQRT_RATE_LIMITS")),
        error_details=env_flag(os.environ.get("AQRT_ERROR_DETAILS")),
    )
