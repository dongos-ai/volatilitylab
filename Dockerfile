# VolatilityLab — reproducible deployment (FastAPI API + built React frontend).
#
# Stage 1 builds the frontend with the same Node.js version it was developed with.
# Stage 2 installs the tested Python dependencies and serves both the JSON API and the static
# frontend from one uvicorn process. Nothing is downloaded at runtime except market data
# (and only when the user runs research in market-data mode).

# ---------------------------------------------------------------------------------------
# Stage 1: build web/dist
# ---------------------------------------------------------------------------------------
FROM node:24.19.0-slim AS web

WORKDIR /build
# design/tokens.json is imported by the frontend build (single source of design tokens)
COPY design/ design/
COPY research/intraday/ research/intraday/
COPY research/industry/evidence/summary.json research/industry/evidence/summary.json
COPY research/industry/controls.json research/industry/controls.json
COPY research/calibration/evidence/earlier/summary.json research/calibration/evidence/earlier/summary.json
COPY research/calibration/evidence/recent/summary.json research/calibration/evidence/recent/summary.json
COPY web/package.json web/package-lock.json web/
RUN npm --prefix web ci --ignore-scripts --no-audit --no-fund
COPY web/ web/
RUN npm --prefix web run build

# ---------------------------------------------------------------------------------------
# Stage 2: Python runtime
# ---------------------------------------------------------------------------------------
FROM python:3.14.4-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AQRT_CACHE_DIR=/app/data_cache \
    AQRT_ARTIFACT_DIR=/app/artifacts \
    AQRT_PORT=8000

WORKDIR /app

COPY requirements.txt requirements-lock.txt ./
RUN python -m pip install -c requirements-lock.txt -r requirements.txt

COPY src/ src/
COPY configs/ configs/
COPY design/ design/
COPY scripts/ scripts/
COPY native/ native/
COPY research/ research/
COPY docs/ docs/
COPY README.md pyproject.toml ./
COPY --from=web /build/web/dist web/dist

# Run as an unprivileged user; cache and artifact directories must be writable.
RUN useradd --create-home appuser \
    && mkdir -p /app/data_cache /app/artifacts \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# The slim image has no curl, so the health check uses Python's standard library.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json,sys,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4); sys.exit(0 if r.status == 200 and json.load(r).get('status') == 'ok' else 1)"

# Inside the container the server must listen on all interfaces so the published port works;
# outside Docker, `python -m src.api` binds to 127.0.0.1 by default.
CMD ["python", "-m", "src.api", "--host", "0.0.0.0", "--port", "8000"]
