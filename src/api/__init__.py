"""FastAPI JSON API of VolatilityLab (the backend of the web UI in ``web/``).

``python -m src.api`` serves the API under ``/api`` and, when ``web/dist`` exists, the built
React frontend on the same origin. The contract is ``web/src/api/types.ts``; the Pydantic models
in :mod:`src.api.models` mirror it. Every number comes from :func:`src.pipeline.run_research`
and :mod:`src.reporting`; the API never recomputes or rounds a result. Research and education
only: not investment advice; end-of-day data, not live prices.
"""

from __future__ import annotations

__version__ = "0.4.0"

__all__ = ["__version__"]
