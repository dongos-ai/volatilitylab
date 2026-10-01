"""Shared pytest fixtures and options."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-network", action="store_true", default=False,
                     help="run tests that download real market data")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-network"):
        return
    skip = pytest.mark.skip(reason="needs --run-network (downloads real market data)")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


def make_price_frame(n: int = 600, seed: int = 0, start: str = "2015-01-02",
                     vol: float = 0.01) -> pd.DataFrame:
    """Small, deterministic standard price frame (see docs/architecture.md §2)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n, name="date")
    r = rng.normal(0.0003, vol, size=n)
    close = 100 * np.exp(np.cumsum(r))
    gap = rng.normal(0, vol / 3, size=n)
    open_ = close * np.exp(-r) * np.exp(gap)
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, size=n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, size=n)))
    volume = rng.lognormal(15, 0.3, size=n)
    return pd.DataFrame(
        {
            "open": open_, "high": high, "low": low, "close": close, "volume": volume,
            "raw_close": close, "adj_factor": 1.0, "dividends": 0.0, "splits": 0.0,
        },
        index=idx,
    )


@pytest.fixture
def price_frame() -> pd.DataFrame:
    return make_price_frame()


@pytest.fixture
def fixed_today() -> date:
    return date(2026, 9, 29)
