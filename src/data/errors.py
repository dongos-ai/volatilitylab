"""Domain errors. Every message is written for the end user of the research terminal."""

from __future__ import annotations


class ResearchError(Exception):
    """Base class for expected, user-facing research-pipeline errors."""


class InvalidTickerError(ResearchError):
    """The ticker symbol is malformed."""


class TickerNotFoundError(ResearchError):
    """The data provider returned no observations for the ticker."""


class DataProviderError(ResearchError):
    """The provider could not be reached or returned an unusable response."""


class InvalidDateRangeError(ResearchError):
    """The requested historical date range is invalid."""


class InsufficientHistoryError(ResearchError):
    """Not enough sessions for the requested research protocol."""


class DataQualityError(ResearchError):
    """No usable observations remain after data-quality cleaning."""
