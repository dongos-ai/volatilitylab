"""Curated list of liquid US equities and ETFs for the ticker picker.

The list is a convenience for the searchable ticker list of the research setup; any valid symbol can still be
entered manually. Symbols use Yahoo Finance spelling (share classes with a hyphen, e.g.
``BRK-B``). Being in this list is not a recommendation. Picking well-known, surviving
large caps also introduces *survivorship/selection bias* into single-stock studies; see
the methodology notes.
"""

from __future__ import annotations

TICKER_UNIVERSE: list[tuple[str, str]] = [
    # Broad-market, bond, commodity and sector ETFs
    ("SPY", "SPDR S&P 500 ETF Trust"),
    ("QQQ", "Invesco QQQ Trust"),
    ("IWM", "iShares Russell 2000 ETF"),
    ("DIA", "SPDR Dow Jones Industrial Average ETF Trust"),
    ("EFA", "iShares MSCI EAFE ETF"),
    ("EEM", "iShares MSCI Emerging Markets ETF"),
    ("TLT", "iShares 20+ Year Treasury Bond ETF"),
    ("GLD", "SPDR Gold Shares"),
    ("XLK", "Technology Select Sector SPDR Fund"),
    ("XLF", "Financial Select Sector SPDR Fund"),
    ("XLE", "Energy Select Sector SPDR Fund"),
    ("XLV", "Health Care Select Sector SPDR Fund"),
    # Large-cap US equities
    ("AAPL", "Apple Inc."),
    ("MSFT", "Microsoft Corporation"),
    ("NVDA", "NVIDIA Corporation"),
    ("AMZN", "Amazon.com, Inc."),
    ("GOOGL", "Alphabet Inc. (Class A)"),
    ("META", "Meta Platforms, Inc."),
    ("TSLA", "Tesla, Inc."),
    ("BRK-B", "Berkshire Hathaway Inc. (Class B)"),
    ("AVGO", "Broadcom Inc."),
    ("JPM", "JPMorgan Chase & Co."),
    ("BAC", "Bank of America Corporation"),
    ("WFC", "Wells Fargo & Company"),
    ("GS", "The Goldman Sachs Group, Inc."),
    ("V", "Visa Inc."),
    ("MA", "Mastercard Incorporated"),
    ("UNH", "UnitedHealth Group Incorporated"),
    ("JNJ", "Johnson & Johnson"),
    ("LLY", "Eli Lilly and Company"),
    ("ABBV", "AbbVie Inc."),
    ("PFE", "Pfizer Inc."),
    ("MRK", "Merck & Co., Inc."),
    ("PG", "The Procter & Gamble Company"),
    ("KO", "The Coca-Cola Company"),
    ("PEP", "PepsiCo, Inc."),
    ("WMT", "Walmart Inc."),
    ("COST", "Costco Wholesale Corporation"),
    ("HD", "The Home Depot, Inc."),
    ("MCD", "McDonald's Corporation"),
    ("NKE", "NIKE, Inc."),
    ("DIS", "The Walt Disney Company"),
    ("NFLX", "Netflix, Inc."),
    ("AMD", "Advanced Micro Devices, Inc."),
    ("INTC", "Intel Corporation"),
    ("CSCO", "Cisco Systems, Inc."),
    ("ORCL", "Oracle Corporation"),
    ("CRM", "Salesforce, Inc."),
    ("ADBE", "Adobe Inc."),
    ("IBM", "International Business Machines Corporation"),
    ("QCOM", "QUALCOMM Incorporated"),
    ("TXN", "Texas Instruments Incorporated"),
    ("XOM", "Exxon Mobil Corporation"),
    ("CVX", "Chevron Corporation"),
    ("BA", "The Boeing Company"),
    ("CAT", "Caterpillar Inc."),
    ("GE", "GE Aerospace (formerly General Electric Company)"),
    ("T", "AT&T Inc."),
    ("VZ", "Verizon Communications Inc."),
]

BENCHMARK_CHOICES: list[str] = ["SPY", "QQQ", "IWM", "DIA"]

_NAMES: dict[str, str] = dict(TICKER_UNIVERSE)
_SEPARATOR = " — "  # " — "


def _fold(text: str) -> str:
    """Case-fold and treat '.' and '-' as equivalent (BRK.B matches BRK-B)."""
    return text.strip().upper().replace(".", "-")


def search_universe(query: str) -> list[tuple[str, str]]:
    """Case-insensitive search over symbols and names.

    Ranking: exact symbol match, then symbol prefix, then symbol substring, then name
    substring; ties keep the list order. An empty query returns the whole universe.
    '.' and '-' are treated as equivalent so ``brk.b`` finds ``BRK-B`` (a search result the
    user may choose - never an automatic substitution).
    """
    q = _fold(query or "")
    if not q:
        return list(TICKER_UNIVERSE)
    ranked: list[tuple[int, int, tuple[str, str]]] = []
    for pos, (symbol, name) in enumerate(TICKER_UNIVERSE):
        sym = _fold(symbol)
        if sym == q:
            rank = 0
        elif sym.startswith(q):
            rank = 1
        elif q in sym:
            rank = 2
        elif q in _fold(name):
            rank = 3
        else:
            continue
        ranked.append((rank, pos, (symbol, name)))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in ranked]


def format_choice(symbol: str) -> str:
    """``"AAPL — Apple Inc."`` for known symbols; the symbol alone otherwise."""
    name = _NAMES.get(symbol)
    return f"{symbol}{_SEPARATOR}{name}" if name else symbol


def parse_choice(choice: str) -> str:
    """Inverse of :func:`format_choice`: return the symbol part of a formatted choice."""
    return choice.split(_SEPARATOR, 1)[0].strip()


def company_name(symbol: str) -> str | None:
    """Name of a symbol in the universe, or ``None`` if it is not listed."""
    return _NAMES.get(symbol)
