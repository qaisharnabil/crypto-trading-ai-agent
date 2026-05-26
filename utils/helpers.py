"""
Helper Utilities

General-purpose functions used across the crypto trading agent system.
All functions are stateless and have no external dependencies beyond the
Python standard library.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timezone
from typing import Any


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_number(value: float, decimals: int | None = None) -> str:
    """Format a number with thousands separators and auto-detected decimal places.

    When ``decimals`` is omitted the precision is chosen from the magnitude
    of ``value`` so that small-price coins (PEPE, SHIB, BONK, LUNC, …)
    display meaningful digits rather than truncating to ``"0.00"``.

    Precision ladder (auto mode):
        * |value| ≥ 1 000  →  2 d.p.   e.g. ``"77,500.00"``
        * |value| ≥ 1      →  4 d.p.   e.g. ``"2,130.4521"``
        * |value| ≥ 0.01   →  6 d.p.   e.g. ``"0.123456"``
        * |value| ≥ 0.0001 →  8 d.p.   e.g. ``"0.00012345"``
        * |value| < 0.0001 → 10 d.p.   e.g. ``"0.0000012345"``

    Args:
        value:    Numeric value to format.
        decimals: Override the auto-detected precision (preserves backwards
                  compatibility with callers that pass an explicit int).

    Returns:
        Formatted string with thousands separators.

    Example::

        >>> format_number(77500)
        '77,500.00'
        >>> format_number(0.00001234)
        '0.0000123400'
        >>> format_number(0.00001234, decimals=8)
        '0.00001234'
    """
    if decimals is not None:
        return f"{value:,.{decimals}f}"

    abs_val = abs(value)
    if abs_val >= 1_000:
        return f"{value:,.2f}"
    elif abs_val >= 1:
        return f"{value:,.4f}"
    elif abs_val >= 0.01:
        return f"{value:,.6f}"
    elif abs_val >= 0.0001:
        return f"{value:,.8f}"
    else:
        return f"{value:,.10f}"


def format_pct(value: float) -> str:
    """Format a decimal value as a signed percentage string.

    Args:
        value: Decimal value (e.g. ``1.25`` for 1.25 %).

    Returns:
        Signed string with two decimal places, e.g. ``"+1.25%"`` or
        ``"-0.52%"``.

    Example::

        >>> format_pct(1.25)
        '+1.25%'
        >>> format_pct(-0.52)
        '-0.52%'
    """
    return f"{value:+.2f}%"


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def get_timestamp() -> str:
    """Return the current UTC timestamp as a human-readable string.

    Returns:
        String in ``"YYYY-MM-DD HH:MM:SS UTC"`` format.

    Example::

        >>> get_timestamp()
        '2026-05-22 17:23:04 UTC'
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Trading maths
# ---------------------------------------------------------------------------

def calculate_rr(entry: float, sl: float, tp: float) -> float:
    """Compute the reward-to-risk ratio for a trade.

    Args:
        entry: Entry price.
        sl:    Stop-loss price.
        tp:    Take-profit price.

    Returns:
        Ratio of reward to risk, rounded to two decimal places.
        Returns ``0.0`` when the risk distance is zero (entry == SL).

    Example::

        >>> calculate_rr(100, 98, 106)   # risk 2, reward 6
        3.0
    """
    risk   = abs(entry - sl)
    reward = abs(tp - entry)
    if risk == 0:
        return 0.0
    return round(reward / risk, 2)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def is_valid_symbol(symbol: str) -> bool:
    """Check whether a symbol string follows the ``BASE/USDT`` convention.

    Args:
        symbol: Symbol string to validate.

    Returns:
        ``True`` when the string contains exactly one ``"/"`` separator and
        the quote currency is ``"USDT"``.

    Example::

        >>> is_valid_symbol("BTC/USDT")
        True
        >>> is_valid_symbol("BTCUSDT")
        False
        >>> is_valid_symbol("BTC/BTC")
        False
    """
    if not isinstance(symbol, str):
        return False
    parts = symbol.split("/")
    return len(parts) == 2 and parts[1] == "USDT" and len(parts[0]) > 0


# ---------------------------------------------------------------------------
# Iteration
# ---------------------------------------------------------------------------

def chunk_list(lst: list[Any], size: int) -> list[list[Any]]:
    """Split a list into consecutive chunks of a fixed maximum size.

    Useful for batching 100 symbols into groups of 10 when hitting
    API endpoints that cap the number of tickers per request.

    Args:
        lst:  The list to split.
        size: Maximum number of elements per chunk (must be ≥ 1).

    Returns:
        List of sub-lists.  The last chunk may be smaller than ``size``.

    Example::

        >>> chunk_list([1, 2, 3, 4, 5], 2)
        [[1, 2], [3, 4], [5]]
    """
    if size < 1:
        raise ValueError(f"chunk size must be ≥ 1, got {size}")
    return [lst[i : i + size] for i in range(0, len(lst), size)]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(format_number(77500))              # 77,500.00      (≥1000 → 2 d.p.)
    print(format_number(2130.4521))          # 2,130.4521     (≥1    → 4 d.p.)
    print(format_number(0.123456))           # 0.123456       (≥0.01 → 6 d.p.)
    print(format_number(0.00012345))         # 0.00012345     (≥0.0001 → 8 d.p.)
    print(format_number(0.0000012345))       # 0.0000012345   (<0.0001 → 10 d.p.)
    print(format_number(77500, decimals=4))  # 77,500.0000    (explicit override)
    print(format_pct(1.25))              # +1.25%
    print(format_pct(-0.52))             # -0.52%
    print(get_timestamp())
    print(calculate_rr(100, 98, 106))    # 3.0
    print(calculate_rr(100, 100, 106))   # 0.0
    print(is_valid_symbol("BTC/USDT"))   # True
    print(is_valid_symbol("BTCUSDT"))    # False
    print(is_valid_symbol("BTC/BTC"))    # False
    print(chunk_list(list(range(25)), 10))  # [[0..9], [10..19], [20..24]]
