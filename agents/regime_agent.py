"""
Regime Agent

Classifies the current market regime as either TREND or RANGE by evaluating
the Average Directional Index (ADX). When ADX exceeds the configured threshold
the market is considered trending; below it the market is considered ranging.
In trending markets the EMA relationship (fast vs slow) reveals whether the
trend is pointing UP or DOWN. The regime label is passed to the Strategy Agent
to select the appropriate trading logic.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from config.settings import ADX_THRESHOLD
from utils.indicators import add_all_indicators


def detect_regime(df: pd.DataFrame, symbol: str) -> dict:
    """Classify the current market regime for a single symbol.

    Reads the most recent row of an indicator-enriched OHLCV DataFrame and
    applies the following rules:

    Regime classification (based on ADX):
        * ADX > ``ADX_THRESHOLD`` (default 25) → ``"TREND"``
        * ADX ≤ ``ADX_THRESHOLD``              → ``"RANGE"``

    Direction (only meaningful in a trending regime):
        * ``ema_fast`` > ``ema_slow`` → ``"UP"``   (bullish trend)
        * ``ema_fast`` < ``ema_slow`` → ``"DOWN"``  (bearish trend)
        * RANGE regime               → ``"NEUTRAL"``

    Trend strength bucket:
        * ADX > 40  → ``"STRONG"``
        * ADX > 25  → ``"MODERATE"``
        * ADX ≤ 25  → ``"WEAK"``

    Args:
        df:     OHLCV DataFrame that already has ``adx``, ``ema_fast``, and
                ``ema_slow`` columns (i.e. after calling
                :func:`utils.indicators.add_all_indicators`).
        symbol: Market symbol string, e.g. ``"BTC/USDT"``. Included in the
                returned dict for easy downstream identification.

    Returns:
        A dict with keys:
            * ``symbol``         — the market symbol
            * ``regime``         — ``"TREND"`` or ``"RANGE"``
            * ``direction``      — ``"UP"``, ``"DOWN"``, or ``"NEUTRAL"``
            * ``adx``            — last ADX value rounded to 2 decimal places
            * ``trend_strength`` — ``"STRONG"``, ``"MODERATE"``, or ``"WEAK"``
    """
    last = df.iloc[-1]

    adx_value = round(float(last["adx"]), 2)

    if adx_value > ADX_THRESHOLD:
        regime = "TREND"
        direction = "UP" if last["ema_fast"] > last["ema_slow"] else "DOWN"
    else:
        regime = "RANGE"
        direction = "NEUTRAL"

    if adx_value > 40:
        trend_strength = "STRONG"
    elif adx_value > 25:
        trend_strength = "MODERATE"
    else:
        trend_strength = "WEAK"

    return {
        "symbol": symbol,
        "regime": regime,
        "direction": direction,
        "adx": adx_value,
        "trend_strength": trend_strength,
    }


def detect_multiple_regimes(
    data_dict: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """Detect market regimes for a batch of symbols.

    For each symbol in *data_dict*, indicators are computed via
    :func:`utils.indicators.add_all_indicators` and the regime is then
    classified via :func:`detect_regime`. Symbols whose DataFrames cannot
    be processed (e.g. too few rows for indicator warm-up) are skipped with
    a printed warning so that one bad symbol never blocks the rest.

    Args:
        data_dict: Mapping of symbol → OHLCV DataFrame as returned by
                   :func:`agents.data_agent.get_multiple_ohlcv`. The
                   DataFrames need *not* have indicators pre-computed —
                   this function handles that step.

    Returns:
        A dict mapping each successfully processed symbol to its regime
        result dict (same structure as :func:`detect_regime`'s return
        value). Symbols that failed are absent from the result.

    Example::

        {
            "BTC/USDT": {
                "symbol": "BTC/USDT",
                "regime": "TREND",
                "direction": "UP",
                "adx": 32.5,
                "trend_strength": "MODERATE",
            },
            "ETH/USDT": { ... },
        }
    """
    results: dict[str, dict] = {}

    for symbol, df in data_dict.items():
        try:
            df = add_all_indicators(df)
            result = detect_regime(df, symbol)
            results[symbol] = result
        except Exception as e:
            print(f"[RegimeAgent] Skipping {symbol} — {e}")

    return results


if __name__ == "__main__":
    import sys
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from agents.data_agent import get_multiple_ohlcv
    from config.settings import SYMBOLS, TIMEFRAME

    print("=== RegimeAgent self-test ===\n")

    data = get_multiple_ohlcv(symbols=SYMBOLS, timeframe=TIMEFRAME, limit=250)

    if not data:
        print("No data fetched — aborting test.")
        sys.exit(1)

    regimes = detect_multiple_regimes(data)

    for symbol, r in regimes.items():
        print(
            f"{r['symbol']:<12} | "
            f"Regime: {r['regime']:<6} | "
            f"Direction: {r['direction']:<8} | "
            f"ADX: {r['adx']:<6} | "
            f"Strength: {r['trend_strength']}"
        )
