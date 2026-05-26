"""
Technical Indicators

Reusable functions for computing technical indicators from OHLCV DataFrames.
All calculations are implemented from scratch using only pandas and numpy —
no external TA libraries are required. Every function accepts a DataFrame with
standard OHLCV columns (open, high, low, close, volume) and returns a
pandas Series, keeping agent code free of raw calculation logic.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd


def calculate_ema(df: pd.DataFrame, period: int, column: str = "close") -> pd.Series:
    """Calculate the Exponential Moving Average (EMA) for a given column.

    Formula:
        EMA_t = price_t * k + EMA_{t-1} * (1 - k)
        where k = 2 / (period + 1)

    Uses pandas ``ewm(span=period, adjust=False)`` which applies the above
    recursive definition exactly, seeding the first value with a simple mean
    of the first ``period`` observations.

    Args:
        df:     OHLCV DataFrame with at least the target column present.
        period: Look-back window that controls the smoothing factor k.
        column: Column to compute the EMA on. Defaults to ``"close"``.

    Returns:
        pandas Series of EMA values aligned to the input index.
    """
    return df[column].ewm(span=period, adjust=False).mean()


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate the Average True Range (ATR).

    True Range (TR) is the greatest of three distances that capture the full
    price movement of a candle, including any gap from the previous close:

        TR = max(high - low,
                 |high - prev_close|,
                 |low  - prev_close|)

    ATR is then the rolling mean of TR over ``period`` bars:

        ATR_t = mean(TR_{t-period+1} ... TR_t)

    Args:
        df:     OHLCV DataFrame with ``high``, ``low``, and ``close`` columns.
        period: Rolling window for averaging True Range. Defaults to 14.

    Returns:
        pandas Series of ATR values aligned to the input index.
        The first ``period - 1`` values will be NaN.
    """
    prev_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return tr.rolling(window=period).mean()


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate the Average Directional Index (ADX).

    ADX measures trend strength on a 0-100 scale regardless of direction.
    Values above 25 typically indicate a trending market.

    Steps:
        1. Directional Movement:
               +DM = high - prev_high  if (+DM > -DM) and (+DM > 0) else 0
               -DM = prev_low - low    if (-DM > +DM) and (-DM > 0) else 0

        2. Smooth over ``period`` bars using a rolling sum:
               smoothed_+DM = rolling_sum(+DM, period)
               smoothed_-DM = rolling_sum(-DM, period)

        3. Directional Indicators (normalised by ATR):
               +DI = 100 * smoothed_+DM / ATR(period)
               -DI = 100 * smoothed_-DM / ATR(period)

        4. Directional Index:
               DX = 100 * |+DI - -DI| / (+DI + -DI)

        5. ADX = rolling mean of DX over ``period`` bars.

    Args:
        df:     OHLCV DataFrame with ``high``, ``low``, and ``close`` columns.
        period: Smoothing window for DM, ATR, and the final ADX mean.
                Defaults to 14.

    Returns:
        pandas Series of ADX values aligned to the input index.
        The first ``2 * period - 1`` values will be NaN due to double
        smoothing.
    """
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    up_move = df["high"] - prev_high
    down_move = prev_low - df["low"]

    # +DM: up move wins and is positive; -DM: down move wins and is positive
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm_series = pd.Series(plus_dm, index=df.index)
    minus_dm_series = pd.Series(minus_dm, index=df.index)

    smoothed_plus_dm = plus_dm_series.rolling(window=period).sum()
    smoothed_minus_dm = minus_dm_series.rolling(window=period).sum()

    atr = calculate_atr(df, period=period)

    plus_di = 100 * smoothed_plus_dm / atr
    minus_di = 100 * smoothed_minus_dm / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)

    adx = dx.rolling(window=period).mean()
    return adx


def calculate_volume_ma(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Calculate the Volume Moving Average (simple rolling mean).

    Formula:
        VolumeMA_t = mean(volume_{t-period+1} ... volume_t)

    Useful for identifying abnormal volume spikes relative to the recent
    average, which can signal institutional activity or trend confirmation.

    Args:
        df:     OHLCV DataFrame with a ``volume`` column.
        period: Rolling window for the mean. Defaults to 20.

    Returns:
        pandas Series of volume moving average values aligned to the input
        index. The first ``period - 1`` values will be NaN.
    """
    return df["volume"].rolling(window=period).mean()


def add_all_indicators(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    ema_trend: int = 200,
    atr_period: int = 14,
    adx_period: int = 14,
    volume_ma_period: int = 20,
) -> pd.DataFrame:
    """Compute and attach all standard indicators to an OHLCV DataFrame.

    Convenience wrapper that calls every indicator function in this module
    and appends the results as new columns on the input DataFrame. Mutates
    and returns the same DataFrame so the call can be chained.

    Added columns:
        * ``ema_fast``   — fast EMA (default 20-period)
        * ``ema_slow``   — slow EMA (default 50-period)
        * ``ema_trend``  — trend EMA (default 200-period)
        * ``atr``        — Average True Range
        * ``adx``        — Average Directional Index
        * ``volume_ma``  — Volume Moving Average

    Args:
        df:               OHLCV DataFrame with ``open``, ``high``, ``low``,
                          ``close``, and ``volume`` columns.
        ema_fast:         Period for the fast EMA. Defaults to 20.
        ema_slow:         Period for the slow EMA. Defaults to 50.
        ema_trend:        Period for the trend EMA. Defaults to 200.
        atr_period:       Look-back window for ATR. Defaults to 14.
        adx_period:       Look-back window for ADX. Defaults to 14.
        volume_ma_period: Rolling window for volume MA. Defaults to 20.

    Returns:
        The input DataFrame with six additional indicator columns appended.
    """
    df["ema_fast"] = calculate_ema(df, period=ema_fast)
    df["ema_slow"] = calculate_ema(df, period=ema_slow)
    df["ema_trend"] = calculate_ema(df, period=ema_trend)
    df["atr"] = calculate_atr(df, period=atr_period)
    df["adx"] = calculate_adx(df, period=adx_period)
    df["volume_ma"] = calculate_volume_ma(df, period=volume_ma_period)

    return df


if __name__ == "__main__":
    import sys
    import os

    # Allow running this file directly from the project root
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from agents.data_agent import get_ohlcv

    print("=== Indicators self-test ===\n")

    df = get_ohlcv("BTC/USDT", timeframe="1h", limit=250)

    if df is None:
        print("Failed to fetch data — aborting test.")
        sys.exit(1)

    df = add_all_indicators(df)

    indicator_cols = ["ema_fast", "ema_slow", "ema_trend", "atr", "adx", "volume_ma"]

    print("Last 5 rows (indicator columns only):")
    print(df[indicator_cols].tail(5).to_string())

    print("\nIndicator ranges (min / max over full series):")
    for col in indicator_cols:
        series = df[col].dropna()
        print(f"  {col:<12}  min={series.min():.4f}   max={series.max():.4f}")
