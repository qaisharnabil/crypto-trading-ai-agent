"""
Data Agent

Fetches OHLCV (Open, High, Low, Close, Volume) candlestick data from the
CryptoCompare public API.  Provides a unified interface for retrieving
historical data across multiple symbols and timeframes, normalising every
response into a pandas DataFrame for downstream consumption.

CryptoCompare endpoints used:
    * /data/v2/histominute — per-minute and sub-hour candles
    * /data/v2/histohour   — hourly candles (also used to build 4-hour bars
                             via resampling)
    * /data/v2/histoday    — daily candles
    * /data/top/totalvolfull — top coins ranked by 24-hour USDT volume
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

import pandas as pd
import requests

from config.settings import LIMIT, SYMBOLS, TIMEFRAME

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

BASE_URL = "https://min-api.cryptocompare.com/data/v2"

# Maps a timeframe string to the CryptoCompare endpoint suffix
TIMEFRAME_MAP: dict[str, str] = {
    "1m":  "histominute",
    "5m":  "histominute",
    "15m": "histominute",
    "1h":  "histohour",
    "4h":  "histohour",   # fetched as 1-hour bars, then resampled
    "1d":  "histoday",
}

# The `aggregate` query parameter collapses N source bars into one candle.
# 4h is handled by resampling rather than aggregation, so it is absent here.
LIMIT_MAP: dict[str, int] = {
    "5m":  5,
    "15m": 15,
    "1h":  1,
    "4h":  4,   # unused directly — kept for reference
    "1d":  1,
}

# Default HTTP header (some CDN edges block requests without a User-Agent)
_HEADERS = {"User-Agent": "Mozilla/5.0"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_symbol(symbol: str) -> tuple[str, str]:
    """Split a trading pair string into its base and quote components.

    Args:
        symbol: Pair in slash-separated format, e.g. ``"BTC/USDT"``.

    Returns:
        A two-tuple ``(fsym, tsym)``, e.g. ``("BTC", "USDT")``.

    Raises:
        ValueError: If *symbol* does not contain exactly one ``"/"``
                    separator.
    """
    parts = symbol.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid symbol format: '{symbol}'. Expected 'BASE/QUOTE'.")
    return parts[0].strip(), parts[1].strip()


# ---------------------------------------------------------------------------
# Single-symbol fetch
# ---------------------------------------------------------------------------

def get_ohlcv(
    symbol: str,
    timeframe: str = TIMEFRAME,
    limit: int = LIMIT,
    max_retries: int = 3,
    retry_delay: int = 2,
) -> pd.DataFrame | None:
    """Fetch OHLCV candlestick data for a single symbol from CryptoCompare.

    For most timeframes the function calls the appropriate CryptoCompare
    history endpoint directly, using the ``aggregate`` parameter to request
    multi-minute candles (e.g. ``aggregate=5`` for 5-minute bars).

    **4-hour special case:** CryptoCompare does not have a native 4-hour
    endpoint.  The function instead fetches ``limit * 4`` raw 1-hour bars
    and resamples them with pandas to produce proper OHLCV 4-hour candles.

    Failed requests are retried up to ``max_retries`` times with a
    ``retry_delay``-second pause between attempts before giving up.

    Args:
        symbol:      Trading pair in ``"BASE/QUOTE"`` format, e.g.
                     ``"BTC/USDT"``.
        timeframe:   Candle interval — one of ``"1m"``, ``"5m"``, ``"15m"``,
                     ``"1h"``, ``"4h"``, ``"1d"``.  Defaults to
                     ``settings.TIMEFRAME``.
        limit:       Number of candles to return.  Defaults to
                     ``settings.LIMIT``.
        max_retries: Maximum number of fetch attempts before returning
                     ``None``.  Defaults to 3.
        retry_delay: Seconds to wait between retry attempts.  Defaults to 2.

    Returns:
        A :class:`pandas.DataFrame` indexed by UTC timestamp with columns
        ``open``, ``high``, ``low``, ``close``, ``volume``.  Rows where all
        four price columns are zero (unfilled future bars returned by the
        API) are dropped.  Returns ``None`` after all retries are exhausted.
    """
    for attempt in range(max_retries):
        try:
            fsym, tsym = parse_symbol(symbol)

            endpoint = TIMEFRAME_MAP.get(timeframe)
            if endpoint is None:
                raise ValueError(f"Unsupported timeframe: '{timeframe}'.")

            is_4h       = timeframe == "4h"
            fetch_limit = limit * 4 if is_4h else limit
            aggregate   = 1 if is_4h else LIMIT_MAP.get(timeframe, 1)

            url = (
                f"{BASE_URL}/{endpoint}"
                f"?fsym={fsym}&tsym={tsym}"
                f"&limit={fetch_limit}&aggregate={aggregate}"
            )

            response = requests.get(url, headers=_HEADERS, timeout=15)
            response.raise_for_status()
            payload = response.json()

            raw_candles = payload["Data"]["Data"]

            records = [
                {
                    "timestamp": pd.to_datetime(item["time"], unit="s", utc=True),
                    "open":      item["open"],
                    "high":      item["high"],
                    "low":       item["low"],
                    "close":     item["close"],
                    "volume":    item["volumefrom"],
                }
                for item in raw_candles
            ]

            df = pd.DataFrame(records)
            df.set_index("timestamp", inplace=True)

            # Drop zero-filled placeholder candles the API sometimes appends
            df = df[~((df["open"] == 0) & (df["high"] == 0)
                      & (df["low"] == 0) & (df["close"] == 0))]

            if is_4h:
                df = (
                    df.resample("4h")
                    .agg(
                        {
                            "open":   "first",
                            "high":   "max",
                            "low":    "min",
                            "close":  "last",
                            "volume": "sum",
                        }
                    )
                    .dropna()
                    .tail(limit)
                )

            print(f"[DataAgent] Fetched {symbol} {timeframe} — {len(df)} candles")
            return df

        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[DataAgent] Retry {attempt + 1}/{max_retries} for {symbol} ({timeframe})...")
                time.sleep(retry_delay)
            else:
                print(f"[DataAgent] Error fetching {symbol} ({timeframe}): {e}")
                return None


# ---------------------------------------------------------------------------
# Multi-symbol batch
# ---------------------------------------------------------------------------

def get_multiple_ohlcv(
    symbols: list[str] = SYMBOLS,
    timeframe: str = TIMEFRAME,
    limit: int = LIMIT,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV data for a list of symbols with rate-limit protection.

    Calls :func:`get_ohlcv` for every symbol and inserts a 0.5-second pause
    between requests to stay well within CryptoCompare's free-tier rate
    limit.  Symbols whose fetch returns ``None`` are skipped with a warning
    so one bad symbol never blocks the rest of the batch.

    Args:
        symbols:   List of trading pairs, e.g. ``["BTC/USDT", "ETH/USDT"]``.
                   Defaults to ``settings.SYMBOLS``.
        timeframe: Candle interval applied to every symbol.  Defaults to
                   ``settings.TIMEFRAME``.
        limit:     Number of candles per symbol.  Defaults to
                   ``settings.LIMIT``.

    Returns:
        A dict mapping each successfully fetched symbol to its DataFrame,
        e.g. ``{"BTC/USDT": <DataFrame>, "ETH/USDT": <DataFrame>}``.
        Failed symbols are absent from the dict.
    """
    data: dict[str, pd.DataFrame] = {}

    for symbol in symbols:
        df = get_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if df is not None:
            data[symbol] = df
        else:
            print(f"[DataAgent] Skipping {symbol} — no data returned.")

        time.sleep(0.5)

    return data


# ---------------------------------------------------------------------------
# Symbol discovery
# ---------------------------------------------------------------------------

def get_top_symbols_from_cryptocompare(limit: int = 100) -> list[str]:
    """Fetch the top coins by 24-hour USDT volume from CryptoCompare.

    Calls the ``/data/top/totalvolfull`` endpoint and applies a multi-stage
    quality filter to the raw coin list before returning tradeable symbols:

    Filters applied (in order):
        1. **Stablecoins** — USDT, USDC, BUSD, DAI, TUSD, FDUSD, USDP, USDS
        2. **Versioned / numeric tokens** — any ticker containing a digit
           (e.g. ``BOBOV1``, ``USDV2``) is excluded.
        3. **Length bounds** — tickers shorter than 2 or longer than 10
           characters are excluded to remove single-letter anomalies and
           suspiciously long unknown tokens.

    Args:
        limit: Maximum number of coins to request from the API before
               filtering is applied.  Defaults to 100.

    Returns:
        A list of symbol strings like ``["BTC/USDT", "ETH/USDT", ...]``.
        Falls back to ``["BTC/USDT", "ETH/USDT"]`` on any exception.
    """
    # Expanded stablecoin exclusion list (checked as a set for O(1) lookup)
    STABLECOINS = {
        "USDT", "USDC", "BUSD", "DAI", "TUSD", "FDUSD", "USDP", "USDS",
    }

    try:
        url = (
            f"https://min-api.cryptocompare.com/data/top/totalvolfull"
            f"?limit={limit}&tsym=USDT"
        )
        response = requests.get(url, headers=_HEADERS, timeout=15)
        response.raise_for_status()
        payload = response.json()

        filtered = []
        for coin in payload["Data"]:
            name = coin.get("CoinInfo", {}).get("Name", "")

            # 1. Skip stablecoins
            if name in STABLECOINS:
                continue
            # 2. Skip versioned/numeric tokens (e.g. BOBOV1, USDV2)
            if any(char.isdigit() for char in name):
                continue
            # 3. Skip suspiciously short or long tickers
            if len(name) < 2 or len(name) > 10:
                continue

            filtered.append(f"{name}/USDT")

        symbols = filtered

        print(f"[DataAgent] Found {len(symbols)} tradeable symbols")
        return symbols

    except Exception as e:
        print(f"[DataAgent] Failed to fetch top symbols: {e}")
        return ["BTC/USDT", "ETH/USDT"]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== DataAgent self-test ===\n")

    # --- Test 1: BTC/USDT 1h ---
    print("Test 1: BTC/USDT 1h (limit=10)")
    df1 = get_ohlcv("BTC/USDT", timeframe="1h", limit=10)
    if df1 is not None:
        print(df1.tail(5).to_string())
    print()

    # --- Test 2: ETH/USDT 4h ---
    print("Test 2: ETH/USDT 4h (limit=10)")
    df2 = get_ohlcv("ETH/USDT", timeframe="4h", limit=10)
    if df2 is not None:
        print(df2.tail(5).to_string())
    print()

    # --- Test 3: Top symbols ---
    print("Test 3: Top symbols (limit=10)")
    top = get_top_symbols_from_cryptocompare(limit=10)
    print(top)
    print()

    # --- Test 4: Multi-symbol batch ---
    print("Test 4: get_multiple_ohlcv BTC+ETH 1h (limit=5)")
    batch = get_multiple_ohlcv(["BTC/USDT", "ETH/USDT"], timeframe="1h", limit=5)
    for sym, df in batch.items():
        print(f"  {sym}: shape={df.shape}")
