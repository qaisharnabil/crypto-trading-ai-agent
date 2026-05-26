"""
On-Chain Agent — Wyckoff Proxy + Derivatives Analysis

Provides multi-layer market intelligence using only price, volume, and
publicly available derivatives data — no private blockchain node required.

Three analytical layers are combined into a single composite score:

    Layer 1 — Wyckoff Proxy  (30 %)
        Classifies market phase (Accumulation / Markup / Distribution /
        Markdown / Neutral) from price trend and relative volume.

    Layer 2 — Derivatives    (50 %)
        Open Interest trend from Binance Futures API, and Cumulative Volume
        Delta (CVD) approximated from candle direction.

    Layer 3 — Volume / MCap  (10 %) + Volatility (10 %)
        24-hour volume-to-market-cap ratio from CoinGecko and intraday
        volatility consistency from OHLCV data.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

import numpy as np
import pandas as pd
import requests

from config.settings import LIMIT, SYMBOLS, TIMEFRAME
from utils.indicators import add_all_indicators

# ---------------------------------------------------------------------------
# CoinGecko ID lookup for volume/mcap ratio
# ---------------------------------------------------------------------------
COINGECKO_ID_MAP: dict[str, str] = {
    "BTC":   "bitcoin",
    "ETH":   "ethereum",
    "BNB":   "binancecoin",
    "SOL":   "solana",
    "XRP":   "ripple",
    "ADA":   "cardano",
    "DOGE":  "dogecoin",
    "TRX":   "tron",
    "LTC":   "litecoin",
    "DOT":   "polkadot",
    "MATIC": "matic-network",
    "AVAX":  "avalanche-2",
    "LINK":  "chainlink",
    "UNI":   "uniswap",
    "ATOM":  "cosmos",
    "ETC":   "ethereum-classic",
    "XLM":   "stellar",
    "NEAR":  "near",
    "APT":   "aptos",
    "HYPE":  "hyperliquid",
}

_HEADERS = {"User-Agent": "Mozilla/5.0"}


# ===========================================================================
# SECTION 1 — WYCKOFF PROXY ANALYSIS
# ===========================================================================

def analyze_volume_trend(df: pd.DataFrame) -> dict:
    """Classify recent volume activity relative to the historical baseline.

    Compares the mean volume of the last 5 candles against the mean of the
    20 candles immediately preceding them (positions -25 to -5).  A guard
    is applied for zero-volume baselines to avoid division errors.

    Thresholds:
        * ratio > 1.5 → ``"HIGH"``   — participation surge (breakout /
          capitulation)
        * ratio < 0.7 → ``"LOW"``    — volume drying up (distribution /
          consolidation)
        * otherwise   → ``"NORMAL"``

    Args:
        df: OHLCV DataFrame with a ``volume`` column.  Requires ≥ 25 rows.

    Returns:
        dict with keys:
            * ``volume_trend``   — ``"HIGH"``, ``"LOW"``, or ``"NORMAL"``
            * ``volume_ratio``   — recent ÷ historical mean, rounded to 2 d.p.
            * ``is_high_volume`` — ``True`` only when trend is ``"HIGH"``
    """
    recent_vol     = df["volume"].iloc[-5:].mean()
    historical_vol = df["volume"].iloc[-25:-5].mean()

    # Guard against zero baseline (e.g. thinly-traded pair)
    if historical_vol == 0:
        return {"volume_trend": "NORMAL", "volume_ratio": 1.0, "is_high_volume": False}

    volume_ratio = round(float(recent_vol / historical_vol), 2)

    if volume_ratio > 1.5:
        volume_trend, is_high_volume = "HIGH", True
    elif volume_ratio < 0.7:
        volume_trend, is_high_volume = "LOW", False
    else:
        volume_trend, is_high_volume = "NORMAL", False

    return {
        "volume_trend":   volume_trend,
        "volume_ratio":   volume_ratio,
        "is_high_volume": is_high_volume,
    }


def analyze_price_trend(df: pd.DataFrame) -> dict:
    """Classify the current price trend via EMA alignment and range tightness.

    Uses the most recent candle's close, ``ema_fast``, and ``ema_slow`` to
    determine directional bias, and the 10-candle high-low range (as a
    percentage of the current close) to detect sideways / consolidation
    conditions.

    Trend rules (applied in order):
        * close > ema_fast > ema_slow → ``"UPTREND"``
        * close < ema_fast < ema_slow → ``"DOWNTREND"``
        * anything else               → ``"SIDEWAYS"``

    Sideways flag: ``True`` when the 10-candle range is < 3 % of close,
    indicating a tight consolidation regardless of EMA alignment.

    Args:
        df: Indicator-enriched DataFrame (must have ``ema_fast`` and
            ``ema_slow`` columns, i.e. after
            :func:`utils.indicators.add_all_indicators`).

    Returns:
        dict with keys:
            * ``price_trend``       — ``"UPTREND"``, ``"DOWNTREND"``, or
              ``"SIDEWAYS"``
            * ``is_sideways``       — ``True`` when 10-candle range < 3 %
            * ``range_pct``         — high-low range of last 10 candles as %
              of current close, rounded to 2 d.p.
            * ``price_vs_ema_fast`` — % distance close is above/below fast EMA
            * ``price_vs_ema_slow`` — % distance close is above/below slow EMA
    """
    last = df.iloc[-1]

    close    = float(last["close"])
    ema_fast = float(last["ema_fast"])
    ema_slow = float(last["ema_slow"])

    price_vs_ema_fast = round((close - ema_fast) / ema_fast * 100, 2)
    price_vs_ema_slow = round((close - ema_slow) / ema_slow * 100, 2)

    range_pct   = round(
        (df["high"].tail(10).max() - df["low"].tail(10).min()) / close * 100, 2
    )
    is_sideways = range_pct < 3.0

    if close > ema_fast and ema_fast > ema_slow:
        price_trend = "UPTREND"
    elif close < ema_fast and ema_fast < ema_slow:
        price_trend = "DOWNTREND"
    else:
        price_trend = "SIDEWAYS"

    return {
        "price_trend":       price_trend,
        "is_sideways":       is_sideways,
        "range_pct":         range_pct,
        "price_vs_ema_fast": price_vs_ema_fast,
        "price_vs_ema_slow": price_vs_ema_slow,
    }


def classify_wyckoff_phase(
    price_analysis: dict,
    volume_analysis: dict,
) -> dict:
    """Map price and volume conditions to a Wyckoff-inspired market phase.

    Evaluation order matters — later conditions would shadow earlier ones
    if not for the explicit sequencing below:

    +----------------+--------------------------------------------------+
    | Phase          | Condition                                        |
    +================+==================================================+
    | ACCUMULATION   | is_sideways=True  AND  is_high_volume=True       |
    +----------------+--------------------------------------------------+
    | DISTRIBUTION   | UPTREND  AND  volume_trend="LOW"                 |
    +----------------+--------------------------------------------------+
    | MARKUP         | UPTREND  AND  is_high_volume=True                |
    +----------------+--------------------------------------------------+
    | MARKDOWN       | DOWNTREND  AND  is_high_volume=True              |
    +----------------+--------------------------------------------------+
    | NEUTRAL        | Everything else                                  |
    +----------------+--------------------------------------------------+

    Score and signal mapping:
        * ACCUMULATION → BULLISH, 0.8
        * MARKUP       → BULLISH, 0.9
        * DISTRIBUTION → BEARISH, 0.2
        * MARKDOWN     → BEARISH, 0.1
        * NEUTRAL      → NEUTRAL, 0.5

    Args:
        price_analysis:  Dict from :func:`analyze_price_trend`.
        volume_analysis: Dict from :func:`analyze_volume_trend`.

    Returns:
        dict with keys ``phase``, ``signal``, and ``score``.
    """
    price_trend    = price_analysis["price_trend"]
    is_sideways    = price_analysis["is_sideways"]
    volume_trend   = volume_analysis["volume_trend"]
    is_high_volume = volume_analysis["is_high_volume"]

    if is_sideways and is_high_volume:
        phase, signal, score = "ACCUMULATION", "BULLISH", 0.8
    elif price_trend == "UPTREND" and volume_trend == "LOW":
        phase, signal, score = "DISTRIBUTION", "BEARISH", 0.2
    elif price_trend == "UPTREND" and is_high_volume:
        phase, signal, score = "MARKUP", "BULLISH", 0.9
    elif price_trend == "DOWNTREND" and is_high_volume:
        phase, signal, score = "MARKDOWN", "BEARISH", 0.1
    else:
        phase, signal, score = "NEUTRAL", "NEUTRAL", 0.5

    return {"phase": phase, "signal": signal, "score": score}


# ===========================================================================
# SECTION 2 — DERIVATIVES ANALYSIS
# ===========================================================================

def get_open_interest_proxy(df: pd.DataFrame, symbol: str) -> dict:
    """Estimate Open Interest activity from volume acceleration and momentum.

    Because exchange futures APIs are often unavailable or require
    authentication, this function constructs an OI *proxy* entirely from
    OHLCV data.  Three sub-signals are combined into a composite score:

    1. **Volume acceleration** — fraction of the last 4 inter-candle volume
       changes that are positive (i.e. each candle has higher volume than
       the previous one).  Rising successive volumes suggest new positions
       are being opened.

    2. **Momentum consistency** — fraction of the last 10 candles that close
       in the dominant direction (bullish or bearish).  High consistency
       implies directional conviction rather than choppy noise.

    3. **Volume spike ratio** — mean volume of the last 5 candles divided by
       the mean of the 15 candles before that.  Capped at 1.0 after halving
       so that extreme spikes don't dominate the composite.

    Composite weights:
        * vol_acceleration      × 0.40
        * momentum_consistency  × 0.35
        * min(vol_ratio / 2, 1) × 0.25

    Signal thresholds:
        * score ≥ 0.70 → ``"STRONG_INTEREST"``
        * score ≥ 0.55 → ``"GROWING"``
        * score ≤ 0.30 → ``"DECLINING"``
        * otherwise    → ``"NEUTRAL"``

    Args:
        df:     OHLCV DataFrame with at least 20 rows.
        symbol: Market symbol string (used only for error messages).

    Returns:
        dict with keys:
            * ``oi_signal``     — one of the four labels above
            * ``oi_score``      — composite proxy score in [0.0, 1.0]
            * ``oi_change_pct`` — ``(vol_ratio − 1) × 100``, a volume-based
              surrogate for OI percentage change
            * ``available``     — always ``True`` on success
            * ``source``        — ``"proxy"`` to flag the estimation method

        Returns a neutral fallback dict (``available=False``) on any
        exception.
    """
    try:
        last_10 = df.tail(10).copy()
        last_5  = df.tail(5).copy()

        # 1. Volume acceleration — pct_change gives 4 values for 5 candles
        vol_changes          = last_5["volume"].pct_change().dropna()
        positive_vol_changes = (vol_changes > 0).sum()
        vol_acceleration     = round(positive_vol_changes / len(vol_changes), 2)

        # 2. Momentum consistency — dominant candle direction over last 10
        last_10["is_bullish"]  = last_10["close"] > last_10["open"]
        bullish_count          = last_10["is_bullish"].sum()
        bearish_count          = len(last_10) - bullish_count
        momentum_consistency   = round(max(bullish_count, bearish_count) / len(last_10), 2)

        # 3. Volume spike — last 5 vs preceding 15
        recent_vol = last_5["volume"].mean()
        base_vol   = df.tail(20).head(15)["volume"].mean()
        vol_ratio  = round(recent_vol / base_vol, 2) if base_vol > 0 else 1.0

        # Composite OI proxy score
        oi_proxy_score = round(
            vol_acceleration           * 0.40
            + momentum_consistency     * 0.35
            + min(vol_ratio / 2, 1.0)  * 0.25,
            2,
        )

        if oi_proxy_score >= 0.70:
            oi_signal = "STRONG_INTEREST"
        elif oi_proxy_score >= 0.55:
            oi_signal = "GROWING"
        elif oi_proxy_score <= 0.30:
            oi_signal = "DECLINING"
        else:
            oi_signal = "NEUTRAL"

        return {
            "oi_signal":     oi_signal,
            "oi_score":      oi_proxy_score,
            "oi_change_pct": round((vol_ratio - 1) * 100, 2),
            "available":     True,
            "source":        "proxy",
        }

    except Exception as e:
        print(f"[OnChainAgent] OI proxy failed for {symbol}: {e}")
        return {
            "oi_signal":     "NEUTRAL",
            "oi_score":      0.5,
            "oi_change_pct": 0.0,
            "available":     False,
            "source":        "proxy",
        }


def calculate_cvd(df: pd.DataFrame) -> dict:
    """Approximate Cumulative Volume Delta (CVD) from candle direction.

    CVD is a proxy for net buying/selling pressure.  Each candle contributes
    its full volume as a positive delta (bullish candle: close ≥ open) or
    negative delta (bearish candle: close < open).  The cumulative sum is
    then compared over the last 20 candles.

    Signal logic (CVD trend vs price trend):
        * CVD rising  + price up   → ``"BULLISH_CONFIRMED"``  (score 0.9)
        * CVD rising  + price down → ``"BULLISH_DIVERGENCE"`` (score 0.7)
        * CVD falling + price down → ``"BEARISH_CONFIRMED"``  (score 0.1)
        * CVD falling + price up   → ``"BEARISH_DIVERGENCE"`` (score 0.3)
        * CVD flat                 → ``"NEUTRAL"``             (score 0.5)

    Price direction is determined by comparing ``ema_fast`` to ``ema_slow``
    in the last row.

    Args:
        df: Indicator-enriched OHLCV DataFrame (needs ``ema_fast`` and
            ``ema_slow``).

    Returns:
        dict with keys:
            * ``cvd_signal``  — one of the five labels above
            * ``cvd_score``   — float in {0.1, 0.3, 0.5, 0.7, 0.9}
            * ``cvd_change``  — raw CVD change over last 20 candles
            * ``cvd_current`` — most recent cumulative CVD value

        Returns a neutral fallback dict on any exception.
    """
    _default = {
        "cvd_signal": "NEUTRAL", "cvd_score": 0.5,
        "cvd_change": 0.0, "cvd_current": 0.0,
    }
    try:
        df = df.copy()
        df["delta"] = df.apply(
            lambda row: row["volume"] if row["close"] >= row["open"] else -row["volume"],
            axis=1,
        )
        df["cvd"] = df["delta"].cumsum()

        cvd_start   = float(df["cvd"].iloc[-20])
        cvd_end     = float(df["cvd"].iloc[-1])
        cvd_change  = round(cvd_end - cvd_start, 4)
        cvd_current = round(cvd_end, 4)

        last          = df.iloc[-1]
        price_up      = float(last["ema_fast"]) > float(last["ema_slow"])

        if cvd_change > 0 and price_up:
            cvd_signal, cvd_score = "BULLISH_CONFIRMED",  0.9
        elif cvd_change > 0 and not price_up:
            cvd_signal, cvd_score = "BULLISH_DIVERGENCE", 0.7
        elif cvd_change < 0 and not price_up:
            cvd_signal, cvd_score = "BEARISH_CONFIRMED",  0.1
        elif cvd_change < 0 and price_up:
            cvd_signal, cvd_score = "BEARISH_DIVERGENCE", 0.3
        else:
            cvd_signal, cvd_score = "NEUTRAL", 0.5

        return {
            "cvd_signal":  cvd_signal,
            "cvd_score":   cvd_score,
            "cvd_change":  cvd_change,
            "cvd_current": cvd_current,
        }

    except Exception as e:
        print(f"[OnChainAgent] CVD calculation failed: {e}")
        return _default


def get_volume_mcap_ratio(symbol: str) -> dict:
    """Vol/MCap ratio — disabled to avoid CoinGecko rate limits.

    Returns a neutral stub with ``score=0.5`` so the composite on-chain
    score is unaffected by this layer.  Re-enable by restoring the
    CoinGecko implementation once rate-limit concerns are resolved.

    Args:
        symbol: Trading pair string (unused while disabled).

    Returns:
        dict with ``available=False``, ``score=0.5``, and
        ``signal="UNAVAILABLE"``.
    """
    return {
        "ratio":     0.0,
        "signal":    "UNAVAILABLE",
        "score":     0.5,
        "available": False,
    }


def get_volatility_score(df: pd.DataFrame) -> dict:
    """Score intraday volatility consistency from the last 20 candles.

    Measures how many of the last 10 candles have an intraday range
    (high − low) greater than the 20-candle average range.  A higher
    proportion indicates that volatility is sustained rather than a one-off
    spike.

    Activity thresholds:
        * score ≥ 0.7 → ``"HIGH_ACTIVITY"``
        * score ≥ 0.4 → ``"MODERATE_ACTIVITY"``
        * otherwise   → ``"LOW_ACTIVITY"``

    Args:
        df: OHLCV DataFrame.  Requires ≥ 20 rows.

    Returns:
        dict with keys:
            * ``volatility_signal`` — one of the three activity labels
            * ``volatility_score``  — fraction of active candles in [0.0, 1.0]
            * ``avg_range_pct``     — 20-candle average (high − low) / close %
    """
    recent_20   = df.tail(20).copy()
    close_price = float(df.iloc[-1]["close"])

    avg_range_pct = round(
        float(((recent_20["high"] - recent_20["low"]) / recent_20["close"]).mean() * 100), 2
    )

    last_10        = df.tail(10).copy()
    range_per_candle = (last_10["high"] - last_10["low"]) / last_10["close"] * 100
    active_candles = int((range_per_candle > avg_range_pct).sum())
    volatility_score = round(active_candles / 10, 2)

    if volatility_score >= 0.7:
        volatility_signal = "HIGH_ACTIVITY"
    elif volatility_score >= 0.4:
        volatility_signal = "MODERATE_ACTIVITY"
    else:
        volatility_signal = "LOW_ACTIVITY"

    return {
        "volatility_signal": volatility_signal,
        "volatility_score":  volatility_score,
        "avg_range_pct":     avg_range_pct,
    }


# ===========================================================================
# SECTION 3 — MASTER FUNCTION
# ===========================================================================

def analyze_onchain(df: pd.DataFrame, symbol: str) -> dict:
    """Run the full on-chain proxy + derivatives pipeline for one symbol.

    Executes all seven analysis sub-functions and combines their scores into
    a single weighted composite:

        composite = (
            wyckoff.score        × 0.30 +
            oi.oi_score          × 0.25 +
            cvd.cvd_score        × 0.25 +
            volatility.score     × 0.10 +
            volume_mcap.score    × 0.10
        )

    Final signal thresholds:
        * composite ≥ 0.65 → ``"BULLISH"``
        * composite ≤ 0.35 → ``"BEARISH"``
        * otherwise        → ``"NEUTRAL"``

    Args:
        df:     Raw OHLCV DataFrame as returned by the Data Agent.
        symbol: Market symbol string, e.g. ``"BTC/USDT"``.

    Returns:
        dict with keys:
            * ``symbol``          — the market symbol
            * ``phase``           — Wyckoff phase label
            * ``signal``          — ``"BULLISH"``, ``"BEARISH"``, or
              ``"NEUTRAL"``
            * ``composite_score`` — weighted aggregate score, rounded to 2 d.p.
            * ``details``         — nested dict containing the raw output from
              all seven sub-functions plus top-level ``price_trend``,
              ``volume_trend``, and ``volume_ratio`` for easy access.
    """
    df = add_all_indicators(df)

    volume_analysis = analyze_volume_trend(df)
    price_analysis  = analyze_price_trend(df)
    wyckoff         = classify_wyckoff_phase(price_analysis, volume_analysis)
    oi              = get_open_interest_proxy(df, symbol)
    cvd             = calculate_cvd(df)
    vol_score       = get_volatility_score(df)
    mcap_ratio      = get_volume_mcap_ratio(symbol)

    composite_score = round(
        wyckoff["score"]            * 0.30
        + oi["oi_score"]            * 0.25
        + cvd["cvd_score"]          * 0.25
        + vol_score["volatility_score"] * 0.10
        + mcap_ratio["score"]       * 0.10,
        2,
    )

    if composite_score >= 0.65:
        final_signal = "BULLISH"
    elif composite_score <= 0.35:
        final_signal = "BEARISH"
    else:
        final_signal = "NEUTRAL"

    return {
        "symbol":          symbol,
        "phase":           wyckoff["phase"],
        "signal":          final_signal,
        "composite_score": composite_score,
        "details": {
            "wyckoff":        wyckoff,
            "open_interest":  oi,
            "cvd":            cvd,
            "volatility":     vol_score,
            "volume_mcap":    mcap_ratio,
            "price_trend":    price_analysis["price_trend"],
            "volume_trend":   volume_analysis["volume_trend"],
            "volume_ratio":   volume_analysis["volume_ratio"],
        },
    }


def analyze_multiple_onchain(
    data_dict: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """Run on-chain + derivatives analysis for a batch of symbols.

    Calls :func:`analyze_onchain` for every symbol in *data_dict*.  A
    1-second pause is inserted between symbols to avoid hitting rate limits
    on the external APIs (Binance Futures, CoinGecko).  Symbols that raise
    an exception are skipped with a printed warning.

    Args:
        data_dict: Mapping of symbol → raw OHLCV DataFrame, as returned by
                   :func:`agents.data_agent.get_multiple_ohlcv`.

    Returns:
        A dict mapping each successfully processed symbol to its result
        dict (same structure as :func:`analyze_onchain`).
    """
    results: dict[str, dict] = {}

    for i, (symbol, df) in enumerate(data_dict.items()):
        try:
            results[symbol] = analyze_onchain(df, symbol)
        except Exception as e:
            print(f"[OnChainAgent] Skipping {symbol} — {e}")

        if i < len(data_dict) - 1:
            time.sleep(1)

    return results


# ===========================================================================
# SECTION 4 — SELF-TEST
# ===========================================================================

if __name__ == "__main__":
    from agents.data_agent import get_multiple_ohlcv

    print("Fetching market data …")
    data = get_multiple_ohlcv(symbols=SYMBOLS, timeframe=TIMEFRAME, limit=LIMIT)

    if not data:
        print("No data fetched — aborting test.")
        raise SystemExit(1)

    results = analyze_multiple_onchain(data)

    SEP_MAJOR = "=" * 60
    SEP_MINOR = "-" * 60

    print(SEP_MAJOR)
    print("ON-CHAIN PROXY + DERIVATIVES ANALYSIS")
    print(SEP_MAJOR)

    for symbol, r in results.items():
        d  = r["details"]
        oi = d["open_interest"]
        cv = d["cvd"]
        vl = d["volatility"]
        vm = d["volume_mcap"]

        oi_pct_str = (
            f"+{oi['oi_change_pct']}%" if oi["oi_change_pct"] >= 0
            else f"{oi['oi_change_pct']}%"
        )

        print(f"{r['symbol']}")
        print(f"  Wyckoff Phase  : {r['phase']}")
        print(f"  Final Signal   : {r['signal']}")
        print(f"  Composite Score: {r['composite_score']}")
        print(f"  --- Details ---")
        print(f"  Price Trend    : {d['price_trend']}")
        print(f"  Volume Trend   : {d['volume_trend']} (ratio: {d['volume_ratio']}x)")
        print(f"  CVD Signal     : {cv['cvd_signal']}")
        if oi["available"]:
            print(f"  OI Signal      : {oi['oi_signal']} ({oi_pct_str})")
        else:
            print(f"  OI Signal      : {oi['oi_signal']} (unavailable)")
        print(f"  Volatility     : {vl['volatility_signal']} (score: {vl['volatility_score']})")
        if vm["available"]:
            print(f"  Vol/MCap Ratio : {vm['ratio']}% → {vm['signal']}")
        else:
            print(f"  Vol/MCap Ratio : unavailable")
        print(SEP_MINOR)

    print(SEP_MAJOR)
