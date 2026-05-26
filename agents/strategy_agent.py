"""
Strategy Agent — Multi-Timeframe Swing Trade (4H → 1H)

Implements a two-stage signal pipeline that uses the 4-hour chart to
qualify the macro trade environment and the 1-hour chart to find precise
entry triggers.

Architecture:
    Stage 1 — HTF Qualification (4H)
        * TREND  → :func:`qualify_trend_htf`  — confirms directional bias
        * RANGE  → :func:`qualify_range_htf`  — confirms sideways structure

    Stage 2 — Entry Strategy (1H)
        * TREND  → :func:`trend_strategy`    — EMA crossover + momentum
        * RANGE  → :func:`range_strategy`    — ATR-band mean reversion

    Stage 3 — Multi-Agent Filter
        * :func:`apply_filters` — cross-checks fundamental bias, on-chain
          phase, and minimum confidence threshold before approving a signal.

Only signals that pass all three stages are forwarded to the Risk Agent
and Alert Agent.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from config.settings import (
    ADX_THRESHOLD,
    ADX_STRONG,
    ATR_MULTIPLIER_SL,
    ATR_MULTIPLIER_TP,
    MIN_CONFIDENCE,
    SYMBOLS,
    TIMEFRAME,
    HIGHER_TIMEFRAME,
    LIMIT,
    LIMIT_HTF,
    VOLUME_CONFIRM,
)
from utils.indicators import add_all_indicators


# ===========================================================================
# SECTION 1 — HTF QUALIFICATION (4H)
# ===========================================================================

def qualify_trend_htf(df_4h: pd.DataFrame) -> dict:
    """Assess whether the 4-hour chart structure supports a trend trade.

    Adds indicators to the 4H DataFrame and evaluates three bullish and
    three bearish conditions against the most recent closed candle.  A
    direction is qualified when at least 2 of 3 conditions align.

    Bullish conditions:
        1. ``ema_fast`` > ``ema_slow``   — fast EMA above slow EMA
        2. ``close``    > ``ema_trend``  — price above the 200-period trend EMA
        3. ``adx``      > ADX_THRESHOLD  — directional momentum is present

    Bearish conditions (mirror of the above):
        1. ``ema_fast`` < ``ema_slow``
        2. ``close``    < ``ema_trend``
        3. ``adx``      > ADX_THRESHOLD

    Args:
        df_4h: Raw 4-hour OHLCV DataFrame.  Indicators are added internally.

    Returns:
        dict with keys:
            * ``qualified``      — ``True`` if score ≥ 2 in either direction
            * ``direction``      — ``"BULLISH"``, ``"BEARISH"``, or
              ``"NEUTRAL"``
            * ``bullish_score``  — int 0–3
            * ``bearish_score``  — int 0–3
            * ``adx_4h``         — current 4H ADX value
            * ``details``        — sub-dict with ``ema_structure``,
              ``price_vs_trend``, ``trend_strength``
    """
    df_4h = add_all_indicators(df_4h)
    curr  = df_4h.iloc[-1]

    close     = float(curr["close"])
    ema_fast  = float(curr["ema_fast"])
    ema_slow  = float(curr["ema_slow"])
    ema_trend = float(curr["ema_trend"])
    adx       = float(curr["adx"])

    htf_bull_1 = ema_fast > ema_slow
    htf_bull_2 = close > ema_trend
    htf_bull_3 = adx > ADX_THRESHOLD

    htf_bear_1 = ema_fast < ema_slow
    htf_bear_2 = close < ema_trend
    htf_bear_3 = adx > ADX_THRESHOLD

    bullish_score = sum([htf_bull_1, htf_bull_2, htf_bull_3])
    bearish_score = sum([htf_bear_1, htf_bear_2, htf_bear_3])

    if bullish_score >= 2:
        direction, qualified = "BULLISH", True
    elif bearish_score >= 2:
        direction, qualified = "BEARISH", True
    else:
        direction, qualified = "NEUTRAL", False

    ema_structure  = "BULLISH" if htf_bull_1 else ("BEARISH" if htf_bear_1 else "NEUTRAL")
    price_vs_trend = "ABOVE" if close > ema_trend else "BELOW"
    trend_strength = "STRONG" if adx > ADX_STRONG else ("MODERATE" if adx > ADX_THRESHOLD else "WEAK")

    return {
        "qualified":      qualified,
        "direction":      direction,
        "bullish_score":  bullish_score,
        "bearish_score":  bearish_score,
        "adx_4h":         round(adx, 2),
        "details": {
            "ema_structure":  ema_structure,
            "price_vs_trend": price_vs_trend,
            "trend_strength": trend_strength,
        },
    }


def qualify_range_htf(df_4h: pd.DataFrame) -> dict:
    """Assess whether the 4-hour chart structure supports a range trade.

    Three conditions indicate a healthy sideways market suitable for mean-
    reversion entries.  At least 2 of 3 must be met for qualification.

    Range conditions:
        1. ``adx`` < ADX_THRESHOLD          — no strong directional trend
        2. ``close`` within ±5 % of slow EMA — price near its mean
        3. ``ema_fast`` within 2 % of slow EMA — EMAs converging

    Args:
        df_4h: Raw 4-hour OHLCV DataFrame.  Indicators are added internally.

    Returns:
        dict with keys:
            * ``qualified``       — ``True`` when range_score ≥ 2
            * ``range_score``     — int 0–3
            * ``adx_4h``          — current 4H ADX value
            * ``range_midpoint``  — slow EMA (the range mean)
            * ``range_upper``     — midpoint × 1.03
            * ``range_lower``     — midpoint × 0.97
    """
    df_4h = add_all_indicators(df_4h)
    curr  = df_4h.iloc[-1]

    close    = float(curr["close"])
    ema_fast = float(curr["ema_fast"])
    ema_slow = float(curr["ema_slow"])
    adx      = float(curr["adx"])

    ema_fast_pct_diff = abs(ema_fast - ema_slow) / ema_slow * 100

    range_1 = adx < ADX_THRESHOLD
    range_2 = ema_slow * 0.95 <= close <= ema_slow * 1.05
    range_3 = ema_fast_pct_diff <= 2.0

    range_score = sum([range_1, range_2, range_3])
    qualified   = range_score >= 2

    range_midpoint = round(ema_slow, 4)

    return {
        "qualified":      qualified,
        "range_score":    range_score,
        "adx_4h":         round(adx, 2),
        "range_midpoint": range_midpoint,
        "range_upper":    round(ema_slow * 1.03, 4),
        "range_lower":    round(ema_slow * 0.97, 4),
    }


# ===========================================================================
# SECTION 2 — ENTRY STRATEGIES (1H)
# ===========================================================================

def trend_strategy(
    df_1h: pd.DataFrame,
    symbol: str,
    htf_qualification: dict,
) -> dict | None:
    """Find a trend entry on the 1-hour chart after 4H qualifies the direction.

    Requires a bullish or bearish 4H qualification before scanning the 1H
    chart for a momentum entry.  Four entry conditions are evaluated; at
    least 3 must be true to generate a signal.

    BUY entry conditions (direction must be BULLISH):
        1. 1H ``ema_fast`` > ``ema_slow``          — 1H EMA structure is bullish
        2. Previous bar had ``ema_fast`` ≤ ``ema_slow``
           OR ``close`` > ``ema_fast``             — crossover or momentum confirm
        3. ``close`` > ``ema_fast``                — price above fast EMA
        4. ``volume`` > ``volume_ma`` (if VOLUME_CONFIRM) — participation

    SELL entry conditions (direction must be BEARISH):
        Mirror of the above with reversed comparisons.

    Confidence formula:
        ``(conditions_met / 4) × 0.5 + (htf_bullish_score / 3) × 0.5``

    Args:
        df_1h:             Raw 1-hour OHLCV DataFrame.
        symbol:            Market symbol string.
        htf_qualification: Dict from :func:`qualify_trend_htf`.

    Returns:
        A signal dict or ``None`` if qualification fails or no entry fires.
    """
    if not htf_qualification["qualified"]:
        return None

    df_1h = add_all_indicators(df_1h)
    prev  = df_1h.iloc[-2]
    curr  = df_1h.iloc[-1]

    close      = float(curr["close"])
    ema_fast   = float(curr["ema_fast"])
    ema_slow   = float(curr["ema_slow"])
    ema_trend  = float(curr["ema_trend"])
    atr        = float(curr["atr"])
    adx        = float(curr["adx"])
    volume     = float(curr["volume"])
    volume_ma  = float(curr["volume_ma"])

    prev_ema_fast = float(prev["ema_fast"])
    prev_ema_slow = float(prev["ema_slow"])

    direction = htf_qualification["direction"]

    # ------------------------------------------------------------------
    # BUY
    # ------------------------------------------------------------------
    if direction == "BULLISH":
        e1 = ema_fast > ema_slow
        e2 = (prev_ema_fast <= prev_ema_slow) or (close > ema_fast)
        e3 = close > ema_fast
        e4 = (volume > volume_ma) if VOLUME_CONFIRM else True

        conditions      = [e1, e2, e3, e4]
        conditions_met  = sum(conditions)
        reason_labels   = [
            "1H EMA bullish structure",
            "1H EMA crossover or price above fast EMA",
            "Price above 1H EMA fast",
            "Volume confirmed",
        ]
        reasons = [reason_labels[i] for i, c in enumerate(conditions) if c]

        if conditions_met >= 3:
            entry = round(close, 4)
            sl    = round(entry - (atr * ATR_MULTIPLIER_SL), 4)
            tp    = round(entry + (atr * ATR_MULTIPLIER_TP), 4)
            rr    = round((tp - entry) / (entry - sl), 1) if entry != sl else 0.0
            htf_score = htf_qualification["bullish_score"]
            confidence = round(
                min((conditions_met / 4) * 0.5 + (htf_score / 3) * 0.5, 1.0), 2
            )
            return {
                "signal":         "BUY",
                "entry":          entry,
                "sl":             sl,
                "tp":             tp,
                "rr":             rr,
                "strategy":       "TREND_MOMENTUM",
                "timeframe":      "4H→1H",
                "confidence":     confidence,
                "conditions_met": conditions_met,
                "reasons":        reasons,
            }

    # ------------------------------------------------------------------
    # SELL
    # ------------------------------------------------------------------
    elif direction == "BEARISH":
        e1 = ema_fast < ema_slow
        e2 = (prev_ema_fast >= prev_ema_slow) or (close < ema_fast)
        e3 = close < ema_fast
        e4 = (volume > volume_ma) if VOLUME_CONFIRM else True

        conditions      = [e1, e2, e3, e4]
        conditions_met  = sum(conditions)
        reason_labels   = [
            "1H EMA bearish structure",
            "1H EMA crossover or price below fast EMA",
            "Price below 1H EMA fast",
            "Volume confirmed",
        ]
        reasons = [reason_labels[i] for i, c in enumerate(conditions) if c]

        if conditions_met >= 3:
            entry = round(close, 4)
            sl    = round(entry + (atr * ATR_MULTIPLIER_SL), 4)
            tp    = round(entry - (atr * ATR_MULTIPLIER_TP), 4)
            rr    = round((entry - tp) / (sl - entry), 1) if entry != sl else 0.0
            htf_score = htf_qualification["bearish_score"]
            confidence = round(
                min((conditions_met / 4) * 0.5 + (htf_score / 3) * 0.5, 1.0), 2
            )
            return {
                "signal":         "SELL",
                "entry":          entry,
                "sl":             sl,
                "tp":             tp,
                "rr":             rr,
                "strategy":       "TREND_MOMENTUM",
                "timeframe":      "4H→1H",
                "confidence":     confidence,
                "conditions_met": conditions_met,
                "reasons":        reasons,
            }

    return None


def range_strategy(
    df_1h: pd.DataFrame,
    symbol: str,
    htf_qualification: dict,
) -> dict | None:
    """Find a mean-reversion entry on the 1-hour chart after 4H qualifies range.

    Price must be at or beyond the ATR-based bands and the ADX must confirm
    that no strong trend is forming.  At least 2 of 4 conditions must hold.

    BUY conditions (oversold):
        1. ``close`` ≤ ``ema_slow − 2×ATR``  — at/below lower ATR band
        2. deviation < −1.5 %                 — stretched below the mean
        3. ``adx`` < ADX_THRESHOLD            — no trend forming
        4. ``volume`` > ``volume_ma`` (optional) — entry volume spike

    SELL conditions (overbought):
        1. ``close`` ≥ ``ema_slow + 2×ATR``
        2. deviation > +1.5 %
        3. ``adx`` < ADX_THRESHOLD
        4. ``volume`` > ``volume_ma`` (optional)

    TP targets the slow EMA (the range mean).  Confidence scales with
    |deviation| / 5, capped at 0.9.

    Args:
        df_1h:             Raw 1-hour OHLCV DataFrame.
        symbol:            Market symbol string.
        htf_qualification: Dict from :func:`qualify_range_htf`.

    Returns:
        A signal dict or ``None`` if qualification fails or no entry fires.
    """
    if not htf_qualification["qualified"]:
        return None

    df_1h = add_all_indicators(df_1h)
    curr  = df_1h.iloc[-1]

    close     = float(curr["close"])
    ema_fast  = float(curr["ema_fast"])
    ema_slow  = float(curr["ema_slow"])
    ema_trend = float(curr["ema_trend"])
    atr       = float(curr["atr"])
    adx       = float(curr["adx"])
    volume    = float(curr["volume"])
    volume_ma = float(curr["volume_ma"])

    upper_band = ema_slow + (atr * 2.0)
    lower_band = ema_slow - (atr * 2.0)
    deviation  = (close - ema_slow) / ema_slow * 100
    confidence = round(min(abs(deviation) / 5, 0.9), 2)

    # ------------------------------------------------------------------
    # BUY (oversold)
    # ------------------------------------------------------------------
    rb1 = close <= lower_band
    rb2 = deviation < -1.5
    rb3 = adx < ADX_THRESHOLD
    rb4 = (volume > volume_ma) if VOLUME_CONFIRM else True

    buy_conditions     = [rb1, rb2, rb3, rb4]
    buy_conditions_met = sum(buy_conditions)
    buy_reason_labels  = [
        f"Price at/below lower ATR band ({round(lower_band, 4)})",
        f"Deviation from EMA: {round(deviation, 2)}% (oversold)",
        f"ADX {round(adx, 1)} < {ADX_THRESHOLD} (range confirmed)",
        "Volume confirmed",
    ]

    if buy_conditions_met >= 2:
        sl = round(close - (atr * ATR_MULTIPLIER_SL), 4)
        tp = round(ema_slow, 4)
        rr = round(abs(tp - close) / abs(close - sl), 1) if close != sl else 0.0
        return {
            "signal":         "BUY",
            "entry":          round(close, 4),
            "sl":             sl,
            "tp":             tp,
            "rr":             rr,
            "strategy":       "MEAN_REVERSION",
            "timeframe":      "4H→1H",
            "confidence":     confidence,
            "conditions_met": buy_conditions_met,
            "reasons":        [buy_reason_labels[i] for i, c in enumerate(buy_conditions) if c],
        }

    # ------------------------------------------------------------------
    # SELL (overbought)
    # ------------------------------------------------------------------
    rs1 = close >= upper_band
    rs2 = deviation > 1.5
    rs3 = adx < ADX_THRESHOLD
    rs4 = (volume > volume_ma) if VOLUME_CONFIRM else True

    sell_conditions     = [rs1, rs2, rs3, rs4]
    sell_conditions_met = sum(sell_conditions)
    sell_reason_labels  = [
        f"Price at/above upper ATR band ({round(upper_band, 4)})",
        f"Deviation from EMA: {round(deviation, 2)}% (overbought)",
        f"ADX {round(adx, 1)} < {ADX_THRESHOLD} (range confirmed)",
        "Volume confirmed",
    ]

    if sell_conditions_met >= 2:
        sl = round(close + (atr * ATR_MULTIPLIER_SL), 4)
        tp = round(ema_slow, 4)
        rr = round(abs(tp - close) / abs(close - sl), 1) if close != sl else 0.0
        return {
            "signal":         "SELL",
            "entry":          round(close, 4),
            "sl":             sl,
            "tp":             tp,
            "rr":             rr,
            "strategy":       "MEAN_REVERSION",
            "timeframe":      "4H→1H",
            "confidence":     confidence,
            "conditions_met": sell_conditions_met,
            "reasons":        [sell_reason_labels[i] for i, c in enumerate(sell_conditions) if c],
        }

    return None


# ===========================================================================
# SECTION 3 — SIGNAL FILTER
# ===========================================================================

def apply_filters(
    signal: dict | None,
    fundamental_bias: dict,
    onchain_result: dict,
    regime_result: dict,
) -> dict | None:
    """Cross-check a raw signal against fundamental, on-chain, and confidence.

    Four named filters are evaluated per direction.  All must pass for the
    signal to be approved.

    BUY filters:
        1. ``fundamental_bias`` in {BULLISH, NEUTRAL}
        2. ``onchain_signal``   ≠ BEARISH
        3. ``onchain_phase``    ∉ {DISTRIBUTION, MARKDOWN}
        4. ``signal.confidence`` ≥ MIN_CONFIDENCE

    SELL filters:
        1. ``fundamental_bias`` in {BEARISH, NEUTRAL}
        2. ``onchain_signal``   ≠ BULLISH
        3. ``onchain_phase``    ∉ {ACCUMULATION, MARKUP}
        4. ``signal.confidence`` ≥ MIN_CONFIDENCE

    Args:
        signal:           Raw signal dict or ``None``.
        fundamental_bias: Result from
                          :func:`agents.fundamental_agent.analyze_market_bias`.
        onchain_result:   Result from
                          :func:`agents.onchain_agent.analyze_onchain`.
        regime_result:    Result from
                          :func:`agents.regime_agent.detect_regime`
                          (available for future regime-specific filtering).

    Returns:
        The approved signal dict, ``None`` (if input was ``None``), or a
        ``"NO_TRADE"`` dict listing the failed filter names.
    """
    if signal is None:
        return None

    bias             = fundamental_bias.get("market_bias", "NEUTRAL")
    onchain_signal   = onchain_result.get("signal", "NEUTRAL")
    onchain_phase    = onchain_result.get("phase", "NEUTRAL")
    onchain_score    = onchain_result.get("composite_score", 0.5)
    sig_confidence   = signal.get("confidence", 0.0)
    direction        = signal["signal"]

    filter_names = [
        "fundamental_bias", "onchain_signal", "onchain_phase",
        "min_confidence", "onchain_score",
    ]

    if direction == "BUY":
        filter_results = [
            bias in ("BULLISH", "NEUTRAL"),            # f1: macro aligned
            onchain_signal != "BEARISH",               # f2: no bearish chain
            onchain_phase not in ("DISTRIBUTION", "MARKDOWN"),  # f3: phase ok
            sig_confidence >= 0.60,                    # f4: raised from 0.40
            onchain_score >= 0.45,                     # f5: min bullish bias
        ]
    elif direction == "SELL":
        filter_results = [
            bias in ("BEARISH", "NEUTRAL"),            # f1: macro aligned
            onchain_signal != "BULLISH",               # f2: no bullish chain
            onchain_phase not in ("ACCUMULATION", "MARKUP"),    # f3: phase ok
            sig_confidence >= 0.60,                    # f4: raised from 0.40
            onchain_score <= 0.55,                     # f5: not too bullish
        ]
    else:
        filter_results = [False, False, False, False, False]

    failed = [filter_names[i] for i, passed in enumerate(filter_results) if not passed]

    if not failed:
        return signal

    return {
        "signal":           "NO_TRADE",
        "reason":           f"Failed filters: {failed}",
        "fundamental_bias": bias,
        "onchain_signal":   onchain_signal,
        "onchain_phase":    onchain_phase,
    }


# ===========================================================================
# SECTION 4 — MASTER FUNCTIONS
# ===========================================================================

def generate_signal(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    symbol: str,
    regime_result: dict,
    fundamental_bias: dict,
    onchain_result: dict,
) -> dict:
    """Orchestrate the full multi-timeframe signal pipeline for one symbol.

    Steps:
        1. Read regime from *regime_result*.
        2. Qualify the 4H chart for the appropriate trade type.
        3. Scan the 1H chart for a trigger entry.
        4. Apply multi-agent filters.
        5. Attach full context metadata to the approved signal.

    Args:
        df_1h:            Raw 1-hour OHLCV DataFrame.
        df_4h:            Raw 4-hour OHLCV DataFrame.
        symbol:           Market symbol string.
        regime_result:    Dict from
                          :func:`agents.regime_agent.detect_regime`.
        fundamental_bias: Dict from
                          :func:`agents.fundamental_agent.analyze_market_bias`.
        onchain_result:   Dict from
                          :func:`agents.onchain_agent.analyze_onchain`.

    Returns:
        A complete signal dict.  The ``"signal"`` key is ``"BUY"``,
        ``"SELL"``, or ``"NO_TRADE"``.  All dicts include context fields
        (``symbol``, ``regime``, ``regime_direction``, etc.).
    """
    regime = regime_result.get("regime", "RANGE")

    if regime == "TREND":
        htf_qual   = qualify_trend_htf(df_4h)
        raw_signal = trend_strategy(df_1h, symbol, htf_qual)
    else:
        htf_qual   = qualify_range_htf(df_4h)
        raw_signal = range_strategy(df_1h, symbol, htf_qual)

    filtered = apply_filters(raw_signal, fundamental_bias, onchain_result, regime_result)

    context = {
        "symbol":                  symbol,
        "regime":                  regime_result.get("regime"),
        "regime_direction":        regime_result.get("direction"),
        "fundamental_bias":        fundamental_bias.get("market_bias"),
        "fundamental_confidence":  fundamental_bias.get("confidence"),
        "onchain_phase":           onchain_result.get("phase"),
        "onchain_signal":          onchain_result.get("signal"),
        "onchain_score":           onchain_result.get("composite_score"),
    }

    if filtered is None or filtered.get("signal") == "NO_TRADE":
        no_trade = {"signal": "NO_TRADE"}
        no_trade.update(context)
        if filtered and filtered.get("reason"):
            no_trade["reason"] = filtered["reason"]
        return no_trade

    filtered.update(context)
    return filtered


def generate_multiple_signals(
    data_dict_1h: dict[str, pd.DataFrame],
    data_dict_4h:  dict[str, pd.DataFrame],
    regimes:       dict[str, dict],
    fundamental_bias: dict,
    onchain_results:  dict[str, dict],
) -> dict[str, dict]:
    """Generate filtered swing-trade signals for a batch of symbols.

    Iterates every symbol in *data_dict_1h*, skips symbols that are missing
    from the 4H, regime, or on-chain dicts, calls :func:`generate_signal`,
    and collects only actionable results (``signal ∉ {NO_TRADE, None}``).

    Args:
        data_dict_1h:    Mapping symbol → 1H OHLCV DataFrame.
        data_dict_4h:    Mapping symbol → 4H OHLCV DataFrame.
        regimes:         Mapping symbol → regime dict.
        fundamental_bias: Shared macro bias dict.
        onchain_results: Mapping symbol → on-chain result dict.

    Returns:
        Dict of valid trade signals keyed by symbol.
    """
    signals: dict[str, dict] = {}

    for symbol, df_1h in data_dict_1h.items():
        # Skip symbols with incomplete data across agents
        if symbol not in data_dict_4h:
            print(f"[StrategyAgent] {symbol}: NO TRADE (missing 4H data)")
            continue
        if symbol not in regimes:
            print(f"[StrategyAgent] {symbol}: NO TRADE (missing regime)")
            continue
        if symbol not in onchain_results:
            print(f"[StrategyAgent] {symbol}: NO TRADE (missing on-chain data)")
            continue

        try:
            result = generate_signal(
                df_1h             = df_1h,
                df_4h             = data_dict_4h[symbol],
                symbol            = symbol,
                regime_result     = regimes[symbol],
                fundamental_bias  = fundamental_bias,
                onchain_result    = onchain_results[symbol],
            )

            if result.get("signal") not in ("NO_TRADE", None):
                signals[symbol] = result
                print(f"[StrategyAgent] {symbol}: {result['signal']} ({result.get('strategy', '?')})")
            else:
                reason = result.get("reason", "no entry trigger")
                print(f"[StrategyAgent] {symbol}: NO TRADE ({reason})")

        except Exception as e:
            print(f"[StrategyAgent] {symbol}: ERROR — {e}")

    # Rank by confidence and cap at MAX_SIGNALS to limit alert volume
    from config.settings import MAX_SIGNALS
    sorted_signals = dict(
        sorted(
            signals.items(),
            key=lambda x: x[1].get("confidence", 0),
            reverse=True,
        )[:MAX_SIGNALS]
    )
    return sorted_signals


# ===========================================================================
# SECTION 5 — SELF-TEST
# ===========================================================================

if __name__ == "__main__":
    from agents.data_agent import get_multiple_ohlcv
    from agents.regime_agent import detect_multiple_regimes
    from agents.fundamental_agent import analyze_market_bias
    from agents.onchain_agent import analyze_multiple_onchain

    SEP_MAJOR = "=" * 60
    SEP_MINOR = "-" * 60

    print("Fetching 1H data …")
    data_1h = get_multiple_ohlcv(SYMBOLS, timeframe=TIMEFRAME,        limit=LIMIT)
    print("Fetching 4H data …")
    data_4h = get_multiple_ohlcv(SYMBOLS, timeframe=HIGHER_TIMEFRAME, limit=LIMIT_HTF)

    if not data_1h or not data_4h:
        print("Insufficient data — aborting.")
        raise SystemExit(1)

    print("Running Regime Agent (1H) …")
    regimes = detect_multiple_regimes(data_1h)

    print("Running Fundamental Agent …")
    fundamental_bias = analyze_market_bias()

    print("Running On-Chain Agent (1H) …")
    onchain_results = analyze_multiple_onchain(data_1h)

    print("Generating signals …\n")
    signals = generate_multiple_signals(
        data_dict_1h     = data_1h,
        data_dict_4h     = data_4h,
        regimes          = regimes,
        fundamental_bias = fundamental_bias,
        onchain_results  = onchain_results,
    )

    print()
    print(SEP_MAJOR)
    print("STRATEGY SIGNALS (SWING TRADE 4H→1H)")
    print(SEP_MAJOR)

    for symbol in SYMBOLS:
        if symbol not in signals:
            print(f"No valid signals for {symbol}")
            print(SEP_MINOR)
            continue

        s  = signals[symbol]
        rr = s.get("rr", 0.0)

        print(f"{symbol}")
        print(f"  Signal      : {s['signal']}")
        print(f"  Strategy    : {s.get('strategy', '?')} ({s.get('timeframe', '?')})")
        print(f"  Entry       : {s.get('entry', '?')}")
        print(f"  Stop Loss   : {s.get('sl', '?')}")
        print(f"  Take Profit : {s.get('tp', '?')}")
        print(f"  R/R Ratio   : 1:{rr}")
        print(f"  Confidence  : {s.get('confidence', '?')}")
        print(f"  4H Regime   : {s.get('regime', '?')} ({s.get('regime_direction', '?')})")
        print(f"  Fundamental : {s.get('fundamental_bias', '?')} ({s.get('fundamental_confidence', '?')})")
        print(f"  On-Chain    : {s.get('onchain_phase', '?')} ({s.get('onchain_signal', '?')}) score: {s.get('onchain_score', '?')}")
        print(f"  Reasons     : {s.get('reasons', [])}")
        print(SEP_MINOR)

    print(SEP_MAJOR)
    print(f"Total valid signals: {len(signals)}/{len(SYMBOLS)} symbols")
    print(SEP_MAJOR)
