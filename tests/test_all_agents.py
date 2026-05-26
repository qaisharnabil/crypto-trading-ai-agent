"""
Comprehensive Test Suite — All Agents

Runs functional smoke tests for every agent in the crypto trading system.
Each test function is self-contained, fetches real data where required, and
prints a PASS / FAIL line per individual assertion.  The top-level
:func:`run_all_tests` collects per-agent results and renders a summary box.

Run with::

    python tests/test_all_agents.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Agent imports
# ---------------------------------------------------------------------------
from agents.data_agent        import get_ohlcv, get_multiple_ohlcv, get_top_symbols_from_cryptocompare
from agents.regime_agent      import detect_multiple_regimes
from agents.fundamental_agent import analyze_market_bias
from agents.onchain_agent     import analyze_onchain, analyze_multiple_onchain
from agents.strategy_agent    import generate_multiple_signals
from agents.risk_agent        import validate_and_size, validate_multiple_signals
from agents.alert_agent       import test_connection, send_telegram_message
from utils.indicators         import add_all_indicators
from config.settings          import (
    MIN_RR_RATIO,
    MAX_RISK_PERCENT,
    TIMEFRAME,
    HIGHER_TIMEFRAME,
    LIMIT,
    LIMIT_HTF,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_PASS = "✅ PASS"
_FAIL = "❌ FAIL"


def _check(label: str, condition: bool, detail: str = "") -> bool:
    """Print a single assertion result and return the boolean outcome."""
    suffix = f" — {detail}" if detail else ""
    status = _PASS if condition else _FAIL
    print(f"    {status}  {label}{suffix}")
    return condition


# ===========================================================================
# 1 — DATA AGENT
# ===========================================================================

def test_data_agent() -> bool:
    """Test OHLCV fetching, top-symbol discovery, and batch downloads.

    Four assertions:
        1. Single-symbol 1H fetch returns a non-empty DataFrame with the
           expected OHLCV columns.
        2. Single-symbol 4H fetch returns a non-empty DataFrame.
        3. Top-symbols endpoint returns a list where every entry ends with
           ``/USDT``.
        4. Batch fetch returns DataFrames for all requested symbols.

    Returns:
        ``True`` when all four assertions pass.
    """
    print("\n🧪 test_data_agent()")
    results = []

    # --- Test 1: BTC 1H ---
    try:
        df = get_ohlcv("BTC/USDT", "1h", limit=10)
        expected_cols = {"open", "high", "low", "close", "volume"}
        ok = (
            df is not None
            and len(df) > 0
            and expected_cols.issubset(set(df.columns))
        )
        results.append(_check(
            "BTC/USDT 1H fetch",
            ok,
            f"rows={len(df) if df is not None else 0}, cols={list(df.columns) if df is not None else []}",
        ))
    except Exception as e:
        results.append(_check("BTC/USDT 1H fetch", False, str(e)))

    # --- Test 2: ETH 4H ---
    try:
        df = get_ohlcv("ETH/USDT", "4h", limit=10)
        ok = df is not None and len(df) > 0
        results.append(_check("ETH/USDT 4H fetch", ok, f"rows={len(df) if df is not None else 0}"))
    except Exception as e:
        results.append(_check("ETH/USDT 4H fetch", False, str(e)))

    # --- Test 3: Top symbols ---
    try:
        symbols = get_top_symbols_from_cryptocompare(limit=10)
        not_empty  = len(symbols) > 0
        all_usdt   = all(s.endswith("/USDT") for s in symbols)
        results.append(_check("Top symbols: list not empty",     not_empty, f"count={len(symbols)}"))
        results.append(_check("Top symbols: all end with /USDT", all_usdt,  f"sample={symbols[:3]}"))
    except Exception as e:
        results.append(_check("Top symbols fetch", False, str(e)))

    # --- Test 4: Batch fetch ---
    try:
        batch = get_multiple_ohlcv(["BTC/USDT", "ETH/USDT"], "1h", limit=10)
        results.append(_check("Batch: BTC/USDT present", "BTC/USDT" in batch))
        results.append(_check("Batch: ETH/USDT present", "ETH/USDT" in batch))
    except Exception as e:
        results.append(_check("Batch fetch", False, str(e)))

    return all(results)


# ===========================================================================
# 2 — INDICATORS
# ===========================================================================

def test_indicators() -> bool:
    """Test that add_all_indicators populates all required columns correctly.

    Assertions:
        * All six indicator columns are present.
        * No NaN values in the last 10 rows for any column.
        * EMA values are within ±20 % of the closing price.
        * ATR is strictly positive.
        * ADX is in the range [0, 100].

    Returns:
        ``True`` when all assertions pass.
    """
    print("\n🧪 test_indicators()")
    results = []

    try:
        df_raw = get_ohlcv("BTC/USDT", "1h", limit=50)
        df     = add_all_indicators(df_raw.copy())
        tail   = df.tail(10)

        required_cols = ["ema_fast", "ema_slow", "ema_trend", "atr", "adx", "volume_ma"]

        # --- Column presence ---
        for col in required_cols:
            results.append(_check(f"Column '{col}' exists", col in df.columns))

        # --- No NaN in last 10 rows ---
        for col in required_cols:
            no_nan = tail[col].notna().all()
            results.append(_check(f"'{col}' no NaN (last 10 rows)", bool(no_nan)))

        # --- EMA reasonable vs close ---
        close     = float(tail["close"].mean())
        for ema_col in ["ema_fast", "ema_slow", "ema_trend"]:
            ema_val = float(tail[ema_col].mean())
            within  = abs(ema_val - close) / close < 0.20
            results.append(_check(
                f"'{ema_col}' within 20% of close",
                within,
                f"ema={ema_val:.2f}, close={close:.2f}",
            ))

        # --- ATR > 0 ---
        atr_ok = float(tail["atr"].min()) > 0
        results.append(_check("ATR > 0", atr_ok, f"min_atr={float(tail['atr'].min()):.4f}"))

        # --- ADX in [0, 100] ---
        adx_ok = (tail["adx"] >= 0).all() and (tail["adx"] <= 100).all()
        results.append(_check("ADX in [0, 100]", bool(adx_ok),
                               f"range=[{float(tail['adx'].min()):.1f}, {float(tail['adx'].max()):.1f}]"))

    except Exception as e:
        results.append(_check("Indicators (unexpected error)", False, str(e)))

    return all(results)


# ===========================================================================
# 3 — REGIME AGENT
# ===========================================================================

def test_regime_agent() -> bool:
    """Test regime detection output structure and value constraints.

    Assertions per symbol:
        * Result contains required keys: ``regime``, ``direction``,
          ``adx``, ``trend_strength``.
        * ``regime`` is ``"TREND"`` or ``"RANGE"``.
        * ``direction`` is ``"UP"``, ``"DOWN"``, or ``"NEUTRAL"``.

    Returns:
        ``True`` when all assertions pass.
    """
    print("\n🧪 test_regime_agent()")
    results = []

    try:
        data = get_multiple_ohlcv(["BTC/USDT", "ETH/USDT"], "1h", limit=50)
        regimes = detect_multiple_regimes(data)

        results.append(_check("Result is a dict", isinstance(regimes, dict)))

        for symbol in ["BTC/USDT", "ETH/USDT"]:
            r = regimes.get(symbol, {})
            results.append(_check(f"{symbol}: 'regime' key present",        "regime"         in r))
            results.append(_check(f"{symbol}: 'direction' key present",     "direction"      in r))
            results.append(_check(f"{symbol}: 'adx' key present",           "adx"            in r))
            results.append(_check(f"{symbol}: 'trend_strength' key present","trend_strength" in r))
            results.append(_check(
                f"{symbol}: regime valid",
                r.get("regime") in ("TREND", "RANGE"),
                f"got='{r.get('regime')}'",
            ))
            results.append(_check(
                f"{symbol}: direction valid",
                r.get("direction") in ("UP", "DOWN", "NEUTRAL"),
                f"got='{r.get('direction')}'",
            ))

    except Exception as e:
        results.append(_check("Regime agent (unexpected error)", False, str(e)))

    return all(results)


# ===========================================================================
# 4 — FUNDAMENTAL AGENT
# ===========================================================================

def test_fundamental_agent() -> bool:
    """Test the fundamental analysis aggregator output structure and bounds.

    Assertions:
        * Top-level keys present: ``market_bias``, ``confidence``,
          ``final_score``, ``layers``.
        * ``market_bias`` is one of the three valid labels.
        * ``confidence`` is in [0.0, 1.0].
        * ``layers`` contains ``fear_greed``, ``news_sentiment``, ``macro``.
        * Each layer's ``score`` is in [0.0, 1.0].

    Returns:
        ``True`` when all assertions pass.
    """
    print("\n🧪 test_fundamental_agent()")
    results = []

    try:
        result = analyze_market_bias()

        # --- Top-level structure ---
        for key in ("market_bias", "confidence", "final_score", "layers"):
            results.append(_check(f"Key '{key}' present", key in result))

        results.append(_check(
            "market_bias valid",
            result.get("market_bias") in ("BULLISH", "BEARISH", "NEUTRAL"),
            f"got='{result.get('market_bias')}'",
        ))
        conf = result.get("confidence", -1)
        results.append(_check(
            "confidence in [0.0, 1.0]",
            0.0 <= conf <= 1.0,
            f"got={conf}",
        ))

        # --- Layers ---
        layers = result.get("layers", {})
        for layer in ("fear_greed", "news_sentiment", "macro"):
            results.append(_check(f"Layer '{layer}' present", layer in layers))
            score = layers.get(layer, {}).get("score", -1)
            results.append(_check(
                f"Layer '{layer}' score in [0, 1]",
                0.0 <= score <= 1.0,
                f"score={score}",
            ))

    except Exception as e:
        results.append(_check("Fundamental agent (unexpected error)", False, str(e)))

    return all(results)


# ===========================================================================
# 5 — ON-CHAIN AGENT
# ===========================================================================

def test_onchain_agent() -> bool:
    """Test proxy on-chain analysis output structure and value bounds.

    Assertions:
        * Required keys present: ``symbol``, ``phase``, ``signal``,
          ``composite_score``, ``details``.
        * ``phase`` is one of the five Wyckoff phase labels.
        * ``signal`` is ``"BULLISH"``, ``"BEARISH"``, or ``"NEUTRAL"``.
        * ``composite_score`` is in [0.0, 1.0].

    Returns:
        ``True`` when all assertions pass.
    """
    print("\n🧪 test_onchain_agent()")
    results = []

    try:
        df     = get_ohlcv("BTC/USDT", "1h", limit=200)
        result = analyze_onchain(df, "BTC/USDT")

        for key in ("symbol", "phase", "signal", "composite_score", "details"):
            results.append(_check(f"Key '{key}' present", key in result))

        valid_phases  = {"ACCUMULATION", "DISTRIBUTION", "MARKUP", "MARKDOWN", "NEUTRAL"}
        valid_signals = {"BULLISH", "BEARISH", "NEUTRAL"}

        results.append(_check(
            "phase valid",
            result.get("phase") in valid_phases,
            f"got='{result.get('phase')}'",
        ))
        results.append(_check(
            "signal valid",
            result.get("signal") in valid_signals,
            f"got='{result.get('signal')}'",
        ))
        score = result.get("composite_score", -1)
        results.append(_check(
            "composite_score in [0.0, 1.0]",
            0.0 <= score <= 1.0,
            f"got={score}",
        ))

    except Exception as e:
        results.append(_check("On-chain agent (unexpected error)", False, str(e)))

    return all(results)


# ===========================================================================
# 6 — STRATEGY AGENT
# ===========================================================================

def test_strategy_agent() -> bool:
    """Test the multi-timeframe signal generation pipeline end-to-end.

    Runs all upstream agents (data, regime, fundamental, on-chain) and feeds
    their outputs into the strategy agent.  If any signals are produced, each
    one is validated for correct structure and value constraints.  Zero signals
    is also a valid outcome (market conditions may simply not qualify).

    Assertions per signal (when signals exist):
        * ``signal`` is ``"BUY"`` or ``"SELL"``.
        * ``entry``, ``sl``, and ``tp`` are all > 0.
        * ``strategy`` is one of the two recognised strategy labels.
        * ``confidence`` is in [0.0, 1.0].

    Returns:
        ``True`` when all assertions pass (including the zero-signal case).
    """
    print("\n🧪 test_strategy_agent()")
    results = []

    try:
        syms   = ["BTC/USDT", "ETH/USDT"]
        d1h    = get_multiple_ohlcv(syms, TIMEFRAME,        limit=LIMIT)
        d4h    = get_multiple_ohlcv(syms, HIGHER_TIMEFRAME, limit=LIMIT_HTF)
        regime = detect_multiple_regimes(d1h)
        fund   = analyze_market_bias()
        onchain = analyze_multiple_onchain(d1h)

        signals = generate_multiple_signals(
            data_dict_1h     = d1h,
            data_dict_4h     = d4h,
            regimes          = regime,
            fundamental_bias = fund,
            onchain_results  = onchain,
        )

        results.append(_check("Result is a dict", isinstance(signals, dict)))
        print(f"    ℹ️  Signals generated: {len(signals)}"
              + (" (no conditions met — valid)" if not signals else ""))

        valid_strats  = {"TREND_MOMENTUM", "MEAN_REVERSION"}
        valid_dirs    = {"BUY", "SELL"}

        for symbol, sig in signals.items():
            results.append(_check(
                f"{symbol}: signal direction valid",
                sig.get("signal") in valid_dirs,
                f"got='{sig.get('signal')}'",
            ))
            results.append(_check(
                f"{symbol}: entry > 0",
                float(sig.get("entry", 0)) > 0,
                f"entry={sig.get('entry')}",
            ))
            results.append(_check(
                f"{symbol}: sl > 0",
                float(sig.get("sl", 0)) > 0,
                f"sl={sig.get('sl')}",
            ))
            results.append(_check(
                f"{symbol}: tp > 0",
                float(sig.get("tp", 0)) > 0,
                f"tp={sig.get('tp')}",
            ))
            results.append(_check(
                f"{symbol}: strategy valid",
                sig.get("strategy") in valid_strats,
                f"got='{sig.get('strategy')}'",
            ))
            conf = float(sig.get("confidence", -1))
            results.append(_check(
                f"{symbol}: confidence in [0, 1]",
                0.0 <= conf <= 1.0,
                f"conf={conf}",
            ))

    except Exception as e:
        results.append(_check("Strategy agent (unexpected error)", False, str(e)))

    return all(results)


# ===========================================================================
# 7 — RISK AGENT
# ===========================================================================

def test_risk_agent() -> bool:
    """Test the risk validation and position-sizing pipeline.

    Two sub-tests:

    **Valid signal** (BTC/USDT BUY):
        * entry=77,000 / sl=75,850 / tp=80,300 → SL distance ≈ 1.49 %,
          R/R ≈ 2.87 — should pass all checks.
        * ``valid`` must be ``True``.
        * ``position_size`` must be > 0.
        * ``rr_ratio`` must be ≥ ``MIN_RR_RATIO``.
        * ``risk_percent`` must equal ``MAX_RISK_PERCENT``.

    **Invalid signal** (SL 6.5 % away — exceeds the 5 % hard cap):
        * ``valid`` must be ``False``.

    Returns:
        ``True`` when all assertions pass.
    """
    print("\n🧪 test_risk_agent()")
    results = []

    # --- Valid signal ---
    mock_signal = {
        "signal":     "BUY",
        "entry":      77000.0,
        "sl":         75850.0,   # 1.49% away
        "tp":         80300.0,   # R/R ≈ 2.87
        "strategy":   "TREND_MOMENTUM",
        "confidence": 0.75,
        "symbol":     "BTC/USDT",
    }

    try:
        r = validate_and_size(mock_signal)
        results.append(_check("Valid signal: valid == True",      r.get("valid") is True))
        results.append(_check("Valid signal: position_size > 0",  r.get("position_size", 0) > 0,
                               f"size={r.get('position_size')}"))
        results.append(_check(
            f"Valid signal: rr_ratio >= MIN_RR_RATIO ({MIN_RR_RATIO})",
            r.get("rr_ratio", 0) >= MIN_RR_RATIO,
            f"rr={r.get('rr_ratio')}",
        ))
        results.append(_check(
            f"Valid signal: risk_percent == MAX_RISK_PERCENT ({MAX_RISK_PERCENT})",
            r.get("risk_percent") == MAX_RISK_PERCENT,
            f"risk%={r.get('risk_percent')}",
        ))
    except Exception as e:
        results.append(_check("Valid signal (unexpected error)", False, str(e)))

    # --- Invalid signal (SL too far: 6.49%) ---
    mock_invalid = {
        "signal":     "BUY",
        "entry":      77000.0,
        "sl":         72000.0,   # 6.49% — exceeds 5.0% hard cap
        "tp":         87000.0,
        "strategy":   "TREND_MOMENTUM",
        "confidence": 0.75,
        "symbol":     "BTC/USDT",
    }

    try:
        r_inv = validate_and_size(mock_invalid)
        results.append(_check(
            "Invalid signal (SL 6.49%): valid == False",
            r_inv.get("valid") is False,
            f"reason='{r_inv.get('reason', '')}'",
        ))
    except Exception as e:
        results.append(_check("Invalid signal (unexpected error)", False, str(e)))

    return all(results)


# ===========================================================================
# 8 — ALERT AGENT
# ===========================================================================

def test_alert_agent() -> bool:
    """Test the Telegram alert agent connection.

    Assertions:
        * ``test_connection()`` returns a boolean without raising an exception.
        * If the connection succeeds, sends a follow-up health-check message
          and asserts that the send also returns ``True``.

    Returns:
        ``True`` when all assertions pass.
        A ``False`` connection result (misconfigured credentials) is treated
        as a pass for the connection-type assertion — the agent behaved
        correctly by returning ``False`` rather than crashing.
    """
    print("\n🧪 test_alert_agent()")
    results = []

    try:
        connected = test_connection()
        results.append(_check(
            "test_connection() returns bool (not exception)",
            isinstance(connected, bool),
            f"returned={connected}",
        ))

        if connected:
            sent = send_telegram_message("🧪 Test suite running — agent health check OK")
            results.append(_check("Health-check message sent", sent is True))
        else:
            print("    ℹ️  Telegram not configured — skipping live send test")

    except Exception as e:
        results.append(_check("Alert agent (unexpected error)", False, str(e)))

    return all(results)


# ===========================================================================
# SUMMARY
# ===========================================================================

def run_all_tests() -> None:
    """Execute every agent test in sequence and print a formatted summary box.

    Each test function is wrapped in a try/except so a single catastrophic
    failure cannot prevent the remaining tests from running.  Both pass and
    fail counts are reported in the final box.
    """
    print("=" * 50)
    print("  CRYPTO TRADING SYSTEM — FULL TEST SUITE")
    print("=" * 50)

    test_cases = [
        ("Data Agent",    test_data_agent),
        ("Indicators",    test_indicators),
        ("Regime Agent",  test_regime_agent),
        ("Fundamental",   test_fundamental_agent),
        ("On-Chain Agent",test_onchain_agent),
        ("Strategy Agent",test_strategy_agent),
        ("Risk Agent",    test_risk_agent),
        ("Alert Agent",   test_alert_agent),
    ]

    outcomes: dict[str, bool] = {}

    for name, fn in test_cases:
        try:
            outcomes[name] = fn()
        except Exception as e:
            print(f"\n❌ {name} crashed: {e}")
            outcomes[name] = False

    # --- Summary box ---
    passed = sum(1 for v in outcomes.values() if v)
    total  = len(outcomes)

    print()
    print("╔══════════════════════════════════════════════╗")
    print("║  TEST SUITE RESULTS                         ║")
    print("╠══════════════════════════════════════════════╣")

    for name, ok in outcomes.items():
        mark   = "✅" if ok else "❌"
        status = "PASSED" if ok else "FAILED"
        # ✅/❌ renders 2 visual columns but is 1 string char;
        # subtract 1 from the name field width to compensate.
        print(f"║  {mark} {name:<20} {status:<20}║")

    print("╠══════════════════════════════════════════════╣")
    total_line = f"Total: {passed}/{total} PASSED"
    print(f"║  {total_line:<44}║")
    print("╚══════════════════════════════════════════════╝")

    if passed < total:
        sys.exit(1)


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    run_all_tests()
