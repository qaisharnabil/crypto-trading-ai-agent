"""
Main Orchestrator

Entry point for the crypto trading AI agent system. Initialises all agents
in dependency order, runs the full analysis pipeline across the configured
symbol universe, dispatches Telegram alerts for approved signals, and
optionally loops on a fixed interval for continuous operation.

Usage:
    python main.py              # single scan (default)
    python main.py once         # single scan
    python main.py continuous   # scan every 1 hour forever
    python main.py daily        # scan every 24 hours forever
    python main.py test         # quick test with BTC/USDT + ETH/USDT only
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import traceback
from datetime import datetime, timedelta, timezone

from config.settings import (
    ACCOUNT_SIZE,
    LIMIT,
    LIMIT_HTF,
    SYMBOLS,
    TOP_SYMBOLS_LIMIT,
)

from agents.data_agent        import get_ohlcv, get_multiple_ohlcv, get_top_symbols_from_cryptocompare
from agents.regime_agent      import detect_multiple_regimes
from agents.fundamental_agent import analyze_market_bias
from agents.onchain_agent     import analyze_multiple_onchain
from agents.strategy_agent    import generate_multiple_signals
from agents.risk_agent        import validate_multiple_signals
from agents.alert_agent       import send_signal_alerts, send_error_alert, test_connection


# ===========================================================================
# SECTION 1 — BANNER
# ===========================================================================

def print_banner() -> None:
    """Print the system banner and current UTC timestamp to stdout."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print("╔══════════════════════════════════════════════╗")
    print("║     CRYPTO TRADING AI AGENT SYSTEM          ║")
    print("║     Swing Trade | Multi-Agent | Top 100     ║")
    print("╚══════════════════════════════════════════════╝")
    print(f"  {now}")


# ===========================================================================
# SECTION 2 — CORE PIPELINE
# ===========================================================================

def fetch_market_data(symbols: list[str]) -> tuple[dict, dict]:
    """Fetch 1H and 4H OHLCV data for all symbols from CryptoCompare.

    Downloads the entry timeframe (1H) data first, waits one second, then
    downloads the higher timeframe (4H) data.  Both datasets are needed by
    the Regime, On-Chain, and Strategy agents.

    Args:
        symbols: List of symbol strings (e.g. ``["BTC/USDT", "ETH/USDT"]``).

    Returns:
        ``(data_1h, data_4h)`` — dicts mapping symbol → DataFrame.
        Returns ``({}, {})`` on any exception.
    """
    print(f"\n[1/6] 📡 Fetching market data for {len(symbols)} symbols...")
    try:
        data_1h = get_multiple_ohlcv(symbols, timeframe="1h",  limit=LIMIT)
        time.sleep(1)
        data_4h = get_multiple_ohlcv(symbols, timeframe="4h",  limit=LIMIT_HTF)
        print(f"✅ Fetched {len(data_1h)} symbols (1H) | {len(data_4h)} symbols (4H)")
        return data_1h, data_4h
    except Exception as e:
        print(f"❌ Market data fetch failed: {e}")
        return {}, {}


def run_regime_analysis(data_1h: dict) -> dict:
    """Classify each symbol's market regime as TREND or RANGE using ADX.

    Args:
        data_1h: Mapping of symbol → 1H OHLCV DataFrame.

    Returns:
        Mapping of symbol → regime dict from the Regime Agent.
        Returns ``{}`` on any exception.
    """
    print("\n[2/6] 📊 Running regime analysis...")
    try:
        regimes     = detect_multiple_regimes(data_1h)
        trend_count = sum(1 for r in regimes.values() if r.get("regime") == "TREND")
        range_count = sum(1 for r in regimes.values() if r.get("regime") == "RANGE")
        print(f"✅ TREND: {trend_count} | RANGE: {range_count}")
        return regimes
    except Exception as e:
        print(f"❌ Regime analysis failed: {e}")
        return {}


def run_fundamental_analysis() -> dict:
    """Aggregate macro sentiment from Fear & Greed, RSS news, and DXY/SPY.

    Returns:
        Market bias dict from the Fundamental Agent with keys
        ``market_bias``, ``confidence``, ``final_score``, and ``layers``.
        Falls back to a NEUTRAL stub on any exception.
    """
    print("\n[3/6] 🌍 Running fundamental analysis...")
    try:
        fundamental = analyze_market_bias()
        bias        = fundamental.get("market_bias", "NEUTRAL")
        confidence  = fundamental.get("confidence", 0.5)
        print(f"✅ Market Bias: {bias} | Confidence: {confidence}")
        return fundamental
    except Exception as e:
        print(f"❌ Fundamental analysis failed: {e}")
        return {
            "market_bias": "NEUTRAL",
            "confidence":  0.5,
            "final_score": 0.5,
            "layers":      {},
        }


def run_onchain_analysis(data_1h: dict) -> dict:
    """Derive proxy on-chain signals (Wyckoff phase, OI, CVD) from OHLCV data.

    Args:
        data_1h: Mapping of symbol → 1H OHLCV DataFrame.

    Returns:
        Mapping of symbol → on-chain result dict from the On-Chain Agent.
        Returns ``{}`` on any exception.
    """
    print("\n[4/6] 🔗 Running on-chain analysis...")
    try:
        onchain_results = analyze_multiple_onchain(data_1h)
        b  = sum(1 for r in onchain_results.values() if r.get("signal") == "BULLISH")
        br = sum(1 for r in onchain_results.values() if r.get("signal") == "BEARISH")
        n  = sum(1 for r in onchain_results.values() if r.get("signal") == "NEUTRAL")
        print(f"✅ BULLISH: {b} | BEARISH: {br} | NEUTRAL: {n}")
        return onchain_results
    except Exception as e:
        print(f"❌ On-chain analysis failed: {e}")
        return {}


def run_strategy_analysis(
    data_1h:         dict,
    data_4h:         dict,
    regimes:         dict,
    fundamental:     dict,
    onchain_results: dict,
) -> dict:
    """Generate multi-timeframe swing-trade signals for all symbols.

    Uses 4H data to qualify the macro trade environment and 1H data for
    entry triggers.  Each signal is cross-checked against fundamental bias
    and on-chain phase before being approved.

    Args:
        data_1h:         Mapping symbol → 1H DataFrame.
        data_4h:         Mapping symbol → 4H DataFrame.
        regimes:         Mapping symbol → regime dict.
        fundamental:     Shared macro bias dict.
        onchain_results: Mapping symbol → on-chain result dict.

    Returns:
        Mapping of symbol → approved signal dict (BUY or SELL only).
        Returns ``{}`` on any exception.
    """
    print("\n[5/6] 🎯 Generating trading signals...")
    try:
        signals = generate_multiple_signals(
            data_dict_1h     = data_1h,
            data_dict_4h     = data_4h,
            regimes          = regimes,
            fundamental_bias = fundamental,
            onchain_results  = onchain_results,
        )
        print(f"✅ Valid signals found: {len(signals)}")
        for symbol, sig in signals.items():
            print(
                f"  → {symbol}: {sig.get('signal')} "
                f"| {sig.get('strategy', '?')} "
                f"| confidence: {sig.get('confidence', '?')}"
            )
        return signals
    except Exception as e:
        print(f"❌ Strategy analysis failed: {e}")
        return {}


def run_risk_analysis(signals: dict) -> dict:
    """Validate signals against risk rules and calculate position sizes.

    Checks reward-to-risk ratio, SL distance bounds, signal quality, and
    confidence before approving each trade.  Sizes approved positions using
    fixed-fractional risk on the configured account equity.

    Args:
        signals: Mapping of symbol → signal dict from the Strategy Agent.

    Returns:
        Mapping of symbol → risk result dict from the Risk Agent.
        Returns ``{}`` on any exception.
    """
    print("\n[6/6] 🛡️ Running risk management...")
    try:
        risk_results  = validate_multiple_signals(signals, account_size=ACCOUNT_SIZE)
        valid_count   = sum(1 for r in risk_results.values() if r.get("valid"))
        invalid_count = len(risk_results) - valid_count
        print(f"✅ Valid: {valid_count} | Invalid: {invalid_count}")
        return risk_results
    except Exception as e:
        print(f"❌ Risk analysis failed: {e}")
        return {}


# ===========================================================================
# SECTION 3 — MAIN FUNCTIONS
# ===========================================================================

def run_single_scan(symbols: list[str] | None = None) -> dict:
    """Run one complete analysis cycle across the full symbol universe.

    Fetches the top-N symbols from CryptoCompare (or uses the provided list),
    executes all six pipeline stages in order, dispatches Telegram alerts for
    every risk-approved signal, and prints a completion summary box.

    Args:
        symbols: Optional list of symbol strings to scan.  When ``None``,
                 symbols are fetched from CryptoCompare's top-by-volume list;
                 if that also fails, ``settings.SYMBOLS`` is used as a
                 final fallback.

    Returns:
        dict with keys ``symbols_scanned``, ``valid_signals``, ``alerts_sent``,
        and ``duration_s``.
    """
    start_time = time.time()

    if symbols is None:
        try:
            symbols = get_top_symbols_from_cryptocompare(TOP_SYMBOLS_LIMIT)
            if not symbols:
                raise ValueError("Empty symbol list returned")
        except Exception as e:
            print(f"⚠️  Could not fetch top symbols ({e}) — using fallback list")
            symbols = SYMBOLS

    print_banner()
    print(f"\n🔍 Scanning {len(symbols)} symbols...")

    # --- Pipeline ---
    data_1h, data_4h = fetch_market_data(symbols)
    if not data_1h:
        send_error_alert("Market data fetch returned no results. Pipeline aborted.")
        return {
            "symbols_scanned": len(symbols),
            "valid_signals":   0,
            "alerts_sent":     0,
            "duration_s":      round(time.time() - start_time, 1),
        }

    regimes     = run_regime_analysis(data_1h)
    fundamental = run_fundamental_analysis()
    onchain     = run_onchain_analysis(data_1h)
    signals     = run_strategy_analysis(data_1h, data_4h, regimes, fundamental, onchain)
    risk_results = run_risk_analysis(signals)

    # --- Alerts ---
    send_signal_alerts(signals, risk_results)

    # --- Summary ---
    valid_count = sum(1 for r in risk_results.values() if r.get("valid"))
    duration    = round(time.time() - start_time, 1)

    print()
    print("╔══════════════════════════════════════════════╗")
    print(f"║  {'SCAN COMPLETE':<44}║")
    print(f"║  {'Symbols scanned : ' + str(len(symbols)):<44}║")
    print(f"║  {'Valid signals   : ' + str(valid_count):<44}║")
    print(f"║  {'Alerts sent     : ' + str(valid_count):<44}║")
    print(f"║  {'Duration        : ' + str(duration) + 's':<44}║")
    print("╚══════════════════════════════════════════════╝")

    return {
        "symbols_scanned": len(symbols),
        "valid_signals":   valid_count,
        "alerts_sent":     valid_count,
        "duration_s":      duration,
    }


def run_continuous(interval_hours: float = 1) -> None:
    """Run the full scan pipeline repeatedly on a fixed interval.

    Loops indefinitely, executing :func:`run_single_scan` and then sleeping
    until the next scheduled run.  A ``KeyboardInterrupt`` exits cleanly.
    Any other exception is logged, reported via Telegram, and the loop
    retries after a 5-minute back-off.

    Args:
        interval_hours: Hours between each scan cycle (default ``1``).
    """
    print(f"🔄 Starting continuous mode — scanning every {interval_hours}h")

    while True:
        try:
            run_single_scan()
            next_run = datetime.now() + timedelta(hours=interval_hours)
            print(f"\n⏰ Next scan at: {next_run.strftime('%Y-%m-%d %H:%M UTC')}")
            time.sleep(interval_hours * 3600)
        except KeyboardInterrupt:
            print("\n👋 Bot stopped by user")
            break
        except Exception as e:
            print(f"\n❌ Error in main loop: {e}")
            send_error_alert(f"Main loop error: {str(e)}\n{traceback.format_exc()}")
            print("⏳ Retrying in 5 minutes...")
            time.sleep(300)


# ===========================================================================
# SECTION 4 — ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "once"

    if mode == "once":
        run_single_scan()

    elif mode == "continuous":
        run_continuous(interval_hours=1)

    elif mode == "test":
        print("🧪 Test mode — BTC/USDT + ETH/USDT only")
        run_single_scan(symbols=["BTC/USDT", "ETH/USDT"])

    elif mode == "daily":
        run_continuous(interval_hours=24)

    else:
        print(f"❌ Unknown mode '{mode}'. Valid modes: once | continuous | daily | test")
        sys.exit(1)
