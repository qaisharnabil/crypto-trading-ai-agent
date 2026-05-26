"""
Alert Agent

Delivers real-time trade notifications and system status updates via the
Telegram Bot API. Formats approved trade signals — including symbol, direction,
entry price, stop-loss, take-profit, and position size — into human-readable
HTML messages and dispatches them to the configured Telegram chat. Also handles
summary, no-signal, and error notifications for operational monitoring.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time
from datetime import datetime, timezone

import requests

from config.settings import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
)
from utils.helpers import format_number


# ===========================================================================
# SECTION 1 — TELEGRAM CORE
# ===========================================================================

def send_telegram_message(message: str, parse_mode: str = "HTML") -> bool:
    """Send a message to the configured Telegram chat.

    Args:
        message:    Text to send.  HTML tags are supported when
                    ``parse_mode="HTML"`` (the default).
        parse_mode: Telegram parse mode — ``"HTML"`` or ``"Markdown"``.

    Returns:
        ``True`` on HTTP 200, ``False`` on misconfiguration or any exception.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[AlertAgent] WARNING: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not configured.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id":    TELEGRAM_CHAT_ID,
        "text":       message,
        "parse_mode": parse_mode,
    }

    try:
        response = requests.post(url, json=payload, timeout=10)
        if response.status_code == 200:
            return True
        print(f"[AlertAgent] Telegram returned status {response.status_code}: {response.text}")
        return False
    except Exception as e:
        print(f"[AlertAgent] Failed to send Telegram message: {e}")
        return False


def test_connection() -> bool:
    """Send a test message to verify the bot token and chat ID are working.

    Returns:
        ``True`` if the message was delivered, ``False`` otherwise.
    """
    return send_telegram_message("🤖 Trading Bot connected successfully!")


# ===========================================================================
# SECTION 2 — MESSAGE FORMATTERS
# ===========================================================================

def format_price_change(value: float) -> str:
    """Format a price percentage change with an explicit sign and two decimals.

    Args:
        value: Percentage value (e.g. ``-0.52`` for −0.52 %).

    Returns:
        Signed string, e.g. ``"+1.25%"`` or ``"-0.52%"``.
    """
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}%"


def _confidence_stars(confidence: float) -> str:
    if confidence >= 0.8:
        return "⭐⭐⭐⭐⭐"
    if confidence >= 0.6:
        return "⭐⭐⭐"
    if confidence >= 0.4:
        return "⭐⭐"
    return "⭐"


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def format_signal_alert(signal: dict, risk_result: dict, symbol: str) -> str:
    """Build a rich HTML Telegram message for a single approved trade signal.

    Combines trade setup (entry / SL / TP), position sizing from the Risk
    Agent, and the multi-agent analysis context (regime, fundamental bias,
    on-chain phase) into one structured message.

    Args:
        signal:      Signal dict from the Strategy Agent.
        risk_result: Validated and sized result dict from the Risk Agent.
        symbol:      Market symbol string (e.g. ``"BTC/USDT"``).

    Returns:
        Formatted HTML string ready to pass to :func:`send_telegram_message`.
    """
    direction  = signal.get("signal", "")
    entry      = float(signal.get("entry", 0))
    sl         = float(signal.get("sl", 0))
    tp         = float(signal.get("tp", 0))
    strategy   = signal.get("strategy", "UNKNOWN")
    timeframe  = signal.get("timeframe", "?")
    confidence = float(signal.get("confidence", 0))
    reasons    = signal.get("reasons", [])

    regime           = signal.get("regime", "UNKNOWN")
    regime_direction = signal.get("regime_direction", "UNKNOWN")
    fundamental_bias = signal.get("fundamental_bias", "NEUTRAL")
    fund_confidence  = signal.get("fundamental_confidence", "?")
    onchain_signal   = signal.get("onchain_signal", "NEUTRAL")
    onchain_phase    = signal.get("onchain_phase", "NEUTRAL")

    pos_size  = risk_result.get("position_size", 0)
    pos_value = risk_result.get("position_value", 0)
    risk_amt  = risk_result.get("risk_amount", 0)
    risk_pct  = risk_result.get("risk_percent", 0)
    rr_ratio  = risk_result.get("rr_ratio", 0)

    sl_pct = round((sl - entry) / entry * 100, 2)
    tp_pct = round((tp - entry) / entry * 100, 2)

    signal_emoji  = "🟢" if direction == "BUY" else "🔴"
    regime_emoji  = "📈" if regime == "TREND" else "📊"
    bias_emoji    = (
        "🟢" if fundamental_bias == "BULLISH"
        else "🔴" if fundamental_bias == "BEARISH"
        else "⚪"
    )
    onchain_emoji = (
        "🟢" if onchain_signal == "BULLISH"
        else "🔴" if onchain_signal == "BEARISH"
        else "⚪"
    )

    stars        = _confidence_stars(confidence)
    base_symbol  = symbol.split("/")[0]
    reasons_text = "\n".join(f"• {r}" for r in reasons) if reasons else "• N/A"

    return (
        f"{signal_emoji} <b>TRADING SIGNAL</b> {signal_emoji}\n"
        f"\n"
        f"<b>Pair:</b> {symbol} (FUTURES)\n"
        f"<b>Signal:</b> {signal_emoji} {direction}\n"
        f"<b>Strategy:</b> {strategy} ({timeframe})\n"
        f"\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💰 <b>TRADE SETUP</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Entry:</b>  ${format_number(entry)}\n"
        f"<b>Stop Loss:</b>  ${format_number(sl)} ({format_price_change(sl_pct)})\n"
        f"<b>Take Profit:</b>  ${format_number(tp)} ({format_price_change(tp_pct)})\n"
        f"<b>R/R Ratio:</b>  1:{rr_ratio}\n"
        f"\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>POSITION SIZE</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Size:</b>  {pos_size} units\n"
        f"<b>Value:</b>  ${format_number(pos_value)}\n"
        f"<b>Risk:</b>  ${format_number(risk_amt)} ({risk_pct}%)\n"
        f"\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🔍 <b>ANALYSIS</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{regime_emoji} <b>Regime:</b>  {regime} ({regime_direction})\n"
        f"{bias_emoji} <b>Fundamental:</b>  {fundamental_bias} ({fund_confidence})\n"
        f"{onchain_emoji} <b>On-Chain:</b>  {onchain_signal}\n"
        f"<b>Phase:</b>  {onchain_phase}\n"
        f"<b>Confidence:</b>  {confidence} {stars}\n"
        f"\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📝 <b>REASONS</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{reasons_text}\n"
        f"\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🕐 {_now_utc()}\n"
        f"<i>⚠️ This is not financial advice. DYOR.</i>"
    )


def format_summary_alert(signals: dict, risk_results: dict) -> str:
    """Build a concise summary message listing all signals found in a scan.

    Intended to be sent before the individual detailed alerts so the user
    gets a quick overview first.

    Args:
        signals:      Mapping of symbol → signal dict (only actionable signals).
        risk_results: Mapping of symbol → risk result dict.

    Returns:
        Formatted HTML string.
    """
    lines = []
    for symbol, signal in signals.items():
        risk = risk_results.get(symbol, {})
        if not risk.get("valid"):
            continue
        direction = signal.get("signal", "?")
        entry     = float(signal.get("entry", 0))
        emoji     = "🟢" if direction == "BUY" else "🔴"
        lines.append(f"{emoji} {symbol} — {direction} @ ${format_number(entry)}")

    signal_lines = "\n".join(lines) if lines else "  (none passed risk checks)"

    return (
        f"🤖 <b>DAILY TRADING SCAN</b>\n"
        f"\n"
        f"📅 {_now_utc()}\n"
        f"📊 Signals found: {len(lines)}\n"
        f"\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{signal_lines}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"\n"
        f"<i>Detailed alerts to follow...</i>"
    )


def format_no_signal_alert(symbols_scanned: int) -> str:
    """Build a no-signal notification for when the scan finds nothing tradeable.

    Args:
        symbols_scanned: Number of symbols that were evaluated.

    Returns:
        Formatted HTML string.
    """
    return (
        f"🤖 <b>DAILY TRADING SCAN</b>\n"
        f"\n"
        f"📅 {_now_utc()}\n"
        f"🔍 Scanned: {symbols_scanned} symbols\n"
        f"\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"😴 No valid signals found\n"
        f"Market conditions not favorable\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"\n"
        f"<i>Next scan in 1 hour</i>"
    )


# ===========================================================================
# SECTION 3 — MASTER FUNCTIONS
# ===========================================================================

def send_signal_alerts(signals: dict, risk_results: dict) -> None:
    """Dispatch Telegram alerts for all risk-approved signals.

    If no valid signals exist, sends a no-signal notification and returns.
    Otherwise sends a summary first, then one detailed alert per approved
    signal with a 1-second pause between messages to avoid Telegram
    rate limits.

    Args:
        signals:      Mapping of symbol → signal dict from the Strategy Agent.
        risk_results: Mapping of symbol → risk result dict from the Risk Agent.
    """
    valid_symbols = [s for s in signals if risk_results.get(s, {}).get("valid")]

    if not valid_symbols:
        symbols_scanned = len(risk_results)
        msg = format_no_signal_alert(symbols_scanned)
        send_telegram_message(msg)
        return

    summary = format_summary_alert(signals, risk_results)
    send_telegram_message(summary)
    time.sleep(1)

    for symbol in valid_symbols:
        signal      = signals[symbol]
        risk_result = risk_results[symbol]
        msg = format_signal_alert(signal, risk_result, symbol)
        send_telegram_message(msg)
        print(f"[AlertAgent] Sent alert for {symbol}")
        time.sleep(1)


def send_error_alert(error_message: str) -> bool:
    """Send an error notification to the Telegram chat.

    Args:
        error_message: Description of the error that occurred.

    Returns:
        ``True`` if the message was delivered, ``False`` otherwise.
    """
    msg = (
        f"⚠️ <b>TRADING BOT ERROR</b>\n"
        f"\n"
        f"{error_message}\n"
        f"\n"
        f"🕐 {_now_utc()}"
    )
    return send_telegram_message(msg)


# ===========================================================================
# SECTION 4 — SELF-TEST
# ===========================================================================

if __name__ == "__main__":
    from agents.data_agent        import get_multiple_ohlcv
    from agents.regime_agent      import detect_multiple_regimes
    from agents.fundamental_agent import analyze_market_bias
    from agents.onchain_agent     import analyze_multiple_onchain
    from agents.strategy_agent    import generate_multiple_signals
    from agents.risk_agent        import validate_multiple_signals
    from config.settings import (
        SYMBOLS, TIMEFRAME, HIGHER_TIMEFRAME, LIMIT, LIMIT_HTF, ACCOUNT_SIZE,
    )

    print("Testing Telegram connection …")
    connected = test_connection()
    print(f"Connection: {'OK' if connected else 'FAILED (check token/chat_id)'}")

    print("Fetching market data …")
    data_1h = get_multiple_ohlcv(SYMBOLS, timeframe=TIMEFRAME,        limit=LIMIT)
    data_4h = get_multiple_ohlcv(SYMBOLS, timeframe=HIGHER_TIMEFRAME, limit=LIMIT_HTF)

    if not data_1h or not data_4h:
        print("Insufficient data — aborting.")
        raise SystemExit(1)

    print("Running agents …")
    regimes          = detect_multiple_regimes(data_1h)
    fundamental_bias = analyze_market_bias()
    onchain_results  = analyze_multiple_onchain(data_1h)

    print("Generating signals …")
    signals = generate_multiple_signals(
        data_dict_1h     = data_1h,
        data_dict_4h     = data_4h,
        regimes          = regimes,
        fundamental_bias = fundamental_bias,
        onchain_results  = onchain_results,
    )

    all_signals = {
        sym: signals.get(sym, {"signal": "NO_TRADE"})
        for sym in SYMBOLS
    }

    print("Validating signals …")
    risk_results = validate_multiple_signals(all_signals, account_size=ACCOUNT_SIZE)

    print("Sending alerts …")
    send_signal_alerts(signals, risk_results)
    print("[AlertAgent] All alerts sent successfully")
