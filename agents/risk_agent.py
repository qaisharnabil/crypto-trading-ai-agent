"""
Risk Agent

Validates incoming trade signals against configured risk parameters and
calculates the appropriate position size for each trade. Uses ATR-based
stop-loss and take-profit levels to verify the minimum reward-to-risk ratio
is met, then sizes the position so that the maximum account risk percentage
is never exceeded. Rejects signals that fail any risk constraint.

Validation pipeline (all three checks must pass):
    1. :func:`validate_rr`             — R/R ratio ≥ MIN_RR_RATIO
    2. :func:`validate_sl_distance`    — SL distance 0.2 %–5.0 % of entry
    3. :func:`validate_signal_quality` — confidence, price-level sanity,
                                         correct SL/TP orientation

Position sizing uses fixed fractional risk: risk at most MAX_RISK_PERCENT
of account equity per trade, derived from the dollar distance to the SL.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from config.settings import (
    ACCOUNT_SIZE,
    MAX_RISK_PERCENT,
    MIN_CONFIDENCE,
    MIN_RR_RATIO,
    SYMBOLS,
    TIMEFRAME,
    HIGHER_TIMEFRAME,
    LIMIT,
    LIMIT_HTF,
)

# Hard-coded SL distance bounds (not exposed in settings — intentionally fixed)
_MAX_SL_DISTANCE = 5.0   # percent — beyond this the SL is too wide
_MIN_SL_DISTANCE = 0.2   # percent — tighter than this is too close to noise


# ===========================================================================
# SECTION 1 — VALIDATION
# ===========================================================================

def validate_rr(signal: dict) -> dict:
    """Verify that a signal's reward-to-risk ratio meets the minimum threshold.

    Derives the actual risk (distance from entry to SL) and the actual
    reward (distance from entry to TP) from the signal dict and computes
    the ratio.  A zero-risk distance (entry == SL) is treated as invalid to
    avoid division errors.

    Args:
        signal: Signal dict containing at minimum ``"entry"``, ``"sl"``,
                and ``"tp"`` keys with numeric values.

    Returns:
        dict with keys:
            * ``valid``         — ``True`` when ``rr_ratio ≥ MIN_RR_RATIO``
            * ``rr_ratio``      — computed ratio, rounded to 2 d.p.
            * ``required_rr``   — ``MIN_RR_RATIO`` from settings
            * ``actual_risk``   — absolute entry-to-SL distance
            * ``actual_reward`` — absolute TP-to-entry distance
    """
    entry = float(signal["entry"])
    sl    = float(signal["sl"])
    tp    = float(signal["tp"])

    actual_risk   = abs(entry - sl)
    actual_reward = abs(tp - entry)

    if actual_risk == 0:
        return {
            "valid":         False,
            "rr_ratio":      0.0,
            "required_rr":   MIN_RR_RATIO,
            "actual_risk":   0.0,
            "actual_reward": round(actual_reward, 4),
        }

    rr_ratio = round(actual_reward / actual_risk, 1)
    return {
        "valid":         rr_ratio >= MIN_RR_RATIO,
        "rr_ratio":      rr_ratio,
        "required_rr":   MIN_RR_RATIO,
        "actual_risk":   round(actual_risk, 4),
        "actual_reward": round(actual_reward, 4),
    }


def validate_sl_distance(signal: dict) -> dict:
    """Check that the stop-loss is neither too tight nor too wide.

    A stop placed within 0.2 % of entry is likely to be triggered by normal
    price noise.  A stop wider than 5.0 % implies excessive risk per unit
    and usually indicates a miscalculated ATR multiplier or an illiquid
    instrument.

    Args:
        signal: Signal dict with ``"entry"`` and ``"sl"`` keys.

    Returns:
        dict with keys:
            * ``valid``            — ``True`` when distance is in [0.2, 5.0] %
            * ``sl_distance_pct``  — distance as % of entry, rounded to 2 d.p.
            * ``max_allowed``      — 5.0
            * ``min_allowed``      — 0.2
    """
    entry = float(signal["entry"])
    sl    = float(signal["sl"])

    sl_distance_pct = round(abs(entry - sl) / entry * 100, 2)
    is_valid = _MIN_SL_DISTANCE <= sl_distance_pct <= _MAX_SL_DISTANCE

    return {
        "valid":           is_valid,
        "sl_distance_pct": sl_distance_pct,
        "max_allowed":     _MAX_SL_DISTANCE,
        "min_allowed":     _MIN_SL_DISTANCE,
    }


def validate_signal_quality(signal: dict) -> dict:
    """Run basic sanity checks on signal direction, price levels, and confidence.

    Three independent checks are performed:
        * **confidence_ok**    — ``signal["confidence"] ≥ MIN_CONFIDENCE``
        * **signal_type_ok**   — ``signal["signal"]`` is ``"BUY"`` or ``"SELL"``
        * **price_levels_ok**  — all price levels are positive and the SL/TP
          orientation is correct for the stated direction:
              - BUY:  ``sl < entry < tp``
              - SELL: ``tp < entry < sl``

    Args:
        signal: Fully populated signal dict.

    Returns:
        dict with keys:
            * ``valid``           — ``True`` when all three sub-checks pass
            * ``confidence_ok``   — bool
            * ``price_levels_ok`` — bool
            * ``signal_type_ok``  — bool
    """
    direction   = signal.get("signal", "")
    entry       = float(signal.get("entry", 0))
    sl          = float(signal.get("sl", 0))
    tp          = float(signal.get("tp", 0))
    confidence  = float(signal.get("confidence", 0))

    confidence_ok  = confidence >= MIN_CONFIDENCE
    signal_type_ok = direction in ("BUY", "SELL")

    prices_positive = entry > 0 and sl > 0 and tp > 0
    if direction == "BUY":
        orientation_ok = sl < entry < tp
    elif direction == "SELL":
        orientation_ok = tp < entry < sl
    else:
        orientation_ok = False

    price_levels_ok = prices_positive and orientation_ok

    return {
        "valid":           confidence_ok and signal_type_ok and price_levels_ok,
        "confidence_ok":   confidence_ok,
        "price_levels_ok": price_levels_ok,
        "signal_type_ok":  signal_type_ok,
    }


# ===========================================================================
# SECTION 2 — POSITION SIZING
# ===========================================================================

def calculate_position_size(
    signal: dict,
    account_size: float | None = None,
) -> dict:
    """Calculate position size using fixed fractional risk management.

    Risks exactly ``MAX_RISK_PERCENT`` % of the account equity per trade.
    The number of units to buy/sell is derived by dividing the dollar risk
    budget by the per-unit distance to the stop-loss.

    Formula:
        position_size = risk_amount / sl_distance_per_unit

    Where:
        risk_amount = account_size × (MAX_RISK_PERCENT / 100)

    Args:
        signal:       Signal dict with ``"entry"`` and ``"sl"`` keys.
        account_size: Override account equity in USDT.  Uses
                      ``settings.ACCOUNT_SIZE`` when omitted.

    Returns:
        dict with keys:
            * ``position_size``  — units of base currency (e.g. 0.013 BTC)
            * ``position_value`` — notional value in USDT
            * ``risk_amount``    — USDT actually at risk (= account × risk %)
            * ``risk_percent``   — effective risk percentage
            * ``account_size``   — account equity used for the calculation
    """
    account  = account_size if account_size is not None else ACCOUNT_SIZE
    entry    = float(signal["entry"])
    sl       = float(signal["sl"])

    risk_amount = account * (MAX_RISK_PERCENT / 100)
    sl_distance = abs(entry - sl)

    # Guard against near-zero SL distance — covers floating-point precision
    # issues on micro-price coins (PEPE, SHIB, BONK) where ATR × multiplier
    # may round to the same value as entry.
    if sl_distance < 1e-10:
        return {
            "position_size":  0.0,
            "position_value": 0.0,
            "risk_amount":    round(risk_amount, 2),
            "risk_percent":   MAX_RISK_PERCENT,
            "account_size":   account,
        }

    position_size = risk_amount / sl_distance

    # Scale decimal precision to the coin's price magnitude so sub-cent
    # coins produce readable unit counts rather than many trailing zeros.
    if entry < 0.001:
        position_size = round(position_size, 0)   # whole units for micro-price coins
    elif entry < 1:
        position_size = round(position_size, 2)
    else:
        position_size = round(position_size, 4)

    position_value = round(position_size * entry, 2)
    risk_percent   = round((risk_amount / account) * 100, 2)

    return {
        "position_size":  position_size,
        "position_value": position_value,
        "risk_amount":    round(risk_amount, 2),
        "risk_percent":   risk_percent,
        "account_size":   account,
    }


# ===========================================================================
# SECTION 3 — MASTER FUNCTION
# ===========================================================================

def validate_and_size(
    signal: dict | None,
    account_size: float | None = None,
) -> dict:
    """Run the complete risk validation and position-sizing pipeline.

    Sequentially executes all three validation checks and, if all pass,
    calculates the position size.  Returns a unified result dict that
    downstream agents (Alert, Execution) can consume directly.

    Args:
        signal:       Signal dict from the Strategy Agent, or ``None``.
        account_size: Optional account equity override.

    Returns:
        On **failure** (any check fails or no signal):
            ``{"valid": False, "reason": str, "checks": {...}}``

        On **success**:
            ``{"valid": True, "position_size": float, "position_value": float,
               "risk_amount": float, "risk_percent": float,
               "account_size": float, "rr_ratio": float,
               "sl_distance_pct": float, "checks": {...}}``
    """
    if signal is None or signal.get("signal") in ("NO_TRADE", None):
        return {"valid": False, "reason": "No signal"}

    entry = float(signal.get("entry", 0))
    sl    = float(signal.get("sl",    0))
    tp    = float(signal.get("tp",    0))

    if entry <= 0 or sl <= 0 or tp <= 0:
        return {"valid": False, "reason": "Invalid price levels (zero or negative)"}

    if entry == sl:
        return {"valid": False, "reason": "SL equals entry — division by zero"}

    rr_check      = validate_rr(signal)
    sl_check      = validate_sl_distance(signal)
    quality_check = validate_signal_quality(signal)

    checks = {"rr": rr_check, "sl_distance": sl_check, "quality": quality_check}

    # --- Build failure list ---
    failed_checks: list[str] = []

    if not rr_check["valid"]:
        failed_checks.append(
            f"RR too low: {rr_check['rr_ratio']} (required: {rr_check['required_rr']})"
        )

    if not sl_check["valid"]:
        failed_checks.append(
            f"SL distance invalid: {sl_check['sl_distance_pct']}% "
            f"(allowed: {sl_check['min_allowed']}–{sl_check['max_allowed']}%)"
        )

    if not quality_check["valid"]:
        sub_failures = []
        if not quality_check["confidence_ok"]:
            sub_failures.append(
                f"confidence {signal.get('confidence', 0)} < {MIN_CONFIDENCE}"
            )
        if not quality_check["signal_type_ok"]:
            sub_failures.append(f"unknown signal type: {signal.get('signal')}")
        if not quality_check["price_levels_ok"]:
            sub_failures.append("price levels invalid or wrong SL/TP orientation")
        failed_checks.append("Signal quality: " + "; ".join(sub_failures))

    if failed_checks:
        return {
            "valid":  False,
            "reason": "; ".join(failed_checks),
            "checks": checks,
        }

    # --- All checks passed — size the position ---
    sizing = calculate_position_size(signal, account_size)

    return {
        "valid":           True,
        "position_size":   sizing["position_size"],
        "position_value":  sizing["position_value"],
        "risk_amount":     sizing["risk_amount"],
        "risk_percent":    sizing["risk_percent"],
        "account_size":    sizing["account_size"],
        "rr_ratio":        rr_check["rr_ratio"],
        "sl_distance_pct": sl_check["sl_distance_pct"],
        "checks":          checks,
    }


def validate_multiple_signals(
    signals_dict: dict[str, dict],
    account_size: float | None = None,
) -> dict[str, dict]:
    """Validate and size every signal in a batch.

    Calls :func:`validate_and_size` for each symbol and logs a one-line
    summary to stdout.  Both valid and invalid results are included in the
    returned dict so the Alert Agent can report rejections as well as
    approvals.

    Args:
        signals_dict: Mapping of symbol → signal dict (may include
                      ``"NO_TRADE"`` entries).
        account_size: Optional account equity override applied to all
                      symbols.

    Returns:
        Mapping of symbol → risk result dict (same structure as
        :func:`validate_and_size`).
    """
    results: dict[str, dict] = {}

    for symbol, signal in signals_dict.items():
        try:
            result = validate_and_size(signal, account_size)
            results[symbol] = result

            if result["valid"]:
                print(
                    f"[RiskAgent] {symbol}: VALID — "
                    f"size: {result['position_size']} units  |  "
                    f"R/R: 1:{result['rr_ratio']}  |  "
                    f"SL: {result['sl_distance_pct']}%"
                )
            else:
                print(f"[RiskAgent] {symbol}: INVALID — {result['reason']}")
        except Exception as e:
            print(f"[RiskAgent] {symbol}: ERROR — {e}")
            results[symbol] = {"valid": False, "reason": str(e)}

    return results


# ===========================================================================
# SECTION 4 — SELF-TEST
# ===========================================================================

if __name__ == "__main__":
    from agents.data_agent       import get_multiple_ohlcv
    from agents.regime_agent     import detect_multiple_regimes
    from agents.fundamental_agent import analyze_market_bias
    from agents.onchain_agent    import analyze_multiple_onchain
    from agents.strategy_agent   import generate_multiple_signals

    SEP_MAJOR = "=" * 60
    SEP_MINOR = "-" * 60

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

    print("Generating strategy signals …")
    signals = generate_multiple_signals(
        data_dict_1h     = data_1h,
        data_dict_4h     = data_4h,
        regimes          = regimes,
        fundamental_bias = fundamental_bias,
        onchain_results  = onchain_results,
    )

    # Include NO_TRADE entries so the risk report covers all symbols
    all_signals = {
        sym: signals.get(sym, {"signal": "NO_TRADE"})
        for sym in SYMBOLS
    }

    print("\nValidating signals …")
    risk_results = validate_multiple_signals(all_signals, account_size=ACCOUNT_SIZE)

    valid_count = sum(1 for r in risk_results.values() if r["valid"])

    print()
    print(SEP_MAJOR)
    print("RISK MANAGEMENT VALIDATION")
    print(SEP_MAJOR)

    for symbol in SYMBOLS:
        sig = all_signals.get(symbol, {})
        r   = risk_results.get(symbol, {})
        sig_label = sig.get("signal", "NO TRADE")

        print(f"{symbol} — {sig_label} signal")

        if r.get("valid"):
            print(f"  Valid         : ✅ YES")
            print(f"  Position Size : {r['position_size']} {symbol.split('/')[0]}")
            print(f"  Position Value: ${r['position_value']}")
            print(f"  Risk Amount   : ${r['risk_amount']} ({r['risk_percent']}% of account)")
            print(f"  R/R Ratio     : 1:{r['rr_ratio']}")
            print(f"  SL Distance   : {r['sl_distance_pct']}%")
        else:
            print(f"  Valid         : ❌ NO")
            print(f"  Reason        : {r.get('reason', 'Unknown')}")

        print(SEP_MINOR)

    print(SEP_MAJOR)
    print(f"Valid signals: {valid_count}/{len(SYMBOLS)}")
    print(SEP_MAJOR)
