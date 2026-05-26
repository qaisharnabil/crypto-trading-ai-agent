"""
Logger Utility

Lightweight console logger with optional ANSI colour support via colorama.
Falls back to plain-text output automatically if colorama is not installed.

Levels
------
INFO     — general operational messages  (cyan)
WARNING  — recoverable issues            (yellow)
ERROR    — failures that need attention  (red)
SUCCESS  — positive outcomes             (green)

Format
------
[2026-05-22 17:23:04] [INFO] message text here
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Optional colour support
# ---------------------------------------------------------------------------
try:
    from colorama import Fore, Style, init as _colorama_init
    _colorama_init(autoreset=True)
    _COLORS = True
except ImportError:
    _COLORS = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _format(level: str, msg: str) -> str:
    return f"[{_timestamp()}] [{level}] {msg}"


def _print(level: str, msg: str, color: str | None = None) -> None:
    line = _format(level, msg)
    if _COLORS and color:
        print(f"{color}{line}{Style.RESET_ALL}")
    else:
        print(line)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def log_info(msg: str) -> None:
    """Print an informational message (cyan when colours are available)."""
    _print("INFO", msg, Fore.CYAN if _COLORS else None)


def log_warning(msg: str) -> None:
    """Print a warning message (yellow when colours are available)."""
    _print("WARNING", msg, Fore.YELLOW if _COLORS else None)


def log_error(msg: str) -> None:
    """Print an error message (red when colours are available)."""
    _print("ERROR", msg, Fore.RED if _COLORS else None)


def log_success(msg: str) -> None:
    """Print a success message (green when colours are available)."""
    _print("SUCCESS", msg, Fore.GREEN if _COLORS else None)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    log_info("System starting up")
    log_warning("CryptoCompare rate limit approaching")
    log_error("Failed to fetch OHLCV for BTC/USDT")
    log_success("Signal generated: BTC/USDT BUY @ $77,500")
