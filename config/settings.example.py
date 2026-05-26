# ============================================================
# CONFIGURATION TEMPLATE
# Copy this file to settings.py and fill in your credentials
# DO NOT commit settings.py to version control
# ============================================================

# ============================================================
# CRYPTO TRADING AI AGENT SYSTEM — CONFIGURATION
# ============================================================

# --- DATA SOURCE ---
DATA_SOURCE = "cryptocompare"
CRYPTOCOMPARE_BASE_URL = "https://min-api.cryptocompare.com/data/v2"
TOP_SYMBOLS_LIMIT = 100
SYMBOLS = ["BTC/USDT", "ETH/USDT"]  # fallback symbols

# --- TIMEFRAMES ---
TIMEFRAME = "1h"          # Entry timeframe
HIGHER_TIMEFRAME = "4h"   # Trend/Regime timeframe
LIMIT = 200               # Candles for 1H
LIMIT_HTF = 100           # Candles for 4H

# --- TRADING STYLE ---
TRADING_STYLE = "SWING"   # 4H trend + 1H entry

# --- EMA SETTINGS ---
EMA_FAST = 20
EMA_SLOW = 50
EMA_TREND = 200

# --- ADX SETTINGS ---
ADX_THRESHOLD = 30        # Above = TREND, Below = RANGE
ADX_STRONG = 40           # Strong trend

# --- ATR SETTINGS ---
ATR_MULTIPLIER_SL = 1.5
ATR_MULTIPLIER_TP = 3.0

# --- VOLUME ---
VOLUME_CONFIRM = True
VOLUME_MA_PERIOD = 20

# --- STRATEGY FILTERS ---
TREND_REQUIRE_HTF_CONFIRM = True
RANGE_REQUIRE_HTF_CONFIRM = True
MIN_CONFIDENCE = 0.75

# --- RISK MANAGEMENT ---
MAX_RISK_PERCENT = 1.0    # Max 1% risk per trade
MIN_RR_RATIO = 2.0        # Minimum 1:2 RR
ACCOUNT_SIZE = 10000      # Default account size in USDT

# --- FUNDAMENTAL ANALYSIS ---
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1"
COINGECKO_URL = "https://api.coingecko.com/api/v3"
WEIGHT_FEAR_GREED = 0.35
WEIGHT_NEWS_SENTIMENT = 0.30
WEIGHT_MACRO = 0.35
FEAR_GREED_BULLISH = 60
FEAR_GREED_BEARISH = 40
DXY_TICKER = "DX-Y.NYB"
SPY_TICKER = "SPY"

# --- RSS NEWS FEEDS ---
RSS_FEEDS = [
    "https://feeds.feedburner.com/CoinDesk",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/.rss/full/",
]
RSS_TIMEOUT = 5           # Seconds per feed
RSS_MAX_ENTRIES = 5       # Max entries per feed

# --- TELEGRAM ---
TELEGRAM_BOT_TOKEN = "your_telegram_bot_token_here"
TELEGRAM_CHAT_ID = "your_telegram_chat_id_here"

# --- SCAN SETTINGS ---
SCAN_INTERVAL_HOURS = 24  # Run once per day
SCAN_MODE = "once"        # once / continuous / daily / test
MAX_SIGNALS = 5           # Maximum signals returned per scan (ranked by confidence)
