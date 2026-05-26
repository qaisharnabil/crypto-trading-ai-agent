# 🤖 Crypto Trading AI Agent System

> Autonomous multi-agent system for crypto futures swing trading with real-time Telegram alerts.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Platform](https://img.shields.io/badge/Platform-Windows%20VPS-lightgrey)
![Status](https://img.shields.io/badge/Status-Live%20Forward%20Testing-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🎯 Overview

A production-deployed, fully autonomous trading intelligence system that scans **92+ cryptocurrency pairs** every 12 hours using a pipeline of **7 specialized AI agents**. The system generates high-quality swing trade signals with built-in risk management and delivers alerts directly to Telegram.

Built as a personal quantitative finance project combining financial engineering, data pipeline architecture, and automated deployment.

## 🏗️ System Architecture

```
                ┌─────────────────────────────────┐
                │     MAIN ORCHESTRATOR           │
                │     main.py                     │
                └──────────────┬──────────────────┘
                               │
   ┌──────────────────────────────────────────────┐
   │                                              │
   ▼                                              ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│ DATA AGENT  │  │REGIME AGENT │  │FUNDAMENTAL  │  │  ON-CHAIN   │
│CryptoCompare│  │ ADX-based   │  │Fear&Greed + │  │Wyckoff+CVD  │
│ 92 symbols  │  │TREND/RANGE  │  │News + Macro │  │+ OI Proxy   │
└──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
       │                │                │                │
       └────────────────┴────────┬───────┴────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │    STRATEGY AGENT       │
                    │  4H Trend + 1H Entry    │
                    │  TREND / MEAN REVERSION │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │      RISK AGENT         │
                    │  ATR SL/TP + Sizing     │
                    │  Max 1% risk per trade  │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │      ALERT AGENT        │
                    │   Telegram Bot API      │
                    └─────────────────────────┘
```

## 🤖 Agent Details

| Agent | File | Purpose | Output |
|-------|------|---------|--------|
| Data Agent | `data_agent.py` | Fetch OHLCV from CryptoCompare | DataFrame per symbol |
| Regime Agent | `regime_agent.py` | Classify TREND/RANGE via ADX | Regime per symbol |
| Fundamental Agent | `fundamental_agent.py` | Fear&Greed + RSS News + Macro | Market bias score |
| On-Chain Agent | `onchain_agent.py` | Wyckoff + CVD + OI Proxy | Phase classification |
| Strategy Agent | `strategy_agent.py` | Multi-timeframe swing signals | BUY/SELL signals |
| Risk Agent | `risk_agent.py` | Validate & size positions | Position parameters |
| Alert Agent | `alert_agent.py` | Send Telegram notifications | Formatted alerts |

## 📊 Trading Strategy

**Style:** Swing Trade (2–5 days hold)
**Timeframes:** 4H trend qualification → 1H entry trigger
**Universe:** Top 92 crypto pairs by volume (auto-updated)

### Signal Generation Flow

```
4H Regime Detection (ADX > 30 = TREND, else RANGE)
            ↓
4H HTF Qualification (min 2/3 conditions)
            ↓
1H Entry Trigger (min 3/4 conditions)
            ↓
Multi-layer Filter (Fundamental + OnChain + Confidence ≥ 0.75)
            ↓
Risk Validation (RR ≥ 1:2, SL 0.2–5%, Max 1% risk)
            ↓
Top 5 signals by confidence → Telegram Alert
```

## 🛡️ Risk Management

- **Max risk per trade:** 1% of account
- **Minimum R/R ratio:** 1:2.0
- **SL:** Entry ± (ATR × 1.5)
- **TP:** Entry ± (ATR × 3.0)
- **Position sizing:** Risk amount ÷ SL distance
- **Max signals per scan:** 5 (sorted by confidence)

## 🌍 Fundamental Analysis

Three-layer market bias detection:

| Layer | Source | Weight |
|-------|--------|--------|
| Fear & Greed Index | alternative.me (free) | 35% |
| News Sentiment | RSS: CoinDesk, CoinTelegraph, Decrypt, Bitcoin Magazine | 30% |
| Macro Sentiment | DXY + SPY via yfinance (free) | 35% |

## ⚙️ Setup

### Prerequisites

```bash
Python 3.11+
pip install -r requirements.txt
```

### Configuration

```bash
# Copy template and fill in credentials
cp config/settings.example.py config/settings.py
```

Edit `config/settings.py`:

```python
TELEGRAM_BOT_TOKEN = "your_bot_token"
TELEGRAM_CHAT_ID   = "your_chat_id"
ACCOUNT_SIZE       = 10000  # your account size in USDT
```

### Run

```bash
# Single scan (92 pairs)
python main.py once

# Test mode (BTC + ETH only)
python main.py test

# Run every 24 hours
python main.py daily

# Run every 1 hour
python main.py continuous
```

## 🧪 Testing

```bash
python tests/test_all_agents.py
```

Expected output: **8/8 agents PASSED**

## 📁 Project Structure

```
crypto_trading_agent/
├── agents/
│   ├── data_agent.py          # CryptoCompare OHLCV fetcher
│   ├── regime_agent.py        # ADX-based market regime
│   ├── fundamental_agent.py   # Fear&Greed + News + Macro
│   ├── onchain_agent.py       # Wyckoff + CVD + OI proxy
│   ├── strategy_agent.py      # Multi-TF swing strategy
│   ├── risk_agent.py          # Position sizing & validation
│   └── alert_agent.py         # Telegram notifications
├── config/
│   ├── settings.py            # Your config (not in repo)
│   └── settings.example.py   # Template config
├── utils/
│   ├── indicators.py          # EMA, ATR, ADX, Volume MA
│   ├── helpers.py             # Utility functions
│   └── logger.py              # Logging utility
├── tests/
│   └── test_all_agents.py     # Full test suite
├── main.py                    # Main orchestrator
├── requirements.txt
└── README.md
```

## 📈 Forward Testing

Currently in forward testing phase. Results will be updated after 100 trades.

| Metric | Target | Current |
|--------|--------|---------|
| Win Rate | > 45% | In Progress |
| Avg R/R | > 1:2 | In Progress |
| Max Drawdown | < 10% | In Progress |
| Profit Factor | > 1.5 | In Progress |

## 🔮 Roadmap

- [ ] Backtesting engine with historical data
- [ ] Machine learning probability filter
- [ ] Real on-chain data (Glassnode / CryptoQuant API)
- [ ] Web dashboard for monitoring
- [ ] Database logging for trade history
- [ ] Multi-exchange support

## ⚠️ Disclaimer

This project is for educational and research purposes only. Not financial advice. Cryptocurrency trading involves substantial risk. Always do your own research (DYOR).

## 👨‍💻 Author

Built by a Physics Engineering student at ITS (Institut Teknologi Sepuluh Nopember) as a quantitative finance portfolio project.

If you find this useful, please ⭐ the repository!
