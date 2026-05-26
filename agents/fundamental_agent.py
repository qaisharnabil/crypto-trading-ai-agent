"""
Fundamental Agent

Determines the macro market bias (BULLISH, BEARISH, or NEUTRAL) by aggregating
three independent sentiment layers:

    1. Fear & Greed Index  — crowd psychology score from alternative.me
    2. News Sentiment      — RSS headline analysis across major crypto outlets
    3. Macro Sentiment     — DXY and SPY trend direction via yfinance

Each layer returns a normalised score in [0.0, 1.0] (higher = more bullish).
A weighted average of all three scores produces a single ``final_score`` that
drives the overall ``market_bias`` label consumed by the Strategy Agent.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re

import feedparser
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config.settings import (
    DXY_TICKER,
    FEAR_GREED_BEARISH,
    FEAR_GREED_BULLISH,
    FEAR_GREED_URL,
    SPY_TICKER,
)

# ---------------------------------------------------------------------------
# RSS feed sources for news sentiment
# ---------------------------------------------------------------------------
RSS_FEEDS = [
    "https://feeds.feedburner.com/CoinDesk",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/.rss/full/",
]

# ---------------------------------------------------------------------------
# Keyword lexicons
# ---------------------------------------------------------------------------
BULLISH_KEYWORDS = [
    "bull", "surge", "rally", "breakout", "adoption", "partnership",
    "upgrade", "bullish", "pump", "ath", "high", "gain", "growth",
    "recover", "rise", "positive", "buy", "accumulate", "support",
]

BEARISH_KEYWORDS = [
    "bear", "crash", "dump", "hack", "ban", "regulation", "fear",
    "bearish", "sell", "lawsuit", "fraud", "warning", "risk",
    "decline", "drop", "loss", "negative", "concern", "threat",
]


# ---------------------------------------------------------------------------
# Layer 1 — Fear & Greed Index
# ---------------------------------------------------------------------------

def get_fear_greed() -> dict:
    """Fetch the Crypto Fear & Greed Index from alternative.me.

    Retrieves the latest index reading and maps it to a three-state
    sentiment label using the ``FEAR_GREED_BULLISH`` / ``FEAR_GREED_BEARISH``
    thresholds defined in settings:

        * value > FEAR_GREED_BULLISH (60) → score = 1.0, sentiment = "BULLISH"
        * value < FEAR_GREED_BEARISH (40) → score = 0.0, sentiment = "BEARISH"
        * otherwise                        → score = 0.5, sentiment = "NEUTRAL"

    Returns:
        dict with keys:
            * ``score``     — normalised float in {0.0, 0.5, 1.0}
            * ``sentiment`` — ``"BULLISH"``, ``"BEARISH"``, or ``"NEUTRAL"``
            * ``value``     — raw index integer (0–100)
            * ``label``     — human-readable label from the API
              (e.g. ``"Extreme Greed"``)

        Falls back to ``score=0.5, sentiment="NEUTRAL", value=50,
        label="Unknown"`` on any exception.
    """
    try:
        response = requests.get(FEAR_GREED_URL, timeout=10)
        response.raise_for_status()
        payload = response.json()

        entry = payload["data"][0]
        value = int(entry["value"])
        label = entry["value_classification"]

        if value > FEAR_GREED_BULLISH:
            score, sentiment = 1.0, "BULLISH"
        elif value < FEAR_GREED_BEARISH:
            score, sentiment = 0.0, "BEARISH"
        else:
            score, sentiment = 0.5, "NEUTRAL"

        return {"score": score, "sentiment": sentiment, "value": value, "label": label}

    except Exception as e:
        print(f"[FundamentalAgent] Fear & Greed fetch failed: {e}")
        return {"score": 0.5, "sentiment": "NEUTRAL", "value": 50, "label": "Unknown"}


# ---------------------------------------------------------------------------
# Layer 2 — News Sentiment (RSS)
# ---------------------------------------------------------------------------

def get_news_sentiment() -> dict:
    """Analyse recent crypto news headlines from RSS feeds.

    Iterates over ``RSS_FEEDS``, parses up to 10 entries per feed with
    ``feedparser``, and classifies each article by counting occurrences of
    words from ``BULLISH_KEYWORDS`` and ``BEARISH_KEYWORDS`` in the
    combined title + summary text:

        * bullish_hits > bearish_hits → article counted as bullish
        * bearish_hits > bullish_hits → article counted as bearish
        * tied                        → article counted as neutral

    Scoring:
        * score = bullish_count / total_articles
        * score > 0.55 → sentiment = "BULLISH"
        * score < 0.45 → sentiment = "BEARISH"
        * otherwise    → sentiment = "NEUTRAL"

    Returns:
        dict with keys:
            * ``score``          — float in [0.0, 1.0]
            * ``sentiment``      — ``"BULLISH"``, ``"BEARISH"``, or ``"NEUTRAL"``
            * ``bullish_count``  — articles classified as bullish
            * ``bearish_count``  — articles classified as bearish
            * ``neutral_count``  — articles classified as neutral
            * ``total_articles`` — total articles processed
            * ``sources_parsed`` — number of feeds successfully parsed

        Falls back to ``score=0.5, sentiment="NEUTRAL"`` with all counts
        at zero on any top-level exception.
    """
    try:
        bullish_count = 0
        bearish_count = 0
        neutral_count = 0
        sources_parsed = 0

        for feed_url in RSS_FEEDS:
            try:
                feed = feedparser.parse(feed_url)
                entries = feed.entries[:10]

                for entry in entries:
                    title = getattr(entry, "title", "") or ""
                    summary = getattr(entry, "summary", "") or ""
                    text = (title + " " + summary).lower()

                    # Strip HTML tags if present in summary
                    text = re.sub(r"<[^>]+>", " ", text)

                    bullish_hits = sum(1 for kw in BULLISH_KEYWORDS if kw in text)
                    bearish_hits = sum(1 for kw in BEARISH_KEYWORDS if kw in text)

                    if bullish_hits > bearish_hits:
                        bullish_count += 1
                    elif bearish_hits > bullish_hits:
                        bearish_count += 1
                    else:
                        neutral_count += 1

                sources_parsed += 1

            except Exception as feed_err:
                print(f"[FundamentalAgent] Skipping feed {feed_url}: {feed_err}")
                continue

        total = bullish_count + bearish_count + neutral_count
        score = round(bullish_count / total, 2) if total > 0 else 0.5

        if score > 0.55:
            sentiment = "BULLISH"
        elif score < 0.45:
            sentiment = "BEARISH"
        else:
            sentiment = "NEUTRAL"

        return {
            "score": score,
            "sentiment": sentiment,
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "neutral_count": neutral_count,
            "total_articles": total,
            "sources_parsed": sources_parsed,
        }

    except Exception as e:
        print(f"[FundamentalAgent] News sentiment failed: {e}")
        return {
            "score": 0.5,
            "sentiment": "NEUTRAL",
            "bullish_count": 0,
            "bearish_count": 0,
            "neutral_count": 0,
            "total_articles": 0,
            "sources_parsed": 0,
        }


# ---------------------------------------------------------------------------
# Layer 3 — Macro Sentiment (DXY + SPY)
# ---------------------------------------------------------------------------

def get_macro_sentiment() -> dict:
    """Assess macro conditions using DXY (USD strength) and SPY (risk appetite).

    Downloads the last 5 daily candles for both tickers via ``yfinance`` and
    compares the first close to the last close to determine the 5-day trend:

    DXY (US Dollar Index):
        * Weakening dollar (last < first) → bullish for crypto
        * Strengthening dollar            → bearish for crypto

    SPY (S&P 500 ETF):
        * Rising equities (last > first) → risk-on, bullish for crypto
        * Falling equities               → risk-off, bearish for crypto

    Score mapping:
        * Both bullish  → 1.0
        * SPY only      → 0.6
        * DXY only      → 0.4
        * Neither       → 0.0

    Sentiment thresholds:
        * score >= 0.6  → "BULLISH"
        * score <= 0.3  → "BEARISH"
        * otherwise     → "NEUTRAL"

    Returns:
        dict with keys:
            * ``score``          — float in {0.0, 0.4, 0.6, 1.0}
            * ``sentiment``      — ``"BULLISH"``, ``"BEARISH"``, or ``"NEUTRAL"``
            * ``dxy_trend``      — ``"WEAKENING"`` or ``"STRENGTHENING"``
            * ``spy_trend``      — ``"BULLISH"`` or ``"BEARISH"``
            * ``dxy_change_pct`` — 5-day percentage change of DXY
            * ``spy_change_pct`` — 5-day percentage change of SPY

        Falls back to ``score=0.5, sentiment="NEUTRAL"`` with empty trend
        strings and zero changes on any exception.
    """
    try:
        results = {}
        tickers = {
            "DXY": DXY_TICKER,
            "SPY": SPY_TICKER,
        }

        for name, ticker in tickers.items():
            try:
                data = yf.Ticker(ticker).history(period="5d", interval="1d")
                if data.empty or len(data) < 2:
                    if name == "SPY":
                        data = yf.Ticker("SPY").history(period="1mo", interval="1d")
                    if name == "DXY":
                        data = yf.Ticker("UUP").history(period="5d", interval="1d")

                if not data.empty and len(data) >= 2:
                    first = float(data["Close"].iloc[0])
                    last  = float(data["Close"].iloc[-1])
                    change_pct = round((last - first) / first * 100, 2)
                    results[name] = {"first": first, "last": last, "change_pct": change_pct}
                else:
                    results[name] = None
            except Exception:
                results[name] = None

        dxy = results.get("DXY")
        dxy_bullish = dxy is not None and dxy["change_pct"] < 0
        dxy_trend   = "WEAKENING" if dxy_bullish else "STRENGTHENING"
        dxy_change  = dxy["change_pct"] if dxy else 0.0

        spy = results.get("SPY")
        spy_bullish = spy is not None and spy["change_pct"] > 0
        spy_trend   = "BULLISH" if spy_bullish else "BEARISH"
        spy_change  = spy["change_pct"] if spy else 0.0

        if dxy_bullish and spy_bullish:
            score = 1.0
        elif spy_bullish:
            score = 0.6
        elif dxy_bullish:
            score = 0.4
        else:
            score = 0.0

        sentiment = "BULLISH" if score >= 0.6 else "BEARISH" if score <= 0.3 else "NEUTRAL"

        return {
            "score":           score,
            "sentiment":       sentiment,
            "dxy_trend":       dxy_trend,
            "spy_trend":       spy_trend,
            "dxy_change_pct":  dxy_change,
            "spy_change_pct":  spy_change,
        }

    except Exception as e:
        print(f"[FundamentalAgent] Macro sentiment failed: {e}")
        return {
            "score":           0.5,
            "sentiment":       "NEUTRAL",
            "dxy_trend":       "UNKNOWN",
            "spy_trend":       "UNKNOWN",
            "dxy_change_pct":  0.0,
            "spy_change_pct":  0.0,
        }


# ---------------------------------------------------------------------------
# Master aggregator
# ---------------------------------------------------------------------------

def analyze_market_bias() -> dict:
    """Aggregate all three fundamental layers into a single market bias.

    Calls :func:`get_fear_greed`, :func:`get_news_sentiment`, and
    :func:`get_macro_sentiment`, then combines their normalised scores using
    fixed weights that sum to 1.0:

        final_score = (
            fear_greed.score * 0.35 +
            news.score       * 0.30 +
            macro.score      * 0.35
        )

    Bias thresholds:
        * final_score >= 0.6 → ``"BULLISH"``
        * final_score <= 0.4 → ``"BEARISH"``
        * otherwise          → ``"NEUTRAL"``

    Returns:
        dict with keys:
            * ``market_bias`` — ``"BULLISH"``, ``"BEARISH"``, or ``"NEUTRAL"``
            * ``confidence``  — same as ``final_score`` (0.0–1.0)
            * ``final_score`` — weighted aggregate score rounded to 2 d.p.
            * ``layers``      — dict containing the raw result from each layer:
                  ``fear_greed``, ``news_sentiment``, ``macro``
    """
    fear_greed = get_fear_greed()
    news = get_news_sentiment()
    macro = get_macro_sentiment()

    final_score = round(
        fear_greed["score"] * 0.35
        + news["score"] * 0.30
        + macro["score"] * 0.35,
        2,
    )

    if final_score >= 0.6:
        bias = "BULLISH"
    elif final_score <= 0.4:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    return {
        "market_bias": bias,
        "confidence": final_score,
        "final_score": final_score,
        "layers": {
            "fear_greed": fear_greed,
            "news_sentiment": news,
            "macro": macro,
        },
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = analyze_market_bias()

    fg = result["layers"]["fear_greed"]
    nw = result["layers"]["news_sentiment"]
    mc = result["layers"]["macro"]

    # Sign helpers
    spy_sign = "+" if mc["spy_change_pct"] >= 0 else ""
    dxy_sign = "+" if mc["dxy_change_pct"] >= 0 else ""

    print("=" * 30)
    print("FUNDAMENTAL ANALYSIS")
    print("=" * 30)
    print(f"Market Bias  : {result['market_bias']}")
    print(f"Confidence   : {result['confidence']}")
    print(f"Final Score  : {result['final_score']}")
    print()
    print("--- Layer Breakdown ---")
    print(
        f"Fear & Greed : {fg['value']} ({fg['label']}) "
        f"→ {fg['sentiment']} [score: {fg['score']}]"
    )
    print(
        f"News (RSS)   : {nw['bullish_count']} bullish / "
        f"{nw['bearish_count']} bearish / {nw['neutral_count']} neutral "
        f"({nw['total_articles']} articles, {nw['sources_parsed']} sources) "
        f"→ {nw['sentiment']} [score: {nw['score']}]"
    )
    print(
        f"Macro        : DXY {mc['dxy_trend']} ({dxy_sign}{mc['dxy_change_pct']}%), "
        f"SPY {mc['spy_trend']} ({spy_sign}{mc['spy_change_pct']}%) "
        f"→ {mc['sentiment']} [score: {mc['score']}]"
    )
    print("=" * 30)
