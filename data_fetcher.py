"""Market data retrieval, ticker search, and summary computation via Yahoo Finance."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from config import DEFAULT_INTERVAL, DEFAULT_PERIOD, POPULAR_STOCKS


class StockDataError(Exception):
    """Raised when market data cannot be fetched or validated."""


CURRENCY_SYMBOLS = {
    "USD": "$",
    "INR": "₹",
    "GBP": "£",
    "GBp": "p",
    "EUR": "€",
    "JPY": "¥",
    "CAD": "C$",
    "HKD": "HK$",
}


def get_currency_symbol(currency_code: str | None) -> str:
    """Return a display currency symbol for an ISO currency code."""
    if not currency_code:
        return "$"
    return CURRENCY_SYMBOLS.get(currency_code, f"{currency_code} ")


def normalize_ticker(raw_symbol: str, exchange_suffix: str = "") -> str:
    """Normalize a user-entered ticker symbol and optionally append an exchange suffix."""
    cleaned = (raw_symbol or "").strip().upper()
    if not cleaned:
        return ""
    if exchange_suffix and "." not in cleaned and not cleaned.startswith("^"):
        cleaned = f"{cleaned}{exchange_suffix}"
    return cleaned


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns produced by newer versions of yfinance."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    return df


@st.cache_data(ttl=900, show_spinner=False)
def fetch_stock_data(
    ticker: str,
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch historical OHLCV + Adj Close market data from Yahoo Finance.

    Uses caching (15 min TTL) to remain responsive and polite to Yahoo Finance API.
    """
    symbol = (ticker or "").strip().upper()
    if not symbol:
        raise StockDataError("Please enter a valid stock ticker symbol.")

    try:
        download_kwargs: dict[str, Any] = {
            "tickers": symbol,
            "interval": interval,
            "auto_adjust": False,
            "progress": False,
            "threads": False,
        }
        if start_date and end_date:
            download_kwargs["start"] = start_date
            download_kwargs["end"] = end_date
        else:
            download_kwargs["period"] = period

        df = yf.download(**download_kwargs)
    except Exception as exc:
        raise StockDataError(
            f"Network or Yahoo Finance API error while fetching '{symbol}': {exc}"
        ) from exc

    if df is None or df.empty:
        raise StockDataError(
            f"No historical market data found for '{symbol}'. "
            "Verify the ticker symbol, exchange suffix, or selected date range."
        )

    df = _flatten_yf_columns(df).copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    df = df.reset_index()

    expected_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in expected_cols:
        if col not in df.columns:
            if col == "Adj Close" and "Close" in df.columns:
                df["Adj Close"] = df["Close"]
            else:
                df[col] = np.nan

    # Sort chronologically and coerce numeric columns
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)
    for col in expected_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where all price columns are missing
    df = df.dropna(subset=["Close"]).reset_index(drop=True)
    if df.empty:
        raise StockDataError(
            f"Retrieved dataset for '{symbol}' contains no valid closing price records."
        )

    return df[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_company_info(ticker: str) -> dict[str, Any]:
    """Fetch company profile and quote metadata with safe fallbacks."""
    symbol = (ticker or "").strip().upper()
    fallback = {
        "symbol": symbol,
        "name": symbol,
        "exchange": "Market",
        "currency": "USD",
        "sector": "N/A",
        "industry": "N/A",
        "market_cap": None,
        "pe_ratio": None,
        "fifty_two_week_high": None,
        "fifty_two_week_low": None,
        "summary": "",
    }
    if not symbol:
        return fallback

    try:
        ticker_obj = yf.Ticker(symbol)
        info = ticker_obj.info or {}
        name = (
            info.get("longName")
            or info.get("shortName")
            or info.get("displayName")
            or symbol
        )
        return {
            "symbol": symbol,
            "name": name,
            "exchange": info.get("fullExchangeName") or info.get("exchange") or "Market",
            "currency": info.get("currency") or "USD",
            "sector": info.get("sector") or "N/A",
            "industry": info.get("industry") or "N/A",
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            "summary": info.get("longBusinessSummary") or "",
        }
    except Exception:
        return fallback


@st.cache_data(ttl=900, show_spinner=False)
def search_tickers(query: str, max_results: int = 8) -> list[dict[str, str]]:
    """Search for matching stock tickers by company name or symbol."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    results: list[dict[str, str]] = []
    seen: set[str] = set()

    # Check curated catalog first for instant matching
    q_lower = cleaned.lower()
    for label, sym in POPULAR_STOCKS.items():
        if q_lower in label.lower() or q_lower in sym.lower():
            results.append(
                {
                    "symbol": sym,
                    "name": label.split(" (")[0],
                    "exchange": "Curated",
                    "type": "EQUITY",
                }
            )
            seen.add(sym)

    # Query Yahoo Finance Search API when available
    try:
        search_obj = yf.Search(cleaned, max_results=max_results)
        quotes = getattr(search_obj, "quotes", []) or []
        for q in quotes:
            sym = q.get("symbol")
            if not sym or sym in seen:
                continue
            results.append(
                {
                    "symbol": sym,
                    "name": q.get("longname") or q.get("shortname") or sym,
                    "exchange": q.get("exchDisp") or q.get("exchange") or "",
                    "type": q.get("quoteType") or "",
                }
            )
            seen.add(sym)
    except Exception:
        pass

    return results[:max_results]


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the price DataFrame enriched with SMA20, SMA50, and EMA20."""
    enriched = df.copy()
    enriched["SMA_20"] = enriched["Close"].rolling(window=20, min_periods=1).mean()
    enriched["SMA_50"] = enriched["Close"].rolling(window=50, min_periods=1).mean()
    enriched["SMA_200"] = enriched["Close"].rolling(window=200, min_periods=1).mean()
    enriched["EMA_20"] = enriched["Close"].ewm(span=20, adjust=False).mean()
    enriched["Daily_Return_Pct"] = enriched["Close"].pct_change() * 100.0
    return enriched


def compute_market_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Extract current price, previous close, daily change, range extremes, and volume."""
    if df.empty:
        raise StockDataError("Cannot summarize an empty market dataset.")

    latest = df.iloc[-1]
    prev_close = float(df.iloc[-2]["Close"]) if len(df) >= 2 else float(latest["Open"])
    latest_close = float(latest["Close"])
    daily_change = latest_close - prev_close
    daily_pct = (daily_change / prev_close * 100.0) if prev_close != 0 else 0.0

    latest_date = latest["Date"]
    if isinstance(latest_date, (datetime, date, pd.Timestamp)):
        latest_date_str = pd.Timestamp(latest_date).strftime("%Y-%m-%d")
    else:
        latest_date_str = str(latest_date)

    return {
        "latest_date": latest_date_str,
        "latest_price": latest_close,
        "previous_close": prev_close,
        "daily_change": daily_change,
        "daily_pct_change": daily_pct,
        "latest_open": float(latest["Open"]) if pd.notna(latest["Open"]) else latest_close,
        "latest_high": float(latest["High"]) if pd.notna(latest["High"]) else latest_close,
        "latest_low": float(latest["Low"]) if pd.notna(latest["Low"]) else latest_close,
        "period_high": float(df["High"].max()),
        "period_low": float(df["Low"].min()),
        "latest_volume": int(latest["Volume"]) if pd.notna(latest["Volume"]) else 0,
        "avg_volume": int(df["Volume"].dropna().mean()) if df["Volume"].notna().any() else 0,
        "total_records": len(df),
    }


def format_large_number(value: float | int | None) -> str:
    """Format large financial figures (volume, market cap) cleanly."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    num = float(value)
    abs_num = abs(num)
    if abs_num >= 1_000_000_000_000:
        return f"{num / 1_000_000_000_000:.2f}T"
    if abs_num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    if abs_num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    if abs_num >= 1_000:
        return f"{num / 1_000:.2f}K"
    return f"{num:,.0f}"
