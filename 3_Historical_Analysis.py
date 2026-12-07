"""Page 3: Historical Stock Analysis — OHLCV Table, Candlestick, Volume & Moving Averages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import DEFAULT_INTERVAL, DEFAULT_PERIOD, DEFAULT_TICKER
from utils.charts import (
    create_candlestick_chart,
    create_moving_average_chart,
    create_overview_price_chart,
    create_volume_chart,
)
from utils.data_fetcher import (
    StockDataError,
    add_technical_indicators,
    fetch_company_info,
    fetch_stock_data,
    format_large_number,
    get_currency_symbol,
)
from utils.ui import init_session_state, render_metric_card, render_page_header

init_session_state()

ticker = st.session_state.get("selected_ticker", DEFAULT_TICKER)
period = st.session_state.get("selected_period", DEFAULT_PERIOD)
interval = st.session_state.get("selected_interval", DEFAULT_INTERVAL)

with st.spinner(f"Loading historical OHLCV records for {ticker}..."):
    try:
        raw_df = fetch_stock_data(ticker=ticker, period=period, interval=interval)
        info = fetch_company_info(ticker)
        full_df = add_technical_indicators(raw_df)
    except StockDataError as exc:
        render_page_header(
            title="Historical Stock Analysis",
            subtitle="Interactive OHLCV inspection, candlestick charting, and technical moving averages",
            ticker=ticker,
            badge="HISTORICAL ANALYTICS",
        )
        st.error(str(exc))
        st.stop()

curr = get_currency_symbol(info.get("currency"))

render_page_header(
    title="Historical Stock Analysis",
    subtitle=f"Granular OHLCV, Adjusted Close, Volume & Moving Average diagnostics for {info['name']}",
    ticker=ticker,
    company_name=info["name"],
    badge="OHLCV DIAGNOSTICS",
)

# Date-range filtering
min_date = full_df["Date"].min().date()
max_date = full_df["Date"].max().date()

f1, f2, f3 = st.columns([1, 1, 1.2])
with f1:
    filter_start = st.date_input("Filter Start Date", value=min_date, min_value=min_date, max_value=max_date)
with f2:
    filter_end = st.date_input("Filter End Date", value=max_date, min_value=min_date, max_value=max_date)
with f3:
    show_sma_overlay = st.checkbox("Overlay SMA 20 & SMA 50 on Candlestick", value=True)

if filter_start > filter_end:
    st.warning("Filter Start Date cannot exceed End Date.")
    st.stop()

mask = (full_df["Date"].dt.date >= filter_start) & (full_df["Date"].dt.date <= filter_end)
df = full_df.loc[mask].reset_index(drop=True)

if df.empty:
    st.warning("No records exist within the chosen date filter.")
    st.stop()

# Filtered statistical summary cards
period_return = (
    ((df["Close"].iloc[-1] - df["Close"].iloc[0]) / df["Close"].iloc[0]) * 100.0
    if df["Close"].iloc[0] > 0
    else 0.0
)
volatility = float(df["Daily_Return_Pct"].std()) if df["Daily_Return_Pct"].notna().any() else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card(
        "Filtered Return",
        f"{period_return:+.2f}%",
        delta=f"{curr}{df['Close'].iloc[0]:,.2f} → {curr}{df['Close'].iloc[-1]:,.2f}",
        delta_positive=period_return >= 0,
    )
with k2:
    render_metric_card(
        "Mean Closing Price",
        f"{curr}{df['Close'].mean():,.2f}",
        subtext=f"Median: {curr}{df['Close'].median():,.2f}",
    )
with k3:
    render_metric_card(
        "Daily Volatility (Std)",
        f"{volatility:.2f}%",
        subtext=f"Window: {len(df):,} periods",
    )
with k4:
    render_metric_card(
        "Cumulative Volume",
        format_large_number(df["Volume"].sum()),
        subtext=f"Peak Day: {format_large_number(df['Volume'].max())}",
    )

# Interactive Plotly Charts organized cleanly
tab_candle, tab_close, tab_vol, tab_ma = st.tabs(
    ["Candlestick Chart", "Closing Price Line", "Volume Analysis", "Moving Averages"]
)

with tab_candle:
    st.plotly_chart(
        create_candlestick_chart(df, ticker=ticker, currency_symbol=curr, show_sma=show_sma_overlay),
        use_container_width=True,
    )

with tab_close:
    st.plotly_chart(
        create_overview_price_chart(df, ticker=ticker, currency_symbol=curr),
        use_container_width=True,
    )

with tab_vol:
    st.plotly_chart(
        create_volume_chart(df, ticker=ticker),
        use_container_width=True,
    )

with tab_ma:
    st.plotly_chart(
        create_moving_average_chart(df, ticker=ticker, currency_symbol=curr),
        use_container_width=True,
    )

# Historical OHLCV Data Table + CSV Export
st.markdown('<div class="section-heading">Historical OHLCV &amp; Adjusted Close Ledger</div>', unsafe_allow_html=True)

display_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
table_df = df[display_cols].copy()
table_df["Date"] = pd.to_datetime(table_df["Date"]).dt.strftime("%Y-%m-%d")

dl_col, _ = st.columns([1, 2.5])
with dl_col:
    st.download_button(
        label="Export Filtered Historical CSV",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_{filter_start}_{filter_end}_historical.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.dataframe(
    table_df.sort_values("Date", ascending=False),
    use_container_width=True,
    hide_index=True,
)
