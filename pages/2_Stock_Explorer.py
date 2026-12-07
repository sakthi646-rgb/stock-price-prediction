"""Page 2: Stock Market Explorer — Ticker Search, Exchange Selection & CSV Export."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from config import EXCHANGES, INTERVAL_OPTIONS, PERIOD_OPTIONS, POPULAR_STOCKS
from utils.charts import create_overview_price_chart
from utils.data_fetcher import (
    StockDataError,
    add_technical_indicators,
    compute_market_summary,
    fetch_company_info,
    fetch_stock_data,
    format_large_number,
    get_currency_symbol,
    normalize_ticker,
    search_tickers,
)
from utils.ui import init_session_state, render_metric_card, render_page_header

init_session_state()

render_page_header(
    title="Stock Market Explorer",
    subtitle="Discover global equities, choose exchange & sampling intervals, inspect live data, and export CSV",
    ticker=st.session_state.get("selected_ticker"),
    badge="MARKET DISCOVERY",
)

# Search & Selection Console
st.markdown('<div class="section-heading">Symbol Lookup &amp; Exchange Configuration</div>', unsafe_allow_html=True)

search_col, exch_col, popular_col = st.columns([1.4, 1.0, 1.2])

with search_col:
    query_input = st.text_input(
        "Enter Company Name or Stock Ticker",
        value="",
        placeholder="Type e.g. Nvidia, Reliance, AAPL, MSFT...",
        help="Search by company name or enter a ticker directly.",
    )

with exch_col:
    selected_exchange = st.selectbox(
        "Stock Exchange",
        options=list(EXCHANGES.keys()),
        index=0,
        help="Automatically appends Yahoo Finance exchange suffixes (e.g., .NS, .L) when no suffix is present.",
    )
    exchange_suffix = EXCHANGES[selected_exchange]

with popular_col:
    popular_choice = st.selectbox(
        "Popular Stock Options",
        options=list(POPULAR_STOCKS.keys()),
        index=0,
    )

# Dynamic company/ticker search suggestions
if query_input.strip():
    matches = search_tickers(query_input.strip(), max_results=6)
    if matches:
        st.caption("Matching Instruments (click to load):")
        btn_cols = st.columns(min(len(matches), 3))
        for idx, item in enumerate(matches[:6]):
            with btn_cols[idx % 3]:
                label = f"{item['symbol']} · {item['name'][:26]}"
                if st.button(label, key=f"explorer_match_{idx}_{item['symbol']}", use_container_width=True):
                    st.session_state["selected_ticker"] = item["symbol"]
                    st.rerun()

# Direct symbol + range controls
c_sym, c_range_mode, c_interval, c_apply = st.columns([1.1, 1.1, 1.0, 0.9])

with c_sym:
    default_box = query_input.strip().upper() if query_input.strip() else st.session_state["selected_ticker"]
    raw_symbol = st.text_input(
        "Target Ticker Symbol",
        value=default_box,
        help="Confirm or customize the exact ticker symbol.",
    )
    resolved_ticker = normalize_ticker(raw_symbol, exchange_suffix)

with c_range_mode:
    range_mode = st.radio(
        "Range Mode",
        options=["Preset Period", "Custom Dates"],
        horizontal=True,
    )

with c_interval:
    interval_label = st.selectbox(
        "Data Interval",
        options=list(INTERVAL_OPTIONS.keys()),
        index=0,
    )
    chosen_interval = INTERVAL_OPTIONS[interval_label]

with c_apply:
    st.write("")
    st.write("")
    use_popular_btn = st.button(
        f"Load {POPULAR_STOCKS[popular_choice]}",
        use_container_width=True,
    )
    if use_popular_btn:
        resolved_ticker = POPULAR_STOCKS[popular_choice]
        st.session_state["selected_ticker"] = resolved_ticker

start_str: str | None = None
end_str: str | None = None
chosen_period = st.session_state.get("selected_period", "2y")

if range_mode == "Preset Period":
    period_label = st.selectbox(
        "Historical Data Range",
        options=list(PERIOD_OPTIONS.keys()),
        index=3,
    )
    chosen_period = PERIOD_OPTIONS[period_label]
else:
    d1, d2 = st.columns(2)
    with d1:
        start_dt = st.date_input("Start Date", value=date.today() - timedelta(days=730))
    with d2:
        end_dt = st.date_input("End Date", value=date.today())
    if start_dt >= end_dt:
        st.warning("Start Date must be earlier than End Date.")
        st.stop()
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

# Activate globally button
if st.button("Set as Active Workspace Stock", type="primary"):
    if resolved_ticker:
        st.session_state["selected_ticker"] = resolved_ticker
        st.session_state["selected_period"] = chosen_period
        st.session_state["selected_interval"] = chosen_interval
        st.success(f"Active workspace market updated to **{resolved_ticker}**.")
    else:
        st.warning("Please provide a valid ticker symbol.")

# Fetch and display live market data
if not resolved_ticker:
    st.info("Enter a valid ticker symbol or choose from the popular options above.")
    st.stop()

with st.spinner(f"Retrieving Yahoo Finance data for {resolved_ticker}..."):
    try:
        df = fetch_stock_data(
            ticker=resolved_ticker,
            period=chosen_period,
            interval=chosen_interval,
            start_date=start_str,
            end_date=end_str,
        )
        info = fetch_company_info(resolved_ticker)
        df_ind = add_technical_indicators(df)
        summary = compute_market_summary(df_ind)
    except StockDataError as exc:
        st.error(str(exc))
        st.stop()

curr = get_currency_symbol(info.get("currency"))

m1, m2, m3, m4 = st.columns(4)
with m1:
    render_metric_card(
        "Company",
        info["name"][:24],
        delta=f"{resolved_ticker} ({info['exchange']})",
        delta_positive=None,
    )
with m2:
    render_metric_card(
        "Latest Close",
        f"{curr}{summary['latest_price']:,.2f}",
        delta=f"{summary['daily_change']:+.2f} ({summary['daily_pct_change']:+.2f}%)",
        delta_positive=summary["daily_change"] >= 0,
    )
with m3:
    render_metric_card(
        "Range High / Low",
        f"{curr}{summary['period_high']:,.2f}",
        delta=f"Low: {curr}{summary['period_low']:,.2f}",
        delta_positive=None,
    )
with m4:
    render_metric_card(
        "Records & Volume",
        f"{summary['total_records']:,} rows",
        subtext=f"Latest Vol: {format_large_number(summary['latest_volume'])}",
    )

st.plotly_chart(
    create_overview_price_chart(df_ind, ticker=resolved_ticker, currency_symbol=curr),
    use_container_width=True,
)

# Data preview & CSV download
dl_col, info_col = st.columns([1, 2])
with dl_col:
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {resolved_ticker} Historical CSV",
        data=csv_bytes,
        file_name=f"{resolved_ticker}_{chosen_interval}_historical.csv",
        mime="text/csv",
        use_container_width=True,
    )
with info_col:
    if info.get("summary"):
        with st.expander("Company Profile & Business Summary"):
            st.write(info["summary"])

st.dataframe(
    df.sort_values("Date", ascending=False).head(100),
    use_container_width=True,
    hide_index=True,
)
