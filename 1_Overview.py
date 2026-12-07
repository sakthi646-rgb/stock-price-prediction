"""Page 1: Overview Dashboard — Live Market Snapshot & Interactive Price Telemetry."""

from __future__ import annotations

import streamlit as st

from config import APP_TITLE, DEFAULT_INTERVAL, DEFAULT_PERIOD, DEFAULT_TICKER
from utils.charts import (
    create_high_low_chart,
    create_open_close_chart,
    create_overview_price_chart,
    create_volume_chart,
)
from utils.data_fetcher import (
    StockDataError,
    add_technical_indicators,
    compute_market_summary,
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

with st.spinner(f"Fetching market telemetry for {ticker}..."):
    try:
        raw_df = fetch_stock_data(ticker=ticker, period=period, interval=interval)
        company_info = fetch_company_info(ticker)
        df = add_technical_indicators(raw_df)
        summary = compute_market_summary(df)
    except StockDataError as exc:
        render_page_header(
            title=APP_TITLE,
            subtitle="Real-time market telemetry & RNN quantitative analytics",
            ticker=ticker,
            badge="MARKET FEED ERROR",
        )
        st.error(str(exc))
        st.info("Select another ticker in the sidebar or visit **Stock Market Explorer** to search valid symbols.")
        st.stop()

currency_sym = get_currency_symbol(company_info.get("currency"))

render_page_header(
    title=APP_TITLE,
    subtitle=(
        f"{company_info['name']} · {company_info['exchange']} · "
        f"Sector: {company_info['sector']} · Latest Session: {summary['latest_date']}"
    ),
    ticker=ticker,
    company_name=company_info["name"],
    badge="LIVE OVERVIEW TERMINAL",
)

# Top row: Core Quote Metrics
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card(
        label="Latest Stock Price",
        value=f"{currency_sym}{summary['latest_price']:,.2f}",
        delta=f"{summary['daily_change']:+.2f} ({summary['daily_pct_change']:+.2f}%)",
        delta_positive=summary["daily_change"] >= 0,
        subtext=f"As of {summary['latest_date']}",
    )
with c2:
    render_metric_card(
        label="Previous Closing Price",
        value=f"{currency_sym}{summary['previous_close']:,.2f}",
        delta=f"Open: {currency_sym}{summary['latest_open']:,.2f}",
        delta_positive=None,
        subtext=f"Ticker: {ticker}",
    )
with c3:
    render_metric_card(
        label="Period High / Low",
        value=f"{currency_sym}{summary['period_high']:,.2f}",
        delta=f"Low: {currency_sym}{summary['period_low']:,.2f}",
        delta_positive=None,
        subtext=f"Latest Day: {currency_sym}{summary['latest_low']:,.2f} – {currency_sym}{summary['latest_high']:,.2f}",
    )
with c4:
    vol_ratio = (
        summary["latest_volume"] / summary["avg_volume"]
        if summary["avg_volume"] > 0
        else 1.0
    )
    render_metric_card(
        label="Trading Volume",
        value=format_large_number(summary["latest_volume"]),
        delta=f"Avg: {format_large_number(summary['avg_volume'])} ({vol_ratio:.2f}x)",
        delta_positive=vol_ratio >= 1.0,
        subtext=f"Records loaded: {summary['total_records']:,}",
    )

# Secondary Fundamental & Technical Strip
s1, s2, s3, s4 = st.columns(4)
with s1:
    sma20_val = float(df["SMA_20"].iloc[-1])
    render_metric_card(
        label="SMA 20 (Short Trend)",
        value=f"{currency_sym}{sma20_val:,.2f}",
        delta="Above SMA 20" if summary["latest_price"] >= sma20_val else "Below SMA 20",
        delta_positive=summary["latest_price"] >= sma20_val,
    )
with s2:
    sma50_val = float(df["SMA_50"].iloc[-1])
    render_metric_card(
        label="SMA 50 (Medium Trend)",
        value=f"{currency_sym}{sma50_val:,.2f}",
        delta="Bullish Cross" if sma20_val >= sma50_val else "Bearish Cross",
        delta_positive=sma20_val >= sma50_val,
    )
with s3:
    mcap = company_info.get("market_cap")
    render_metric_card(
        label="Market Capitalization",
        value=format_large_number(mcap),
        subtext=f"Industry: {company_info.get('industry', 'N/A')}",
    )
with s4:
    pe = company_info.get("pe_ratio")
    render_metric_card(
        label="Trailing P/E Ratio",
        value=f"{pe:.2f}" if isinstance(pe, (int, float)) else "N/A",
        subtext=f"Currency: {company_info.get('currency', 'USD')}",
    )

# Main Historical Stock Price + Moving Averages Chart
st.markdown('<div class="section-heading">Historical Price Trajectory &amp; Moving Averages (SMA 20 / SMA 50)</div>', unsafe_allow_html=True)
st.plotly_chart(
    create_overview_price_chart(df, ticker=ticker, currency_symbol=currency_sym),
    use_container_width=True,
)

# Open vs Close and High vs Low side-by-side
col_left, col_right = st.columns(2)
with col_left:
    st.plotly_chart(
        create_open_close_chart(df, ticker=ticker, currency_symbol=currency_sym),
        use_container_width=True,
    )
with col_right:
    st.plotly_chart(
        create_high_low_chart(df, ticker=ticker, currency_symbol=currency_sym),
        use_container_width=True,
    )

# Trading Volume Chart
st.plotly_chart(
    create_volume_chart(df, ticker=ticker),
    use_container_width=True,
)
