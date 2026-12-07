"""Shared session state, custom CSS injection, and premium glassmorphism UI components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    DEFAULT_TICKER,
    INTERVAL_OPTIONS,
    PERIOD_OPTIONS,
    POPULAR_STOCKS,
    STYLE_PATH,
)


def inject_custom_css() -> None:
    """Load and inject assets/style.css into the Streamlit application."""
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize shared workspace keys across all multipage views."""
    defaults: dict[str, Any] = {
        "selected_ticker": DEFAULT_TICKER,
        "selected_period": DEFAULT_PERIOD,
        "selected_interval": DEFAULT_INTERVAL,
        "custom_start": None,
        "custom_end": None,
        "trained_bundle": None,
        "comparison_bundle": None,
        "forecast_df": None,
        "forecast_ticker": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar_controls() -> None:
    """Render shared quick-switch market selector and model status badge in the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-badge">QUANT TERMINAL</div>
                <div class="sidebar-brand-title">RNN Market Alpha</div>
                <div class="sidebar-brand-sub">Deep Sequence Forecasting</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">ACTIVE MARKET</div>', unsafe_allow_html=True)

        popular_values = list(POPULAR_STOCKS.values())
        popular_labels = list(POPULAR_STOCKS.keys())
        current_ticker = st.session_state.get("selected_ticker", DEFAULT_TICKER)

        default_idx = (
            popular_values.index(current_ticker)
            if current_ticker in popular_values
            else 0
        )

        chosen_label = st.selectbox(
            "Quick Preset",
            options=popular_labels,
            index=default_idx,
            key="sidebar_preset_select",
        )
        preset_ticker = POPULAR_STOCKS[chosen_label]

        col_a, col_b = st.columns([2, 1])
        with col_a:
            manual_ticker = st.text_input(
                "Ticker",
                value=current_ticker,
                placeholder="e.g. AAPL, TSLA, TCS.NS",
                label_visibility="collapsed",
                key="sidebar_manual_ticker",
            ).strip().upper()
        with col_b:
            if st.button("Apply", use_container_width=True, key="sidebar_apply_btn"):
                target = manual_ticker or preset_ticker
                if target != current_ticker:
                    st.session_state["selected_ticker"] = target
                    st.rerun()

        if preset_ticker != current_ticker and manual_ticker == current_ticker:
            # User changed the preset dropdown directly
            st.session_state["selected_ticker"] = preset_ticker
            st.rerun()

        # Global period and interval selectors
        period_labels = list(PERIOD_OPTIONS.keys())
        period_values = list(PERIOD_OPTIONS.values())
        cur_period = st.session_state.get("selected_period", DEFAULT_PERIOD)
        p_idx = period_values.index(cur_period) if cur_period in period_values else 3
        new_period_label = st.selectbox(
            "History Window",
            options=period_labels,
            index=p_idx,
            key="sidebar_period_select",
        )
        st.session_state["selected_period"] = PERIOD_OPTIONS[new_period_label]

        interval_labels = list(INTERVAL_OPTIONS.keys())
        interval_values = list(INTERVAL_OPTIONS.values())
        cur_interval = st.session_state.get("selected_interval", DEFAULT_INTERVAL)
        i_idx = interval_values.index(cur_interval) if cur_interval in interval_values else 0
        new_interval_label = st.selectbox(
            "Sampling Interval",
            options=interval_labels,
            index=i_idx,
            key="sidebar_interval_select",
        )
        st.session_state["selected_interval"] = INTERVAL_OPTIONS[new_interval_label]

        # Session RNN model status indicator
        bundle = st.session_state.get("trained_bundle")
        if bundle:
            badge_text = f"MODEL READY · {bundle.get('ticker', '')} ({bundle.get('model_type', 'SimpleRNN')})"
            badge_cls = "status-pill status-ready"
        else:
            badge_text = "DISK / ON-DEMAND MODEL"
            badge_cls = "status-pill status-idle"

        st.markdown(
            f'<div class="{badge_cls}">● {html.escape(badge_text)}</div>',
            unsafe_allow_html=True,
        )


def render_page_header(
    title: str = APP_TITLE,
    subtitle: str = APP_SUBTITLE,
    ticker: str | None = None,
    company_name: str | None = None,
    badge: str | None = None,
) -> None:
    """Render a sleek terminal-style page header banner."""
    ticker_html = ""
    if ticker:
        safe_ticker = html.escape(ticker)
        safe_company = html.escape(company_name or ticker)
        ticker_html = (
            f'<div class="header-ticker-pill">'
            f'<span class="ticker-symbol">{safe_ticker}</span>'
            f'<span class="ticker-sep">|</span>'
            f'<span class="ticker-company">{safe_company}</span>'
            f"</div>"
        )

    badge_html = (
        f'<span class="terminal-badge">{html.escape(badge)}</span>' if badge else ""
    )

    st.markdown(
        f"""
        <div class="terminal-header">
            <div class="terminal-header-top">
                {badge_html}
                {ticker_html}
            </div>
            <h1 class="terminal-title">{html.escape(title)}</h1>
            <p class="terminal-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    delta: str | None = None,
    delta_positive: bool | None = None,
    subtext: str | None = None,
) -> None:
    """Render a single glassmorphism financial metric card."""
    delta_html = ""
    if delta:
        if delta_positive is True:
            cls = "metric-delta delta-pos"
            arrow = "▲ "
        elif delta_positive is False:
            cls = "metric-delta delta-neg"
            arrow = "▼ "
        else:
            cls = "metric-delta delta-neutral"
            arrow = ""
        delta_html = f'<div class="{cls}">{arrow}{html.escape(delta)}</div>'

    sub_html = (
        f'<div class="metric-subtext">{html.escape(subtext)}</div>' if subtext else ""
    )

    st.markdown(
        f"""
        <div class="glass-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            {delta_html}
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner() -> None:
    """Display a prominent analytical disclaimer for financial forecasts."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Market Risk &amp; Modeling Notice:</strong> Predictions are generated by a
            Recurrent Neural Network using recursive historical sequence forecasting. They reflect
            learned temporal patterns, not guaranteed future stock prices, and do not constitute
            financial or investment advice.
        </div>
        """,
        unsafe_allow_html=True,
    )
