"""Page 7: About Project — Deep Learning Architecture, Data Ethics & Deployment Guide."""

from __future__ import annotations

import streamlit as st

from config import APP_TITLE
from utils.ui import init_session_state, render_disclaimer_banner, render_metric_card, render_page_header

init_session_state()

render_page_header(
    title=f"About · {APP_TITLE}",
    subtitle="System architecture, leak-free RNN preprocessing, recursive forecasting methodology, and Streamlit Cloud deployment",
    ticker=st.session_state.get("selected_ticker"),
    badge="ARCHITECTURE & DOCS",
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card("Core Architecture", "SimpleRNN", subtext="Optional LSTM comparison")
with c2:
    render_metric_card("Sequence Window", "60 Days", subtext="Configurable 15–90d lookback")
with c3:
    render_metric_card("Data Provider", "Yahoo Finance", subtext="Live OHLCV + Adj Close")
with c4:
    render_metric_card("Framework", "TF / Keras", subtext="Streamlit Community Cloud ready")

col_a, col_b = st.columns(2)

with col_a:
    st.markdown(
        """
        <div class="section-panel">
            <h3 style="margin-top:0;color:#F8FAFC;">1. Recurrent Neural Network Design</h3>
            <p style="color:#94A3B8;font-size:0.92rem;line-height:1.6;">
                Unlike feedforward networks that treat each observation independently, a
                <strong>Recurrent Neural Network (SimpleRNN)</strong> maintains a hidden state vector
                updated step-by-step across a 60-day sliding window of historical closing prices.
            </p>
            <ul style="color:#CBD5E1;font-size:0.9rem;line-height:1.65;">
                <li><strong>Input Layer:</strong> 3D tensor shaped <code>(samples, lookback, 1)</code></li>
                <li><strong>Recurrent Layer:</strong> Keras <code>SimpleRNN</code> (with optional <code>LSTM</code> benchmark)</li>
                <li><strong>Regularization:</strong> <code>Dropout</code> layer to curb sequence overfitting</li>
                <li><strong>Projection Head:</strong> <code>Dense(32, relu)</code> → <code>Dense(1, linear)</code></li>
                <li><strong>Optimization:</strong> Adam optimizer minimizing Mean Squared Error (MSE)</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_b:
    st.markdown(
        """
        <div class="section-panel">
            <h3 style="margin-top:0;color:#F8FAFC;">2. Anti-Leakage Pipeline &amp; Recursive Forecasting</h3>
            <p style="color:#94A3B8;font-size:0.92rem;line-height:1.6;">
                Financial time series require strict chronological integrity to avoid illusory accuracy:
            </p>
            <ul style="color:#CBD5E1;font-size:0.9rem;line-height:1.65;">
                <li><strong>Chronological Split:</strong> Oldest 80% used for training; newest 20% held out for testing.</li>
                <li><strong>Train-Only Scaling:</strong> <code>MinMaxScaler</code> is fitted exclusively on training rows.</li>
                <li><strong>Recursive Forecasting:</strong> Future days are predicted sequentially by feeding each newly predicted price back into the rolling 60-day input window—never peeking at future prices.</li>
                <li><strong>Zero-Safe Metrics:</strong> Evaluates MAE, MSE, RMSE, R², MAPE, and directional accuracy.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="section-panel">
        <h3 style="margin-top:0;color:#F8FAFC;">3. Technology Stack &amp; Project Modules</h3>
        <p style="color:#94A3B8;font-size:0.92rem;line-height:1.6;">
            Built with Python 3.10+, Streamlit, TensorFlow/Keras, Scikit-learn, NumPy, Pandas,
            Plotly, Matplotlib, python-dateutil, and yfinance.
        </p>
        <ul style="color:#CBD5E1;font-size:0.88rem;line-height:1.65;">
            <li><code>utils/data_fetcher.py</code> — Cached Yahoo Finance market retrieval, symbol search, and technical indicators.</li>
            <li><code>utils/preprocessing.py</code> — Missing-value imputation, leak-free MinMax scaling, and 3D tensor shaping.</li>
            <li><code>utils/rnn_model.py</code> — SimpleRNN/LSTM Keras builder, live progress callbacks, and cached model loading.</li>
            <li><code>utils/prediction.py</code> — Test-set inference and recursive multi-step future forecasting.</li>
            <li><code>utils/evaluation.py</code> — Regression metrics, residual diagnostics, and CSV/Markdown report generation.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

render_disclaimer_banner()
