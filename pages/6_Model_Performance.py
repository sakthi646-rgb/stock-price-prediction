"""Page 6: Model Performance — Regression Metrics, Loss Curves, Error Analysis & Reports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import DEFAULT_INTERVAL, DEFAULT_LOOKBACK, DEFAULT_PERIOD, DEFAULT_TICKER, DEFAULT_TRAIN_SPLIT
from utils.charts import (
    create_actual_vs_predicted_chart,
    create_loss_curve_chart,
    create_matplotlib_residual_figure,
)
from utils.data_fetcher import StockDataError, fetch_stock_data
from utils.evaluation import (
    build_error_dataframe,
    build_performance_report_csv,
    build_performance_report_markdown,
    compute_regression_metrics,
)
from utils.prediction import predict_historical_test
from utils.preprocessing import prepare_rnn_data
from utils.rnn_model import load_trained_artifacts
from utils.ui import init_session_state, render_metric_card, render_page_header

init_session_state()

bundle = st.session_state.get("trained_bundle")
comp_bundle = st.session_state.get("comparison_bundle")

# Auto-hydrate from saved disk artifacts if session has not trained a model yet
if bundle is None:
    loaded = load_trained_artifacts()
    if loaded is not None:
        disk_model, disk_scaler, disk_meta = loaded
        disk_ticker = disk_meta.get("ticker", DEFAULT_TICKER)
        disk_lookback = int(disk_meta.get("lookback", DEFAULT_LOOKBACK))
        if disk_scaler is not None:
            try:
                disk_df = fetch_stock_data(
                    ticker=disk_ticker,
                    period=st.session_state.get("selected_period", DEFAULT_PERIOD),
                    interval=st.session_state.get("selected_interval", DEFAULT_INTERVAL),
                )
                ds = prepare_rnn_data(disk_df, lookback=disk_lookback, train_split=DEFAULT_TRAIN_SPLIT)
                y_t, y_p = predict_historical_test(disk_model, ds.X_test, ds.y_test, disk_scaler)
                bundle = {
                    "ticker": disk_ticker,
                    "company_name": disk_meta.get("company_name", disk_ticker),
                    "currency_symbol": disk_meta.get("currency_symbol", "$"),
                    "model_type": disk_meta.get("model_type", "SimpleRNN"),
                    "model": disk_model,
                    "scaler": disk_scaler,
                    "dataset": ds,
                    "history": disk_meta.get("history", {}),
                    "y_true_test": y_t,
                    "y_pred_test": y_p,
                    "metrics": compute_regression_metrics(y_t, y_p),
                    "hyperparams": disk_meta.get("hyperparams", {"Lookback Window": disk_lookback}),
                }
                st.session_state["trained_bundle"] = bundle
            except (StockDataError, ValueError):
                bundle = None

render_page_header(
    title="Model Performance & Diagnostics",
    subtitle="Quantitative backtest accuracy, loss convergence, residual error analysis, and downloadable reports",
    ticker=bundle.get("ticker") if bundle else st.session_state.get("selected_ticker"),
    company_name=bundle.get("company_name") if bundle else None,
    badge="EVALUATION SUITE",
)

if not bundle:
    st.info(
        "No trained model is active in this session yet. Visit **RNN Model Training** or "
        "**Stock Price Prediction** to train or load a model and populate full diagnostics."
    )
    st.stop()

ticker = bundle["ticker"]
curr = bundle.get("currency_symbol", "$")
metrics = bundle["metrics"]
history = bundle.get("history") or {}
model_type = bundle.get("model_type", "SimpleRNN")

# Performance Metric Cards (MAE, MSE, RMSE, R², MAPE)
st.markdown('<div class="section-heading">Held-Out Test Set Regression Metrics (20% Split)</div>', unsafe_allow_html=True)

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    render_metric_card(
        "MAE",
        f"{curr}{metrics['MAE']:,.4f}",
        subtext="Mean Absolute Error",
    )
with m2:
    render_metric_card(
        "MSE",
        f"{metrics['MSE']:,.4f}",
        subtext="Mean Squared Error",
    )
with m3:
    render_metric_card(
        "RMSE",
        f"{curr}{metrics['RMSE']:,.4f}",
        subtext="Root Mean Squared Error",
    )
with m4:
    render_metric_card(
        "R² Score",
        f"{metrics['R2']:.4f}",
        delta="Strong Fit" if metrics["R2"] >= 0.85 else "Moderate Fit",
        delta_positive=metrics["R2"] >= 0.85,
        subtext="Explained Variance",
    )
with m5:
    render_metric_card(
        "MAPE",
        f"{metrics['MAPE']:.2f}%",
        delta=f"Dir. Acc: {metrics['Directional_Accuracy']:.1f}%",
        delta_positive=metrics["MAPE"] < 5.0,
        subtext="Zero-safe % Error",
    )

# Optional SimpleRNN vs LSTM Comparison Matrix
has_comp = comp_bundle is not None and comp_bundle.get("ticker") == ticker
if has_comp:
    st.markdown('<div class="section-heading">SimpleRNN vs LSTM Benchmark Comparison</div>', unsafe_allow_html=True)
    cm = comp_bundle["metrics"]
    comp_table = pd.DataFrame(
        [
            {"Metric": "MAE", "SimpleRNN": f"{curr}{metrics['MAE']:.4f}", "LSTM": f"{curr}{cm['MAE']:.4f}"},
            {"Metric": "MSE", "SimpleRNN": f"{metrics['MSE']:.4f}", "LSTM": f"{cm['MSE']:.4f}"},
            {"Metric": "RMSE", "SimpleRNN": f"{curr}{metrics['RMSE']:.4f}", "LSTM": f"{curr}{cm['RMSE']:.4f}"},
            {"Metric": "R² Score", "SimpleRNN": f"{metrics['R2']:.4f}", "LSTM": f"{cm['R2']:.4f}"},
            {"Metric": "MAPE (%)", "SimpleRNN": f"{metrics['MAPE']:.2f}%", "LSTM": f"{cm['MAPE']:.2f}%"},
            {
                "Metric": "Directional Accuracy",
                "SimpleRNN": f"{metrics['Directional_Accuracy']:.2f}%",
                "LSTM": f"{cm['Directional_Accuracy']:.2f}%",
            },
        ]
    )
    st.dataframe(comp_table, use_container_width=True, hide_index=True)

# Actual vs Predicted Graph
comp_preds = comp_bundle["y_pred_test"] if has_comp else None
st.plotly_chart(
    create_actual_vs_predicted_chart(
        dates=bundle["dataset"].test_dates,
        y_true=bundle["y_true_test"],
        y_pred=bundle["y_pred_test"],
        ticker=ticker,
        model_name=model_type,
        currency_symbol=curr,
        y_comp=comp_preds,
    ),
    use_container_width=True,
)

# Training Loss & Validation Loss Graphs
if history and "loss" in history:
    st.markdown('<div class="section-heading">Training &amp; Validation Loss Convergence</div>', unsafe_allow_html=True)
    l1, l2 = st.columns(2)
    with l1:
        st.plotly_chart(
            create_loss_curve_chart(
                history,
                title=f"{model_type} Training Loss (MSE)",
                show_train=True,
                show_val=False,
            ),
            use_container_width=True,
        )
    with l2:
        st.plotly_chart(
            create_loss_curve_chart(
                history,
                title=f"{model_type} Validation Loss (MSE)",
                show_train=False,
                show_val="val_loss" in history,
            ),
            use_container_width=True,
        )
else:
    st.caption("Epoch loss curves are available immediately after training a model on the **RNN Model Training** page.")

# Prediction Error Analysis
st.markdown('<div class="section-heading">Prediction Error &amp; Residual Analysis</div>', unsafe_allow_html=True)
error_df = build_error_dataframe(
    dates=bundle["dataset"].test_dates,
    y_true=bundle["y_true_test"],
    y_pred=bundle["y_pred_test"],
)

e1, e2, e3 = st.columns(3)
with e1:
    render_metric_card(
        "Max Absolute Error",
        f"{curr}{metrics['Max_Error']:,.4f}",
        subtext="Worst single-day deviation",
    )
with e2:
    render_metric_card(
        "Mean Bias (Actual - Pred)",
        f"{curr}{metrics['Mean_Bias']:+,.4f}",
        delta="Under-predicting" if metrics["Mean_Bias"] > 0 else "Over-predicting",
        delta_positive=abs(metrics["Mean_Bias"]) < metrics["MAE"] * 0.25,
    )
with e3:
    render_metric_card(
        "Residual Std Dev",
        f"{curr}{metrics['Residual_Std']:,.4f}",
        subtext="Used for forecast cone scaling",
    )

fig_mpl = create_matplotlib_residual_figure(error_df, ticker=ticker)
st.pyplot(fig_mpl, use_container_width=True)

with st.expander("Inspect Granular Per-Date Error Table"):
    view_err = error_df.copy()
    view_err["Date"] = pd.to_datetime(view_err["Date"]).dt.strftime("%Y-%m-%d")
    st.dataframe(view_err.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)

# Downloadable Performance Reports
st.markdown('<div class="section-heading">Download Model Performance Reports</div>', unsafe_allow_html=True)

comp_metrics = comp_bundle["metrics"] if has_comp else None
csv_report = build_performance_report_csv(
    ticker=ticker,
    model_type=model_type,
    metrics=metrics,
    hyperparams=bundle.get("hyperparams", {}),
    comparison_metrics=comp_metrics,
)
md_report = build_performance_report_markdown(
    ticker=ticker,
    company_name=bundle.get("company_name", ticker),
    model_type=model_type,
    metrics=metrics,
    hyperparams=bundle.get("hyperparams", {}),
    currency_symbol=curr,
    comparison_metrics=comp_metrics,
)

d1, d2, d3 = st.columns(3)
with d1:
    st.download_button(
        label="Download Performance Report (CSV)",
        data=csv_report.encode("utf-8"),
        file_name=f"{ticker}_performance_report.csv",
        mime="text/csv",
        use_container_width=True,
    )
with d2:
    st.download_button(
        label="Download Summary Report (Markdown)",
        data=md_report.encode("utf-8"),
        file_name=f"{ticker}_performance_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
with d3:
    err_csv = error_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Residual Errors (CSV)",
        data=err_csv,
        file_name=f"{ticker}_residual_errors.csv",
        mime="text/csv",
        use_container_width=True,
    )
