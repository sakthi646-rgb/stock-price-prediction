"""Page 5: Stock Price Prediction — Recursive Future Forecasting & Backtest Overlay."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_INTERVAL,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LOOKBACK,
    DEFAULT_MODEL_PATH,
    DEFAULT_PERIOD,
    DEFAULT_RNN_UNITS,
    DEFAULT_TICKER,
    DEFAULT_TRAIN_SPLIT,
    POPULAR_STOCKS,
)
from utils.charts import create_actual_vs_predicted_chart, create_forecast_chart
from utils.data_fetcher import (
    StockDataError,
    fetch_company_info,
    fetch_stock_data,
    get_currency_symbol,
)
from utils.evaluation import compute_regression_metrics
from utils.prediction import forecast_future_prices, predict_historical_test
from utils.preprocessing import clean_closing_series, prepare_rnn_data
from utils.rnn_model import (
    build_rnn_model,
    load_trained_artifacts,
    save_trained_artifacts,
    train_rnn_model,
)
from utils.ui import (
    init_session_state,
    render_disclaimer_banner,
    render_metric_card,
    render_page_header,
)

init_session_state()

render_page_header(
    title="Stock Price Prediction",
    subtitle="Recursive multi-step RNN forecasting strictly from historical closing prices",
    ticker=st.session_state.get("selected_ticker", DEFAULT_TICKER),
    badge="RECURSIVE FORECAST ENGINE",
)

render_disclaimer_banner()

# Ticker & Horizon Controls
c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.0, 1.1])

with c1:
    ticker_input = st.text_input(
        "Stock Ticker Symbol",
        value=st.session_state.get("selected_ticker", DEFAULT_TICKER),
        help="Enter any valid Yahoo Finance ticker or pick from the sidebar.",
    ).strip().upper()
    if ticker_input and ticker_input != st.session_state.get("selected_ticker"):
        st.session_state["selected_ticker"] = ticker_input

with c2:
    quick_pick = st.selectbox(
        "Or Pick Popular Equity",
        options=["-- Keep Current --"] + list(POPULAR_STOCKS.keys()),
        index=0,
    )
    if quick_pick != "-- Keep Current --":
        chosen_sym = POPULAR_STOCKS[quick_pick]
        if chosen_sym != st.session_state["selected_ticker"]:
            st.session_state["selected_ticker"] = chosen_sym
            st.rerun()

with c3:
    horizon_days = st.slider(
        "Prediction Period (Trading Days)",
        min_value=1,
        max_value=60,
        value=14,
        step=1,
        help="Number of future business days to forecast recursively.",
    )

with c4:
    model_source = st.radio(
        "Model Source",
        options=["Use Session / Saved Model", "Train Fresh RNN Now"],
        index=0,
    )

ticker = st.session_state.get("selected_ticker", DEFAULT_TICKER)
period = st.session_state.get("selected_period", DEFAULT_PERIOD)
interval = st.session_state.get("selected_interval", DEFAULT_INTERVAL)

# Fetch live historical data for active ticker
with st.spinner(f"Loading historical prices for {ticker}..."):
    try:
        df = fetch_stock_data(ticker=ticker, period=period, interval=interval)
        info = fetch_company_info(ticker)
        cleaned_df = clean_closing_series(df, target_col="Close")
    except StockDataError as exc:
        st.error(str(exc))
        st.stop()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

curr = get_currency_symbol(info.get("currency"))

# Resolve or train RNN model
bundle = st.session_state.get("trained_bundle")
disk_loaded_note = None

if model_source == "Train Fresh RNN Now":
    if st.button(f"Train Fresh SimpleRNN & Forecast {ticker}", type="primary", use_container_width=True):
        try:
            dataset = prepare_rnn_data(df, lookback=DEFAULT_LOOKBACK, train_split=DEFAULT_TRAIN_SPLIT)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        prog = st.progress(0, text=f"Training fresh SimpleRNN on {ticker}...")

        def _cb(ep: int, total: int, logs: dict[str, float]) -> None:
            prog.progress(int(ep / total * 100), text=f"Training Epoch {ep}/{total} · Loss: {logs.get('loss', 0.0):.6f}")

        model = build_rnn_model(
            lookback=DEFAULT_LOOKBACK,
            rnn_units=DEFAULT_RNN_UNITS,
            dropout_rate=DEFAULT_DROPOUT,
            dense_units=32,
            learning_rate=DEFAULT_LEARNING_RATE,
            model_type="SimpleRNN",
        )
        history = train_rnn_model(
            model,
            dataset.X_train,
            dataset.y_train,
            epochs=DEFAULT_EPOCHS,
            batch_size=DEFAULT_BATCH_SIZE,
            on_epoch_callback=_cb,
        )
        y_true_test, y_pred_test = predict_historical_test(
            model, dataset.X_test, dataset.y_test, dataset.scaler
        )
        metrics = compute_regression_metrics(y_true_test, y_pred_test)
        bundle = {
            "ticker": ticker,
            "company_name": info["name"],
            "currency_symbol": curr,
            "model_type": "SimpleRNN",
            "model": model,
            "scaler": dataset.scaler,
            "dataset": dataset,
            "history": history,
            "y_true_test": y_true_test,
            "y_pred_test": y_pred_test,
            "metrics": metrics,
            "hyperparams": {
                "Lookback Window": DEFAULT_LOOKBACK,
                "Train Split": "80%",
                "Epochs": DEFAULT_EPOCHS,
                "Batch Size": DEFAULT_BATCH_SIZE,
                "RNN Units": DEFAULT_RNN_UNITS,
                "Dropout": DEFAULT_DROPOUT,
                "Learning Rate": DEFAULT_LEARNING_RATE,
            },
        }
        st.session_state["trained_bundle"] = bundle
        save_trained_artifacts(
            model=model,
            scaler=dataset.scaler,
            metadata={
                "ticker": ticker,
                "company_name": info["name"],
                "currency_symbol": curr,
                "model_type": "SimpleRNN",
                "lookback": DEFAULT_LOOKBACK,
                "metrics": metrics,
                "hyperparams": bundle["hyperparams"],
            },
        )
        prog.empty()
        st.success(f"Fresh SimpleRNN model trained and saved for {ticker}.")

# If no session bundle or ticker mismatch, inspect saved model on disk
if bundle is None or bundle.get("ticker") != ticker:
    loaded = load_trained_artifacts()
    if loaded is not None:
        disk_model, disk_scaler, disk_meta = loaded
        disk_ticker = disk_meta.get("ticker", "UNKNOWN")
        disk_lookback = int(disk_meta.get("lookback", DEFAULT_LOOKBACK))

        if disk_ticker == ticker and disk_scaler is not None:
            try:
                dataset = prepare_rnn_data(df, lookback=disk_lookback, train_split=DEFAULT_TRAIN_SPLIT)
                y_true_test, y_pred_test = predict_historical_test(
                    disk_model, dataset.X_test, dataset.y_test, disk_scaler
                )
                metrics = compute_regression_metrics(y_true_test, y_pred_test)
                bundle = {
                    "ticker": ticker,
                    "company_name": info["name"],
                    "currency_symbol": curr,
                    "model_type": disk_meta.get("model_type", "SimpleRNN"),
                    "model": disk_model,
                    "scaler": disk_scaler,
                    "dataset": dataset,
                    "history": disk_meta.get("history", {}),
                    "y_true_test": y_true_test,
                    "y_pred_test": y_pred_test,
                    "metrics": metrics,
                    "hyperparams": disk_meta.get("hyperparams", {"Lookback Window": disk_lookback}),
                }
                st.session_state["trained_bundle"] = bundle
                disk_loaded_note = f"Loaded persisted model (`{DEFAULT_MODEL_PATH.name}`) trained for **{ticker}**."
            except Exception:
                bundle = None
        else:
            st.warning(
                f"The saved model on disk (`{DEFAULT_MODEL_PATH.name}`) was trained for **{disk_ticker}**, "
                f"while your active ticker is **{ticker}**. Train a model for **{ticker}** below or on **RNN Model Training** "
                "for ticker-calibrated predictions."
            )
            if st.button(f"Quick-Train SimpleRNN for {ticker} ({DEFAULT_EPOCHS} Epochs)", type="primary"):
                try:
                    dataset = prepare_rnn_data(df, lookback=DEFAULT_LOOKBACK, train_split=DEFAULT_TRAIN_SPLIT)
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()
                prog = st.progress(0, text=f"Training SimpleRNN for {ticker}...")
                model = build_rnn_model(lookback=DEFAULT_LOOKBACK)
                history = train_rnn_model(
                    model,
                    dataset.X_train,
                    dataset.y_train,
                    epochs=DEFAULT_EPOCHS,
                    batch_size=DEFAULT_BATCH_SIZE,
                    on_epoch_callback=lambda e, t, _: prog.progress(int(e / t * 100), text=f"Epoch {e}/{t}"),
                )
                y_true_test, y_pred_test = predict_historical_test(
                    model, dataset.X_test, dataset.y_test, dataset.scaler
                )
                metrics = compute_regression_metrics(y_true_test, y_pred_test)
                bundle = {
                    "ticker": ticker,
                    "company_name": info["name"],
                    "currency_symbol": curr,
                    "model_type": "SimpleRNN",
                    "model": model,
                    "scaler": dataset.scaler,
                    "dataset": dataset,
                    "history": history,
                    "y_true_test": y_true_test,
                    "y_pred_test": y_pred_test,
                    "metrics": metrics,
                    "hyperparams": {
                        "Lookback Window": DEFAULT_LOOKBACK,
                        "Train Split": "80%",
                        "Epochs": DEFAULT_EPOCHS,
                        "Batch Size": DEFAULT_BATCH_SIZE,
                    },
                }
                st.session_state["trained_bundle"] = bundle
                save_trained_artifacts(
                    model=model,
                    scaler=dataset.scaler,
                    metadata={
                        "ticker": ticker,
                        "company_name": info["name"],
                        "currency_symbol": curr,
                        "model_type": "SimpleRNN",
                        "lookback": DEFAULT_LOOKBACK,
                        "metrics": metrics,
                        "hyperparams": bundle["hyperparams"],
                    },
                )
                prog.empty()
                st.rerun()
            st.stop()
    else:
        st.info(
            f"No saved model found yet for **{ticker}**. Click **Train Fresh RNN Now** above or visit **RNN Model Training**."
        )
        st.stop()

if disk_loaded_note:
    st.info(disk_loaded_note)

# Run strictly historical recursive forecasting
lookback = int(bundle["dataset"].lookback)
recent_closes = cleaned_df["Close"].values
last_date = pd.Timestamp(cleaned_df["Date"].iloc[-1])
residual_std = float(bundle["metrics"].get("Residual_Std", 0.0))

try:
    forecast_df = forecast_future_prices(
        model=bundle["model"],
        recent_close_values=recent_closes,
        scaler=bundle["scaler"],
        last_known_date=last_date,
        horizon_days=horizon_days,
        lookback=lookback,
        residual_std=residual_std,
    )
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.session_state["forecast_df"] = forecast_df
st.session_state["forecast_ticker"] = ticker

latest_actual = float(recent_closes[-1])
next_day_pred = float(forecast_df["Predicted_Close"].iloc[0])
horizon_end_pred = float(forecast_df["Predicted_Close"].iloc[-1])
horizon_pct = ((horizon_end_pred - latest_actual) / latest_actual * 100.0) if latest_actual > 0 else 0.0

m1, m2, m3, m4 = st.columns(4)
with m1:
    render_metric_card(
        "Latest Actual Close",
        f"{curr}{latest_actual:,.2f}",
        subtext=f"Observed on {last_date.strftime('%Y-%m-%d')}",
    )
with m2:
    next_pct = ((next_day_pred - latest_actual) / latest_actual * 100.0) if latest_actual > 0 else 0.0
    render_metric_card(
        "Next Trading Day Estimate",
        f"{curr}{next_day_pred:,.2f}",
        delta=f"{next_day_pred - latest_actual:+.2f} ({next_pct:+.2f}%)",
        delta_positive=next_day_pred >= latest_actual,
        subtext=f"Target Date: {forecast_df['Date'].iloc[0].strftime('%Y-%m-%d')}",
    )
with m3:
    render_metric_card(
        f"Day +{horizon_days} Forecast",
        f"{curr}{horizon_end_pred:,.2f}",
        delta=f"{horizon_end_pred - latest_actual:+.2f} ({horizon_pct:+.2f}%)",
        delta_positive=horizon_end_pred >= latest_actual,
        subtext=f"Target Date: {forecast_df['Date'].iloc[-1].strftime('%Y-%m-%d')}",
    )
with m4:
    render_metric_card(
        "Backtest Test RMSE",
        f"{curr}{bundle['metrics']['RMSE']:,.2f}",
        subtext=f"R²: {bundle['metrics']['R2']:.4f} · Lookback: {lookback}d",
    )

# Combined Forecast Chart distinguishing Historical Actual, Historical Test Fit, and Future Forecast
st.plotly_chart(
    create_forecast_chart(
        hist_dates=cleaned_df["Date"],
        hist_close=cleaned_df["Close"].values,
        test_dates=bundle["dataset"].test_dates,
        test_pred=bundle["y_pred_test"],
        forecast_df=forecast_df,
        ticker=ticker,
        currency_symbol=curr,
    ),
    use_container_width=True,
)

# Side-by-side: Historical Test Actual vs Predicted AND Future Forecast Table
col_hist, col_fut = st.columns([1.05, 1.0])

with col_hist:
    st.markdown('<div class="section-heading">Historical Test Set Fit (Actual vs Predicted)</div>', unsafe_allow_html=True)
    st.plotly_chart(
        create_actual_vs_predicted_chart(
            dates=bundle["dataset"].test_dates,
            y_true=bundle["y_true_test"],
            y_pred=bundle["y_pred_test"],
            ticker=ticker,
            model_name=bundle["model_type"],
            currency_symbol=curr,
        ),
        use_container_width=True,
    )

with col_fut:
    st.markdown('<div class="section-heading">Future Forecast Schedule &amp; CSV Export</div>', unsafe_allow_html=True)
    display_forecast = forecast_df.copy()
    display_forecast["Date"] = pd.to_datetime(display_forecast["Date"]).dt.strftime("%Y-%m-%d")

    export_df = display_forecast.rename(
        columns={
            "Predicted_Close": f"Predicted_Close ({curr.strip()})",
            "Lower_Band": f"Uncertainty_Low ({curr.strip()})",
            "Upper_Band": f"Uncertainty_High ({curr.strip()})",
        }
    )

    st.download_button(
        label=f"Download {ticker} {horizon_days}-Day Forecast CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_rnn_{horizon_days}d_forecast.csv",
        mime="text/csv",
        use_container_width=True,
    )

    formatted_view = display_forecast[
        ["Step", "Date", "Predicted_Close", "Lower_Band", "Upper_Band", "Daily_Change_Pct", "From_Latest_Pct"]
    ].copy()
    for col in ["Predicted_Close", "Lower_Band", "Upper_Band"]:
        formatted_view[col] = formatted_view[col].map(lambda x: f"{curr}{x:,.2f}")
    formatted_view["Daily_Change_Pct"] = formatted_view["Daily_Change_Pct"].map(lambda x: f"{x:+.2f}%")
    formatted_view["From_Latest_Pct"] = formatted_view["From_Latest_Pct"].map(lambda x: f"{x:+.2f}%")

    st.dataframe(formatted_view, use_container_width=True, hide_index=True, height=340)
