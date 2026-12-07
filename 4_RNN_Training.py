"""Page 4: RNN Model Training — Genuine TensorFlow/Keras SimpleRNN & Optional LSTM Comparison."""

from __future__ import annotations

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
)
from utils.charts import create_actual_vs_predicted_chart, create_loss_curve_chart
from utils.data_fetcher import (
    StockDataError,
    fetch_company_info,
    fetch_stock_data,
    get_currency_symbol,
)
from utils.evaluation import compute_regression_metrics
from utils.prediction import predict_historical_test
from utils.preprocessing import prepare_rnn_data
from utils.rnn_model import (
    build_rnn_model,
    get_model_summary_lines,
    save_trained_artifacts,
    train_rnn_model,
)
from utils.ui import init_session_state, render_metric_card, render_page_header

init_session_state()

ticker = st.session_state.get("selected_ticker", DEFAULT_TICKER)
period = st.session_state.get("selected_period", DEFAULT_PERIOD)
interval = st.session_state.get("selected_interval", DEFAULT_INTERVAL)

with st.spinner(f"Loading training dataset for {ticker}..."):
    try:
        df = fetch_stock_data(ticker=ticker, period=period, interval=interval)
        info = fetch_company_info(ticker)
    except StockDataError as exc:
        render_page_header(
            title="RNN Model Training",
            subtitle="Configure, preprocess, train, and save a TensorFlow/Keras Recurrent Neural Network",
            ticker=ticker,
            badge="DEEP LEARNING STUDIO",
        )
        st.error(str(exc))
        st.stop()

curr = get_currency_symbol(info.get("currency"))

render_page_header(
    title="RNN Model Training",
    subtitle=f"Train a leak-free SimpleRNN sequence model (with optional LSTM benchmark) on {info['name']}",
    ticker=ticker,
    company_name=info["name"],
    badge="TENSORFLOW · KERAS STUDIO",
)

# Hyperparameter Configuration Panel
st.markdown('<div class="section-heading">Model Architecture &amp; Training Configuration</div>', unsafe_allow_html=True)

cfg1, cfg2, cfg3, cfg4 = st.columns(4)
with cfg1:
    lookback = st.slider(
        "Lookback Window (Days)",
        min_value=15,
        max_value=90,
        value=DEFAULT_LOOKBACK,
        step=5,
        help="Number of prior closing prices fed into each RNN sequence.",
    )
    train_split_pct = st.slider(
        "Training Split (%)",
        min_value=70,
        max_value=90,
        value=int(DEFAULT_TRAIN_SPLIT * 100),
        step=5,
    )

with cfg2:
    epochs = st.slider(
        "Epochs",
        min_value=5,
        max_value=100,
        value=DEFAULT_EPOCHS,
        step=5,
    )
    batch_size = st.selectbox(
        "Batch Size",
        options=[16, 32, 64, 128],
        index=[16, 32, 64, 128].index(DEFAULT_BATCH_SIZE),
    )

with cfg3:
    rnn_units = st.selectbox(
        "Recurrent Units",
        options=[32, 50, 64, 96, 128],
        index=[32, 50, 64, 96, 128].index(DEFAULT_RNN_UNITS),
    )
    dropout_rate = st.slider(
        "Dropout Rate",
        min_value=0.0,
        max_value=0.5,
        value=DEFAULT_DROPOUT,
        step=0.05,
    )

with cfg4:
    learning_rate = st.selectbox(
        "Adam Learning Rate",
        options=[0.0005, 0.001, 0.002, 0.005],
        index=[0.0005, 0.001, 0.002, 0.005].index(DEFAULT_LEARNING_RATE),
    )
    stacked_layers = st.checkbox("Use Stacked 2-Layer RNN", value=False)
    train_lstm_comp = st.checkbox("Also Train LSTM Comparison Model", value=True)
    auto_save = st.checkbox("Save Trained Model to models/saved_model.keras", value=True)

# Validate preprocessing preview
try:
    dataset = prepare_rnn_data(
        df=df,
        lookback=lookback,
        train_split=train_split_pct / 100.0,
        target_col="Close",
    )
except ValueError as exc:
    st.error(str(exc))
    st.stop()

# Show Preprocessing & Tensor Shape Summary
p1, p2, p3, p4 = st.columns(4)
with p1:
    render_metric_card(
        "Clean Historical Rows",
        f"{len(dataset.raw_close):,}",
        subtext=f"Date Span: {dataset.full_dates.iloc[0].strftime('%Y-%m-%d')} → {dataset.full_dates.iloc[-1].strftime('%Y-%m-%d')}",
    )
with p2:
    render_metric_card(
        "X_train Tensor Shape",
        f"{dataset.X_train.shape}",
        subtext=f"80/20 Chronological Split ({train_split_pct}%)",
    )
with p3:
    render_metric_card(
        "X_test Tensor Shape",
        f"{dataset.X_test.shape}",
        subtext=f"Held-out Evaluation ({100 - train_split_pct}%)",
    )
with p4:
    render_metric_card(
        "Scaler Fit Scope",
        "Train-Only [0, 1]",
        subtext="MinMaxScaler fitted without test leakage",
    )

# Trigger Training
train_btn = st.button("Train SimpleRNN Model Now", type="primary", use_container_width=True)

if train_btn:
    progress_bar = st.progress(0, text="Initializing SimpleRNN computation graph...")
    status_text = st.empty()

    def _on_epoch(ep: int, total: int, logs: dict[str, float]) -> None:
        pct = int((ep / total) * 100)
        loss_val = logs.get("loss", 0.0)
        val_loss_val = logs.get("val_loss", 0.0)
        progress_bar.progress(
            pct,
            text=f"SimpleRNN Epoch {ep}/{total} · Loss: {loss_val:.6f} · Val Loss: {val_loss_val:.6f}",
        )

    rnn_model = build_rnn_model(
        lookback=lookback,
        rnn_units=rnn_units,
        dropout_rate=dropout_rate,
        dense_units=32,
        learning_rate=learning_rate,
        model_type="SimpleRNN",
        stacked=stacked_layers,
    )

    history = train_rnn_model(
        model=rnn_model,
        X_train=dataset.X_train,
        y_train=dataset.y_train,
        epochs=epochs,
        batch_size=batch_size,
        on_epoch_callback=_on_epoch,
    )

    y_true_test, y_pred_test = predict_historical_test(
        rnn_model, dataset.X_test, dataset.y_test, dataset.scaler
    )
    metrics = compute_regression_metrics(y_true_test, y_pred_test)

    bundle = {
        "ticker": ticker,
        "company_name": info["name"],
        "currency_symbol": curr,
        "model_type": "SimpleRNN",
        "model": rnn_model,
        "scaler": dataset.scaler,
        "dataset": dataset,
        "history": history,
        "y_true_test": y_true_test,
        "y_pred_test": y_pred_test,
        "metrics": metrics,
        "hyperparams": {
            "Lookback Window": lookback,
            "Train Split": f"{train_split_pct}%",
            "Epochs": epochs,
            "Batch Size": batch_size,
            "RNN Units": rnn_units,
            "Dropout": dropout_rate,
            "Learning Rate": learning_rate,
            "Stacked": stacked_layers,
            "Optimizer": "Adam",
            "Loss Function": "Mean Squared Error",
        },
        "architecture_summary": get_model_summary_lines(rnn_model),
    }
    st.session_state["trained_bundle"] = bundle
    # Clear stale forecast from a prior training run
    st.session_state["forecast_df"] = None

    if auto_save:
        save_trained_artifacts(
            model=rnn_model,
            scaler=dataset.scaler,
            metadata={
                "ticker": ticker,
                "company_name": info["name"],
                "currency_symbol": curr,
                "model_type": "SimpleRNN",
                "lookback": lookback,
                "metrics": metrics,
                "hyperparams": bundle["hyperparams"],
            },
        )

    # Optional LSTM Benchmark Comparison
    if train_lstm_comp:
        status_text.info("Training optional LSTM comparison benchmark on identical sequences...")
        lstm_progress = st.progress(0, text="Training LSTM benchmark...")

        def _on_lstm_epoch(ep: int, total: int, logs: dict[str, float]) -> None:
            lstm_progress.progress(
                int((ep / total) * 100),
                text=f"LSTM Benchmark Epoch {ep}/{total} · Loss: {logs.get('loss', 0.0):.6f}",
            )

        lstm_model = build_rnn_model(
            lookback=lookback,
            rnn_units=rnn_units,
            dropout_rate=dropout_rate,
            dense_units=32,
            learning_rate=learning_rate,
            model_type="LSTM",
            stacked=stacked_layers,
        )
        lstm_history = train_rnn_model(
            model=lstm_model,
            X_train=dataset.X_train,
            y_train=dataset.y_train,
            epochs=epochs,
            batch_size=batch_size,
            on_epoch_callback=_on_lstm_epoch,
        )
        _, y_pred_lstm = predict_historical_test(
            lstm_model, dataset.X_test, dataset.y_test, dataset.scaler
        )
        lstm_metrics = compute_regression_metrics(y_true_test, y_pred_lstm)
        st.session_state["comparison_bundle"] = {
            "ticker": ticker,
            "model_type": "LSTM",
            "model": lstm_model,
            "history": lstm_history,
            "y_pred_test": y_pred_lstm,
            "metrics": lstm_metrics,
        }
        lstm_progress.empty()
    else:
        st.session_state["comparison_bundle"] = None

    status_text.empty()
    progress_bar.progress(100, text="Training complete!")
    st.success(
        f"SimpleRNN trained successfully for **{ticker}**! "
        f"Test RMSE: **{curr}{metrics['RMSE']:.2f}** · R²: **{metrics['R2']:.4f}**"
        + (" · Saved to `models/saved_model.keras`." if auto_save else "")
    )

# Display latest trained session results
active_bundle = st.session_state.get("trained_bundle")
comp_bundle = st.session_state.get("comparison_bundle")

if active_bundle:
    st.markdown('<div class="section-heading">Training Diagnostics &amp; Loss Convergence</div>', unsafe_allow_html=True)

    m = active_bundle["metrics"]
    b_curr = active_bundle.get("currency_symbol", "$")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_metric_card("Trained Ticker", active_bundle["ticker"], subtext=active_bundle["model_type"])
    with r2:
        render_metric_card("Test RMSE", f"{b_curr}{m['RMSE']:,.2f}", subtext=f"MAE: {b_curr}{m['MAE']:,.2f}")
    with r3:
        render_metric_card("Test R² Score", f"{m['R2']:.4f}", delta_positive=m["R2"] >= 0.85, delta="Strong Fit" if m["R2"] >= 0.85 else "Moderate Fit")
    with r4:
        final_loss = active_bundle["history"]["loss"][-1]
        final_val = active_bundle["history"]["val_loss"][-1]
        render_metric_card("Final MSE Loss", f"{final_loss:.6f}", subtext=f"Val MSE: {final_val:.6f}")

    c_loss, c_arch = st.columns([1.4, 1.0])
    with c_loss:
        st.plotly_chart(
            create_loss_curve_chart(active_bundle["history"]),
            use_container_width=True,
        )
    with c_arch:
        st.markdown("**Keras Layer Architecture**")
        st.dataframe(
            active_bundle["architecture_summary"],
            use_container_width=True,
            hide_index=True,
        )
        if DEFAULT_MODEL_PATH.exists():
            with open(DEFAULT_MODEL_PATH, "rb") as f_model:
                st.download_button(
                    label="Download Saved Model (.keras)",
                    data=f_model.read(),
                    file_name=f"{active_bundle['ticker']}_rnn_model.keras",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

    comp_preds = (
        comp_bundle["y_pred_test"]
        if comp_bundle and comp_bundle.get("ticker") == active_bundle["ticker"]
        else None
    )
    st.plotly_chart(
        create_actual_vs_predicted_chart(
            dates=active_bundle["dataset"].test_dates,
            y_true=active_bundle["y_true_test"],
            y_pred=active_bundle["y_pred_test"],
            ticker=active_bundle["ticker"],
            model_name=active_bundle["model_type"],
            currency_symbol=b_curr,
            y_comp=comp_preds,
        ),
        use_container_width=True,
    )
else:
    st.info(
        "Adjust the hyperparameters above and click **Train SimpleRNN Model Now** to build, train, "
        "and persist a genuine Recurrent Neural Network for the active stock."
    )
