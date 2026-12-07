"""Historical test prediction and strictly leak-free recursive future forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras


def predict_historical_test(
    model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: MinMaxScaler,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on the held-out test sequences and inverse-transform to price scale."""
    scaled_preds = model.predict(X_test, verbose=0)
    y_pred_actual = scaler.inverse_transform(scaled_preds.reshape(-1, 1)).flatten()
    y_true_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    return y_true_actual, y_pred_actual


def forecast_future_prices(
    model: keras.Model,
    recent_close_values: np.ndarray,
    scaler: MinMaxScaler,
    last_known_date: pd.Timestamp,
    horizon_days: int = 14,
    lookback: int = 60,
    residual_std: float = 0.0,
) -> pd.DataFrame:
    """Forecast future closing prices recursively using strictly historical inputs.

    Each predicted step becomes the newest input in the rolling lookback window.
    No actual future market prices are ever used as model inputs.
    """
    if len(recent_close_values) < lookback:
        raise ValueError(
            f"Need at least {lookback} recent historical closing prices to forecast, "
            f"but received {len(recent_close_values)}."
        )
    if horizon_days < 1:
        raise ValueError("Forecast horizon must be at least 1 trading day.")

    last_window_raw = np.array(recent_close_values[-lookback:], dtype=np.float64).reshape(-1, 1)
    rolling_scaled = scaler.transform(last_window_raw).flatten().tolist()

    predicted_scaled_steps: list[float] = []
    for _ in range(horizon_days):
        seq_input = np.array(rolling_scaled[-lookback:], dtype=np.float32).reshape(1, lookback, 1)
        next_scaled = float(model.predict(seq_input, verbose=0)[0, 0])
        predicted_scaled_steps.append(next_scaled)
        rolling_scaled.append(next_scaled)

    predicted_prices = scaler.inverse_transform(
        np.array(predicted_scaled_steps, dtype=np.float64).reshape(-1, 1)
    ).flatten()
    predicted_prices = np.maximum(predicted_prices, 0.01)

    # Generate future business/trading days starting after the last observed market date
    start_next = pd.Timestamp(last_known_date) + pd.tseries.offsets.BDay(1)
    future_dates = pd.bdate_range(start=start_next, periods=horizon_days)

    last_actual_price = float(last_window_raw[-1, 0])
    steps = np.arange(1, horizon_days + 1, dtype=np.float64)
    # Expanding uncertainty cone based on historical test residual standard deviation
    band_half_width = 1.645 * max(residual_std, 0.0) * np.sqrt(steps)
    lower_bound = np.maximum(predicted_prices - band_half_width, 0.01)
    upper_bound = predicted_prices + band_half_width

    prev_series = np.concatenate([[last_actual_price], predicted_prices[:-1]])
    daily_change = predicted_prices - prev_series
    daily_change_pct = np.where(prev_series > 0, (daily_change / prev_series) * 100.0, 0.0)
    cumulative_pct = (
        (predicted_prices - last_actual_price) / last_actual_price * 100.0
        if last_actual_price > 0
        else np.zeros_like(predicted_prices)
    )

    return pd.DataFrame(
        {
            "Step": np.arange(1, horizon_days + 1),
            "Date": future_dates,
            "Predicted_Close": predicted_prices,
            "Lower_Band": lower_bound,
            "Upper_Band": upper_bound,
            "Daily_Change": daily_change,
            "Daily_Change_Pct": daily_change_pct,
            "From_Latest_Pct": cumulative_pct,
        }
    )
