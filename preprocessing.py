"""Time-series preprocessing, scaling, and 3D sequence generation for RNN models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import DEFAULT_LOOKBACK, DEFAULT_TRAIN_SPLIT


@dataclass
class PreparedDataset:
    """Container holding leak-free scaled sequences and metadata for RNN training/testing."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    train_dates: pd.Series
    test_dates: pd.Series
    full_dates: pd.Series
    raw_close: np.ndarray
    split_index: int
    lookback: int


def clean_closing_series(df: pd.DataFrame, target_col: str = "Close") -> pd.DataFrame:
    """Handle missing values in the stock DataFrame and return sorted valid rows."""
    if df is None or df.empty:
        raise ValueError("Input market DataFrame is empty.")
    if target_col not in df.columns or "Date" not in df.columns:
        raise ValueError(f"DataFrame must contain 'Date' and '{target_col}' columns.")

    cleaned = df[["Date", target_col]].copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"])
    cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
    cleaned = cleaned.sort_values("Date").drop_duplicates(subset=["Date"])

    # Impute any internal gaps cleanly without dropping trading sequence continuity
    cleaned[target_col] = cleaned[target_col].ffill().bfill()
    cleaned = cleaned.dropna(subset=[target_col]).reset_index(drop=True)

    if cleaned.empty:
        raise ValueError(f"No valid values found in '{target_col}' after cleaning.")
    return cleaned


def create_sequences(
    scaled_values: np.ndarray, lookback: int
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 2D scaled array (N, 1) into 3D RNN sequences (samples, lookback, 1)."""
    if len(scaled_values) <= lookback:
        raise ValueError(
            f"Series length ({len(scaled_values)}) must exceed lookback ({lookback})."
        )

    X, y = [], []
    for idx in range(lookback, len(scaled_values)):
        X.append(scaled_values[idx - lookback : idx, 0])
        y.append(scaled_values[idx, 0])

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)

    # Reshape into RNN-compatible 3D tensor: [samples, time_steps, features]
    X_arr = np.reshape(X_arr, (X_arr.shape[0], X_arr.shape[1], 1))
    return X_arr, y_arr


def prepare_rnn_data(
    df: pd.DataFrame,
    lookback: int = DEFAULT_LOOKBACK,
    train_split: float = DEFAULT_TRAIN_SPLIT,
    target_col: str = "Close",
) -> PreparedDataset:
    """Clean, split (80/20), scale without leakage, and build 3D RNN sequences."""
    if not 0.5 <= train_split <= 0.95:
        raise ValueError("Train split ratio must be between 0.50 and 0.95.")
    if lookback < 5:
        raise ValueError("Lookback window must be at least 5 trading periods.")

    cleaned = clean_closing_series(df, target_col=target_col)
    min_required = lookback + 30
    if len(cleaned) < min_required:
        raise ValueError(
            f"Insufficient historical records ({len(cleaned)}). At least {min_required} "
            f"rows are needed for a {lookback}-day lookback window and train/test evaluation. "
            "Select a longer historical period (e.g., 1Y or 2Y) or reduce the lookback window."
        )

    raw_close = cleaned[target_col].values.reshape(-1, 1).astype(np.float64)
    split_index = int(len(raw_close) * train_split)

    # Ensure both train and test partitions produce valid sequences
    if split_index <= lookback + 5:
        raise ValueError(
            f"Training partition ({split_index} rows) is too small for lookback={lookback}."
        )
    if len(raw_close) - split_index < 5:
        raise ValueError("Testing partition has fewer than 5 records.")

    # Fit MinMaxScaler strictly on training data to prevent look-ahead data leakage
    train_raw = raw_close[:split_index]
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_raw)

    # Prepend last `lookback` training rows to test slice so test targets start at split_index
    test_context_raw = raw_close[split_index - lookback :]
    test_context_scaled = scaler.transform(test_context_raw)

    X_train, y_train = create_sequences(train_scaled, lookback)
    X_test, y_test = create_sequences(test_context_scaled, lookback)

    train_dates = cleaned["Date"].iloc[lookback:split_index].reset_index(drop=True)
    test_dates = cleaned["Date"].iloc[split_index:].reset_index(drop=True)

    return PreparedDataset(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        train_dates=train_dates,
        test_dates=test_dates,
        full_dates=cleaned["Date"].reset_index(drop=True),
        raw_close=raw_close.flatten(),
        split_index=split_index,
        lookback=lookback,
    )
