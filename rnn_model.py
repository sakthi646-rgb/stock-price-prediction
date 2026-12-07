"""TensorFlow/Keras RNN & LSTM model construction, training, persistence, and caching."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LOOKBACK,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_RNN_UNITS,
    DEFAULT_SCALER_PATH,
)


class TrainingProgressCallback(keras.callbacks.Callback):
    """Keras callback forwarding epoch metrics to an optional UI callback."""

    def __init__(
        self,
        total_epochs: int,
        on_epoch_callback: Callable[[int, int, dict[str, float]], None] | None = None,
    ) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self.on_epoch_callback = on_epoch_callback

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        if self.on_epoch_callback is not None:
            clean_logs = {k: float(v) for k, v in (logs or {}).items()}
            self.on_epoch_callback(epoch + 1, self.total_epochs, clean_logs)


def build_rnn_model(
    lookback: int = DEFAULT_LOOKBACK,
    rnn_units: int = DEFAULT_RNN_UNITS,
    dropout_rate: float = DEFAULT_DROPOUT,
    dense_units: int = 32,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    model_type: str = "SimpleRNN",
    stacked: bool = False,
) -> keras.Model:
    """Build and compile a Keras Recurrent Neural Network (SimpleRNN or LSTM).

    Architecture:
        Input(lookback, 1) -> SimpleRNN/LSTM -> Dropout -> [optional 2nd RNN + Dropout]
        -> Dense(relu) -> Output Dense(1)
    """
    tf.keras.backend.clear_session()
    tf.random.set_seed(42)

    recurrent_cls = layers.LSTM if model_type.upper() == "LSTM" else layers.SimpleRNN

    model = keras.Sequential(name=f"{model_type}_StockPredictor")
    model.add(layers.Input(shape=(lookback, 1), name="sequence_input"))

    if stacked:
        model.add(
            recurrent_cls(
                units=rnn_units,
                return_sequences=True,
                name=f"{model_type.lower()}_layer_1",
            )
        )
        model.add(layers.Dropout(dropout_rate, name="dropout_1"))
        model.add(
            recurrent_cls(
                units=max(16, rnn_units // 2),
                return_sequences=False,
                name=f"{model_type.lower()}_layer_2",
            )
        )
        model.add(layers.Dropout(dropout_rate, name="dropout_2"))
    else:
        model.add(
            recurrent_cls(
                units=rnn_units,
                return_sequences=False,
                name=f"{model_type.lower()}_layer",
            )
        )
        model.add(layers.Dropout(dropout_rate, name="dropout_layer"))

    model.add(layers.Dense(dense_units, activation="relu", name="dense_hidden"))
    model.add(layers.Dense(1, activation="linear", name="price_output"))

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mean_squared_error", metrics=["mae"])
    return model


def train_rnn_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_fraction: float = 0.15,
    on_epoch_callback: Callable[[int, int, dict[str, float]], None] | None = None,
) -> dict[str, list[float]]:
    """Train the RNN using a chronological validation tail slice (no shuffling)."""
    val_count = max(1, int(len(X_train) * validation_fraction))
    if len(X_train) - val_count < 10:
        val_count = 1

    X_tr, y_tr = X_train[:-val_count], y_train[:-val_count]
    X_val, y_val = X_train[-val_count:], y_train[-val_count:]

    callbacks: list[keras.callbacks.Callback] = [
        TrainingProgressCallback(total_epochs=epochs, on_epoch_callback=on_epoch_callback)
    ]

    history = model.fit(
        X_tr,
        y_tr,
        epochs=epochs,
        batch_size=min(batch_size, max(1, len(X_tr))),
        validation_data=(X_val, y_val),
        shuffle=False,
        verbose=0,
        callbacks=callbacks,
    )
    return {k: [float(val) for val in vals] for k, vals in history.history.items()}


def get_model_summary_lines(model: keras.Model) -> list[dict[str, Any]]:
    """Extract clean layer summary rows for UI display."""
    rows = []
    for layer in model.layers:
        try:
            output_shape = str(layer.output.shape)
        except Exception:
            output_shape = "N/A"
        rows.append(
            {
                "Layer Name": layer.name,
                "Type": layer.__class__.__name__,
                "Output Shape": output_shape,
                "Parameters": int(layer.count_params()),
            }
        )
    return rows


def save_trained_artifacts(
    model: keras.Model,
    scaler: Any,
    metadata: dict[str, Any],
    model_path: Path = DEFAULT_MODEL_PATH,
    scaler_path: Path = DEFAULT_SCALER_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> None:
    """Persist trained Keras model, fitted MinMaxScaler, and JSON metadata."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    enriched_meta = {
        **metadata,
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    metadata_path.write_text(json.dumps(enriched_meta, indent=2), encoding="utf-8")


@st.cache_resource(show_spinner=False)
def _load_cached_keras_model(model_path_str: str, modified_ts: float) -> keras.Model:
    """Load and cache a saved Keras model invalidated automatically on file modification."""
    _ = modified_ts  # Included in cache key so overwritten models reload cleanly
    return keras.models.load_model(model_path_str)


def load_trained_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    scaler_path: Path = DEFAULT_SCALER_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> tuple[keras.Model, Any, dict[str, Any]] | None:
    """Load persisted model, scaler, and metadata if available on disk."""
    if not model_path.exists():
        return None

    modified_ts = model_path.stat().st_mtime
    model = _load_cached_keras_model(str(model_path), modified_ts)
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}
    return model, scaler, metadata
