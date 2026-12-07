"""Model performance evaluation, residual diagnostics, and downloadable reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Mean Absolute Percentage Error while safely excluding zero actual prices."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    non_zero_mask = np.abs(y_true_arr) > eps
    if not np.any(non_zero_mask):
        return 0.0
    pct_errors = np.abs((y_true_arr[non_zero_mask] - y_pred_arr[non_zero_mask]) / y_true_arr[non_zero_mask])
    return float(np.mean(pct_errors) * 100.0)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics and directional accuracy on test predictions."""
    y_true_arr = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).flatten()

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr)) if len(y_true_arr) >= 2 else 0.0
    mape = safe_mape(y_true_arr, y_pred_arr)

    residuals = y_true_arr - y_pred_arr
    max_error = float(np.max(np.abs(residuals))) if len(residuals) else 0.0
    mean_bias = float(np.mean(residuals)) if len(residuals) else 0.0
    residual_std = float(np.std(residuals)) if len(residuals) else 0.0

    if len(y_true_arr) >= 2:
        actual_dir = np.sign(np.diff(y_true_arr))
        pred_dir = np.sign(np.diff(y_pred_arr))
        directional_accuracy = float(np.mean(actual_dir == pred_dir) * 100.0)
    else:
        directional_accuracy = 0.0

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
        "Directional_Accuracy": directional_accuracy,
        "Max_Error": max_error,
        "Mean_Bias": mean_bias,
        "Residual_Std": residual_std,
    }


def build_error_dataframe(
    dates: pd.Series, y_true: np.ndarray, y_pred: np.ndarray
) -> pd.DataFrame:
    """Create a detailed per-date test prediction and residual analysis table."""
    y_true_arr = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).flatten()
    residuals = y_true_arr - y_pred_arr
    abs_error = np.abs(residuals)
    pct_error = np.where(
        np.abs(y_true_arr) > 1e-8, (residuals / y_true_arr) * 100.0, 0.0
    )

    return pd.DataFrame(
        {
            "Date": pd.to_datetime(dates).reset_index(drop=True),
            "Actual_Close": y_true_arr,
            "Predicted_Close": y_pred_arr,
            "Residual": residuals,
            "Absolute_Error": abs_error,
            "Percentage_Error": pct_error,
        }
    )


def build_performance_report_csv(
    ticker: str,
    model_type: str,
    metrics: dict[str, float],
    hyperparams: dict[str, Any],
    comparison_metrics: dict[str, float] | None = None,
) -> str:
    """Generate a structured CSV performance report."""
    rows = []
    for k, v in metrics.items():
        row: dict[str, Any] = {
            "Ticker": ticker,
            "Model": model_type,
            "Metric": k,
            "Value": round(float(v), 6),
        }
        if comparison_metrics and k in comparison_metrics:
            row["LSTM_Comparison_Value"] = round(float(comparison_metrics[k]), 6)
        rows.append(row)

    for k, v in hyperparams.items():
        rows.append(
            {
                "Ticker": ticker,
                "Model": model_type,
                "Metric": f"Config_{k}",
                "Value": v,
            }
        )

    return pd.DataFrame(rows).to_csv(index=False)


def build_performance_report_markdown(
    ticker: str,
    company_name: str,
    model_type: str,
    metrics: dict[str, float],
    hyperparams: dict[str, Any],
    currency_symbol: str = "$",
    comparison_metrics: dict[str, float] | None = None,
) -> str:
    """Generate a clean Markdown performance report for download."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        f"# Stock Price Prediction Model Performance Report",
        f"",
        f"- **Generated:** {generated}",
        f"- **Asset:** {company_name} (`{ticker}`)",
        f"- **Primary Architecture:** {model_type}",
        f"",
        f"## Evaluation Metrics (Held-Out 20% Test Split)",
        f"",
        f"| Metric | {model_type} |" + (" LSTM Comparison |" if comparison_metrics else ""),
        f"|---|---:|" + ("---:|" if comparison_metrics else ""),
        f"| Mean Absolute Error (MAE) | {currency_symbol}{metrics['MAE']:.4f} |"
        + (f" {currency_symbol}{comparison_metrics['MAE']:.4f} |" if comparison_metrics else ""),
        f"| Mean Squared Error (MSE) | {metrics['MSE']:.4f} |"
        + (f" {comparison_metrics['MSE']:.4f} |" if comparison_metrics else ""),
        f"| Root Mean Squared Error (RMSE) | {currency_symbol}{metrics['RMSE']:.4f} |"
        + (f" {currency_symbol}{comparison_metrics['RMSE']:.4f} |" if comparison_metrics else ""),
        f"| R-Squared (R²) | {metrics['R2']:.4f} |"
        + (f" {comparison_metrics['R2']:.4f} |" if comparison_metrics else ""),
        f"| MAPE (%) | {metrics['MAPE']:.2f}% |"
        + (f" {comparison_metrics['MAPE']:.2f}% |" if comparison_metrics else ""),
        f"| Directional Accuracy | {metrics['Directional_Accuracy']:.2f}% |"
        + (f" {comparison_metrics['Directional_Accuracy']:.2f}% |" if comparison_metrics else ""),
        f"",
        f"## Configuration & Preprocessing",
        f"",
    ]
    for key, value in hyperparams.items():
        lines.append(f"- **{key}:** `{value}`")
    lines.extend(
        [
            "",
            "---",
            "*Disclaimer: Model metrics reflect historical backtesting on a chronological 80/20 split. "
            "Future forecasts generated recursively are analytical estimates, not investment advice.*",
        ]
    )
    return "\n".join(lines)
