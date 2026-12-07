"""Reusable dark-fintech Plotly and Matplotlib chart builders."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import COLORS


def _base_layout(
    title: str,
    height: int = 430,
    yaxis_title: str = "",
    xaxis_title: str = "",
    show_rangeslider: bool = False,
) -> dict:
    """Return consistent Bloomberg-terminal inspired Plotly layout defaults."""
    return {
        "title": {
            "text": title,
            "font": {"family": "Inter, sans-serif", "size": 15, "color": COLORS["text_primary"]},
            "x": 0.01,
            "xanchor": "left",
        },
        "height": height,
        "margin": {"l": 18, "r": 18, "t": 52, "b": 24},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(11, 17, 32, 0.52)",
        "font": {"family": "Inter, sans-serif", "color": COLORS["text_secondary"], "size": 12},
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": "#0F172A",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"family": "JetBrains Mono, monospace", "size": 12, "color": "#F8FAFC"},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": COLORS["text_secondary"]},
        },
        "xaxis": {
            "title": xaxis_title,
            "gridcolor": COLORS["grid"],
            "showgrid": True,
            "zeroline": False,
            "showspikes": True,
            "spikemode": "across",
            "spikesnap": "cursor",
            "spikecolor": "rgba(148, 163, 184, 0.35)",
            "spikethickness": 1,
            "rangeslider": {"visible": show_rangeslider},
        },
        "yaxis": {
            "title": yaxis_title,
            "gridcolor": COLORS["grid"],
            "showgrid": True,
            "zeroline": False,
            "side": "right",
            "tickfont": {"family": "JetBrains Mono, monospace"},
        },
    }


def _apply_date_range_selector(fig: go.Figure) -> None:
    """Add compact financial timeframe buttons to the x-axis."""
    fig.update_xaxes(
        rangeselector={
            "buttons": [
                {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
                {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                {"step": "all", "label": "ALL"},
            ],
            "bgcolor": "rgba(15, 23, 42, 0.85)",
            "activecolor": "rgba(16, 185, 129, 0.35)",
            "bordercolor": "rgba(148, 163, 184, 0.25)",
            "borderwidth": 1,
            "font": {"color": "#E2E8F0", "size": 11},
            "x": 0.0,
            "y": 1.02,
        }
    )


def create_overview_price_chart(
    df: pd.DataFrame, ticker: str, currency_symbol: str = "$"
) -> go.Figure:
    """Create historical closing price area chart with SMA 20 and SMA 50 overlays."""
    fig = go.Figure()
    is_up = df["Close"].iloc[-1] >= df["Close"].iloc[0]
    line_color = COLORS["emerald"] if is_up else COLORS["red"]
    fill_color = "rgba(16, 185, 129, 0.12)" if is_up else "rgba(239, 68, 68, 0.12)"

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Close"],
            mode="lines",
            name="Close Price",
            line={"color": line_color, "width": 2.2},
            fill="tozeroy",
            fillcolor=fill_color,
        )
    )
    if "SMA_20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA_20"],
                mode="lines",
                name="SMA 20",
                line={"color": COLORS["amber"], "width": 1.5, "dash": "dot"},
            )
        )
    if "SMA_50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA_50"],
                mode="lines",
                name="SMA 50",
                line={"color": COLORS["cyan"], "width": 1.5, "dash": "dash"},
            )
        )

    fig.update_layout(
        **_base_layout(
            f"{ticker} Historical Close & Moving Averages",
            height=440,
            yaxis_title=f"Price ({currency_symbol})",
        )
    )
    _apply_date_range_selector(fig)
    return fig


def create_open_close_chart(
    df: pd.DataFrame, ticker: str, currency_symbol: str = "$"
) -> go.Figure:
    """Compare Open vs Close prices across time."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Open"],
            mode="lines",
            name="Open",
            line={"color": COLORS["cyan"], "width": 1.7},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Close"],
            mode="lines",
            name="Close",
            line={"color": COLORS["emerald"], "width": 1.9},
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{ticker} Open vs Close Price",
            height=360,
            yaxis_title=f"Price ({currency_symbol})",
        )
    )
    return fig


def create_high_low_chart(
    df: pd.DataFrame, ticker: str, currency_symbol: str = "$"
) -> go.Figure:
    """Plot intraday High vs Low spread corridor."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["High"],
            mode="lines",
            name="High",
            line={"color": COLORS["emerald_bright"], "width": 1.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Low"],
            mode="lines",
            name="Low",
            line={"color": COLORS["red_bright"], "width": 1.6},
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.08)",
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{ticker} High vs Low Price Corridor",
            height=360,
            yaxis_title=f"Price ({currency_symbol})",
        )
    )
    return fig


def create_volume_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Create directional green/red trading volume bar chart."""
    colors = np.where(df["Close"] >= df["Open"], COLORS["emerald"], COLORS["red"]).tolist()
    fig = go.Figure(
        go.Bar(
            x=df["Date"],
            y=df["Volume"],
            name="Volume",
            marker_color=colors,
            opacity=0.82,
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{ticker} Trading Volume",
            height=340,
            yaxis_title="Shares Traded",
        )
    )
    return fig


def create_candlestick_chart(
    df: pd.DataFrame,
    ticker: str,
    currency_symbol: str = "$",
    show_sma: bool = True,
) -> go.Figure:
    """Create interactive OHLC candlestick chart with integrated volume subplot."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.74, 0.26],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["Date"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
            increasing_line_color=COLORS["emerald"],
            decreasing_line_color=COLORS["red"],
            increasing_fillcolor="rgba(16, 185, 129, 0.78)",
            decreasing_fillcolor="rgba(239, 68, 68, 0.78)",
        ),
        row=1,
        col=1,
    )

    if show_sma and "SMA_20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA_20"],
                mode="lines",
                name="SMA 20",
                line={"color": COLORS["amber"], "width": 1.4},
            ),
            row=1,
            col=1,
        )
    if show_sma and "SMA_50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA_50"],
                mode="lines",
                name="SMA 50",
                line={"color": COLORS["cyan"], "width": 1.4},
            ),
            row=1,
            col=1,
        )

    vol_colors = np.where(df["Close"] >= df["Open"], COLORS["emerald"], COLORS["red"]).tolist()
    fig.add_trace(
        go.Bar(
            x=df["Date"],
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            opacity=0.65,
        ),
        row=2,
        col=1,
    )

    layout = _base_layout(
        f"{ticker} Candlestick & Volume Profile",
        height=540,
        yaxis_title=f"Price ({currency_symbol})",
    )
    layout["xaxis"]["rangeslider"] = {"visible": False}
    fig.update_layout(**layout)
    fig.update_yaxes(title_text=f"Price ({currency_symbol})", row=1, col=1, side="right", gridcolor=COLORS["grid"])
    fig.update_yaxes(title_text="Volume", row=2, col=1, side="right", gridcolor=COLORS["grid"])
    fig.update_xaxes(gridcolor=COLORS["grid"])
    return fig


def create_moving_average_chart(
    df: pd.DataFrame, ticker: str, currency_symbol: str = "$"
) -> go.Figure:
    """Create multi-horizon moving average chart (Close, SMA20, SMA50, SMA200, EMA20)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Close"],
            mode="lines",
            name="Close",
            line={"color": "#E2E8F0", "width": 2.0},
        )
    )
    for col, label, color, dash in [
        ("EMA_20", "EMA 20", COLORS["emerald"], "solid"),
        ("SMA_20", "SMA 20", COLORS["amber"], "dot"),
        ("SMA_50", "SMA 50", COLORS["cyan"], "dash"),
        ("SMA_200", "SMA 200", COLORS["violet"], "longdash"),
    ]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["Date"],
                    y=df[col],
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 1.6, "dash": dash},
                )
            )
    fig.update_layout(
        **_base_layout(
            f"{ticker} Trend & Moving Average Signals",
            height=420,
            yaxis_title=f"Price ({currency_symbol})",
        )
    )
    return fig


def create_loss_curve_chart(
    history: dict[str, list[float]],
    title: str = "RNN Training vs Validation Loss (MSE)",
    show_train: bool = True,
    show_val: bool = True,
) -> go.Figure:
    """Plot epoch-by-epoch MSE training and/or validation loss curves."""
    fig = go.Figure()
    epochs = list(range(1, len(history.get("loss", [])) + 1))

    if show_train and "loss" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["loss"],
                mode="lines+markers",
                name="Training Loss (MSE)",
                line={"color": COLORS["cyan"], "width": 2.3},
                marker={"size": 5},
            )
        )
    if show_val and "val_loss" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["val_loss"],
                mode="lines+markers",
                name="Validation Loss (MSE)",
                line={"color": COLORS["amber"], "width": 2.3},
                marker={"size": 5},
            )
        )

    fig.update_layout(
        **_base_layout(
            title,
            height=380,
            yaxis_title="Mean Squared Error",
            xaxis_title="Epoch",
        )
    )
    fig.update_xaxes(dtick=max(1, len(epochs) // 10))
    return fig


def create_actual_vs_predicted_chart(
    dates: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ticker: str,
    model_name: str = "SimpleRNN",
    currency_symbol: str = "$",
    y_comp: np.ndarray | None = None,
) -> go.Figure:
    """Plot actual vs predicted closing prices on the held-out test set."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=y_true,
            mode="lines",
            name="Actual Test Price",
            line={"color": "#F8FAFC", "width": 2.2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=y_pred,
            mode="lines",
            name=f"{model_name} Predicted",
            line={"color": COLORS["emerald"], "width": 2.0, "dash": "dot"},
        )
    )
    if y_comp is not None:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=y_comp,
                mode="lines",
                name="LSTM Comparison",
                line={"color": COLORS["violet"], "width": 1.8, "dash": "dash"},
            )
        )

    fig.update_layout(
        **_base_layout(
            f"{ticker} Test Set Backtest: Actual vs {model_name} Predicted",
            height=430,
            yaxis_title=f"Price ({currency_symbol})",
        )
    )
    return fig


def create_forecast_chart(
    hist_dates: pd.Series,
    hist_close: np.ndarray,
    test_dates: pd.Series | None,
    test_pred: np.ndarray | None,
    forecast_df: pd.DataFrame,
    ticker: str,
    currency_symbol: str = "$",
    tail_days: int = 120,
) -> go.Figure:
    """Plot recent historical close, historical test predictions, and recursive future forecast."""
    fig = go.Figure()

    # Recent historical window for clear context
    hist_slice = min(len(hist_dates), tail_days)
    fig.add_trace(
        go.Scatter(
            x=hist_dates.iloc[-hist_slice:],
            y=hist_close[-hist_slice:],
            mode="lines",
            name="Historical Actual Close",
            line={"color": "#E2E8F0", "width": 2.2},
        )
    )

    if test_dates is not None and test_pred is not None and len(test_dates) > 0:
        fig.add_trace(
            go.Scatter(
                x=test_dates,
                y=test_pred,
                mode="lines",
                name="Historical Test Prediction",
                line={"color": COLORS["amber"], "width": 1.8, "dash": "dot"},
            )
        )

    # Confidence / uncertainty cone (shaded band)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["Date"], forecast_df["Date"].iloc[::-1]]),
            y=pd.concat([forecast_df["Upper_Band"], forecast_df["Lower_Band"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.14)",
            line={"color": "rgba(56, 189, 248, 0)"},
            hoverinfo="skip",
            name="Estimated Uncertainty Cone",
        )
    )

    # Connect last actual price cleanly into forecast trajectory
    bridge_x = pd.concat([pd.Series([hist_dates.iloc[-1]]), forecast_df["Date"]])
    bridge_y = np.concatenate([[hist_close[-1]], forecast_df["Predicted_Close"].values])
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name="Recursive RNN Forecast",
            line={"color": COLORS["cyan"], "width": 2.5, "dash": "dash"},
            marker={"size": 5, "color": COLORS["emerald_bright"]},
        )
    )

    # Vertical divider marking forecast start
    last_dt = pd.Timestamp(hist_dates.iloc[-1])
    fig.add_vline(
        x=last_dt.timestamp() * 1000,
        line_width=1.2,
        line_dash="dash",
        line_color="rgba(148, 163, 184, 0.55)",
    )

    fig.update_layout(
        **_base_layout(
            f"{ticker} Historical Context vs Recursive Future Forecast",
            height=470,
            yaxis_title=f"Price ({currency_symbol})",
        )
    )
    return fig


def create_matplotlib_residual_figure(error_df: pd.DataFrame, ticker: str) -> plt.Figure:
    """Create a dark-themed Matplotlib residual distribution & error timeline figure."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=130)
    fig.patch.set_facecolor("#0B1120")

    for ax in axes:
        ax.set_facecolor("#060913")
        ax.grid(color="#1E293B", linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color("#1E293B")

    residuals = error_df["Residual"].values
    axes[0].hist(residuals, bins=22, color="#38BDF8", edgecolor="#0F172A", alpha=0.82)
    axes[0].axvline(0, color="#10B981", linestyle="--", linewidth=1.4, label="Zero Error")
    axes[0].set_title(f"{ticker} Residual Distribution (Actual - Predicted)", fontsize=10.5, color="#F8FAFC")
    axes[0].set_xlabel("Residual Error", fontsize=9, color="#94A3B8")
    axes[0].set_ylabel("Frequency", fontsize=9, color="#94A3B8")
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].plot(error_df["Date"], residuals, color="#A78BFA", linewidth=1.4, label="Residual")
    axes[1].axhline(0, color="#10B981", linestyle="--", linewidth=1.2)
    axes[1].fill_between(
        error_df["Date"],
        residuals,
        0,
        where=(residuals >= 0),
        color="#10B981",
        alpha=0.18,
    )
    axes[1].fill_between(
        error_df["Date"],
        residuals,
        0,
        where=(residuals < 0),
        color="#EF4444",
        alpha=0.18,
    )
    axes[1].set_title("Residuals Over Test Timeline", fontsize=10.5, color="#F8FAFC")
    axes[1].set_xlabel("Date", fontsize=9, color="#94A3B8")
    axes[1].tick_params(axis="x", rotation=25, labelsize=8)
    axes[1].legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    return fig
