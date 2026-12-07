# Stock Price Prediction Using RNN

A quantitative financial analytics dashboard and deep-learning forecasting platform built with **Python**, **Streamlit**, **TensorFlow / Keras (SimpleRNN & LSTM)**, **Plotly**, and **Yahoo Finance (`yfinance`)**.

Designed with a dark navy/black Bloomberg Terminal + modern fintech aesthetic, glassmorphism metric cards, interactive candlestick and moving-average charts, leak-free time-series preprocessing, recursive multi-step future forecasting, and downloadable CSV/Markdown reports.

---

## Features Across 7 Pages

1. **Overview Dashboard** — Live/latest quote metrics, previous close, daily price & percentage change, period highs/lows, trading volume, SMA 20/50 overlays, Open vs Close, and High vs Low charts.
2. **Stock Market Explorer** — Search by company name or ticker, pick from popular stocks, choose global exchange suffixes (`.NS`, `.BO`, `.L`, `.TO`, `.DE`, etc.), select date ranges and intervals (`1d`, `1wk`, `1mo`), and export historical CSV.
3. **Historical Stock Analysis** — Date-filtered OHLCV + Adjusted Close ledger, interactive Plotly Candlestick chart with volume subplot, closing price line chart, volume bars, and SMA/EMA overlays.
4. **RNN Model Training** — Genuine TensorFlow/Keras `SimpleRNN` (with optional `LSTM` comparison benchmark), configurable lookback window (default 60 days), 80/20 chronological split, train-only `MinMaxScaler`, Adam + MSE, live epoch loss progress, and `.keras` persistence.
5. **Stock Price Prediction** — Recursive multi-step future forecasting strictly from historical prices (never leaking future inputs), historical test overlay, uncertainty cone, and CSV forecast export.
6. **Model Performance** — MAE, MSE, RMSE, R², zero-safe MAPE, directional accuracy, Actual vs Predicted chart, training/validation loss curves, Matplotlib residual diagnostics, and downloadable CSV/Markdown reports.
7. **About Project** — Architecture breakdown, anti-leakage pipeline documentation, and risk notice.

---

## Project Structure

```text
stock_price_prediction/
├── app.py
├── requirements.txt
├── README.md
├── config.py
├── .streamlit/
│   └── config.toml
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Stock_Explorer.py
│   ├── 3_Historical_Analysis.py
│   ├── 4_RNN_Training.py
│   ├── 5_Prediction.py
│   ├── 6_Model_Performance.py
│   └── 7_About_Project.py
├── models/
│   ├── saved_model.keras
│   ├── scaler.pkl
│   └── model_metadata.json
├── utils/
│   ├── data_fetcher.py
│   ├── preprocessing.py
│   ├── rnn_model.py
│   ├── prediction.py
│   ├── evaluation.py
│   ├── charts.py
│   └── ui.py
└── assets/
    └── style.css
```

---

## Local Installation & Running

```bash
cd stock_price_prediction
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## GitHub & Streamlit Community Cloud Deployment

1. **Push to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Stock Price Prediction Using RNN"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. **Deploy on Streamlit Community Cloud**:
   - Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
   - Click **New app**.
   - Select your repository, branch (`main`), and set **Main file path** to `stock_price_prediction/app.py` (or `app.py` if `stock_price_prediction/` is the repo root).
   - Ensure **Python version** is `3.10` or `3.11` / `3.12` / `3.13` in Advanced Settings.
   - Click **Deploy**. Streamlit Community Cloud automatically installs `requirements.txt` and serves the app.

---

## Disclaimer

This application is built for educational, analytical, and machine-learning demonstration purposes. Predicted prices from Recurrent Neural Networks are statistical estimates derived from historical price sequences and are **not** guaranteed future prices or financial advice.
