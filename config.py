"""Central configuration and constants for the Stock Price Prediction RNN platform."""

from pathlib import Path

# Base paths (portable across local OS and Streamlit Community Cloud)
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
STYLE_PATH = ASSETS_DIR / "style.css"
DEFAULT_MODEL_PATH = MODELS_DIR / "saved_model.keras"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_SCALER_PATH = MODELS_DIR / "scaler.pkl"

# Ensure models directory exists
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Application identity
APP_TITLE = "Stock Price Prediction Using RNN"
APP_SUBTITLE = "Quantitative Deep Learning & Market Analytics Terminal"
APP_ICON = "📈"

# Default market selection
DEFAULT_TICKER = "AAPL"
DEFAULT_PERIOD = "2y"
DEFAULT_INTERVAL = "1d"

# Curated popular tickers across sectors and exchanges
POPULAR_STOCKS = {
    "Apple Inc. (AAPL)": "AAPL",
    "Microsoft Corp. (MSFT)": "MSFT",
    "NVIDIA Corp. (NVDA)": "NVDA",
    "Alphabet Inc. (GOOGL)": "GOOGL",
    "Amazon.com Inc. (AMZN)": "AMZN",
    "Tesla Inc. (TSLA)": "TSLA",
    "Meta Platforms (META)": "META",
    "JPMorgan Chase (JPM)": "JPM",
    "Netflix Inc. (NFLX)": "NFLX",
    "Reliance Industries (RELIANCE.NS)": "RELIANCE.NS",
    "Tata Consultancy Services (TCS.NS)": "TCS.NS",
    "S&P 500 ETF (SPY)": "SPY",
}

# Supported stock exchanges and Yahoo Finance suffixes
EXCHANGES = {
    "US (NASDAQ / NYSE)": "",
    "India - NSE (.NS)": ".NS",
    "India - BSE (.BO)": ".BO",
    "UK - London (.L)": ".L",
    "Canada - Toronto (.TO)": ".TO",
    "Germany - XETRA (.DE)": ".DE",
    "Japan - Tokyo (.T)": ".T",
    "Hong Kong (.HK)": ".HK",
}

# Historical data period & interval options
PERIOD_OPTIONS = {
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
    "10 Years": "10y",
    "Max Available": "max",
}

INTERVAL_OPTIONS = {
    "Daily (1d)": "1d",
    "Weekly (1wk)": "1wk",
    "Monthly (1mo)": "1mo",
}

# Default RNN model hyperparameters
DEFAULT_LOOKBACK = 60
DEFAULT_TRAIN_SPLIT = 0.80
DEFAULT_EPOCHS = 35
DEFAULT_BATCH_SIZE = 16
DEFAULT_RNN_UNITS = 64
DEFAULT_DROPOUT = 0.15
DEFAULT_LEARNING_RATE = 0.002
MIN_TRAINING_ROWS = 120

# Theme palette (Bloomberg Terminal + Modern Fintech Dark)
COLORS = {
    "bg_primary": "#060913",
    "bg_secondary": "#0B1120",
    "bg_card": "rgba(17, 24, 39, 0.72)",
    "border": "rgba(148, 163, 184, 0.16)",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "emerald": "#10B981",
    "emerald_bright": "#00E676",
    "red": "#EF4444",
    "red_bright": "#FF5252",
    "cyan": "#38BDF8",
    "amber": "#F59E0B",
    "violet": "#A78BFA",
    "grid": "rgba(148, 163, 184, 0.08)",
}
