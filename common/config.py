"""
Central configuration for the whole project (version 2).

Every notebook and the Streamlit app read their settings from here, so all
models are trained and evaluated under exactly the same conditions.
"""
import os as _os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EXT_DIR = DATA_DIR / "raw" / "external"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PRED_DIR = RESULTS_DIR / "predictions"
PLOTS_DIR = RESULTS_DIR / "plots"
SUMMARY_DIR = RESULTS_DIR / "summaries"
TABLES_DIR = RESULTS_DIR / "tables"

for _d in (RAW_DIR, EXT_DIR, PROCESSED_DIR, MODELS_DIR, METRICS_DIR, PRED_DIR,
           PLOTS_DIR, SUMMARY_DIR, TABLES_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:          # read-only file system (e.g. some hosted dashboards)
        pass

# --------------------------------------------------------------------------
# Stocks and context data
# --------------------------------------------------------------------------
STOCKS = {
    "RELIANCE": "RELIANCE.NS",   # Reliance Industries
    "HDFCBANK": "HDFCBANK.NS",   # HDFC Bank (HDFC Ltd merged into it in July 2023)
}
STOCK_NAMES = {
    "RELIANCE": "Reliance Industries Ltd.",
    "HDFCBANK": "HDFC Bank Ltd.",
}

# Sector index per stock. If a sector index cannot be downloaded or starts
# too late, an equal-weight index of the peers below is used instead.
SECTOR_INDEX = {
    "RELIANCE": "^CNXENERGY",    # Nifty Energy
    "HDFCBANK": "^NSEBANK",      # Nifty Bank
}
PEERS = {
    "RELIANCE": ["ONGC.NS", "BPCL.NS", "IOC.NS"],
    "HDFCBANK": ["ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS"],
}
# Indian market series: available at the NSE close of the same day.
MARKET_TICKERS = {"nifty": "^NSEI", "vix": "^INDIAVIX"}
# Foreign / 24-hour series: their day-t close happens AFTER the NSE close of
# day t, so at an NSE anchor date t only values from dates strictly before t
# are used (lagged one day).
GLOBAL_TICKERS = {"spx": "^GSPC", "ndx": "^IXIC", "n225": "^N225", "hsi": "^HSI",
                  "usdinr": "INR=X", "brent": "BZ=F"}

# --------------------------------------------------------------------------
# Study period
# --------------------------------------------------------------------------
# Data starts in 2008 so that 1-year indicators and the longest input window
# are warmed up by 2010; the first forecast anchors fall in 2010.
START_DATE = "2008-01-01"
END_DATE = "2026-10-31"          # inclusive end of the study period
# Optional later start of the TRAINING period (None = use all history).
# If changed, choose it on the VALIDATION set, never on the test set.
TRAIN_START = None

# --------------------------------------------------------------------------
# Problem definition
# --------------------------------------------------------------------------
HORIZONS = [1, 5, 21, 63]        # trading days: 1 day, 1 week, 1 month, 3 months
HORIZON_LABELS = {1: "1 day", 5: "1 week", 21: "1 month", 63: "3 months"}
MAX_H = max(HORIZONS)
LOOKBACK = 120                   # default input window
LOOKBACK_CHOICES = [60, 120, 250]
MAX_LOOKBACK = max(LOOKBACK_CHOICES)
FEATURE_SET = "full"             # "full" (all groups) or "base" (stock's own data only)

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15                  # test = remaining 0.15
# Splits are defined by DATE (identical for all stocks). A gap of MAX_H trading
# days separates consecutive splits so no target window crosses a boundary.

# Direction labels: moves smaller than DEADZONE x (train std of that
# horizon's return) are too small to call and are ignored by the direction
# loss. Accuracy is still reported on ALL days, and separately on larger moves.
DEADZONE = 0.10
QUANTILES = (0.10, 0.90)         # 80% price range from the range head

# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
SEEDS = [42, 7, 123, 2024, 31337]
MAX_EPOCHS = 150
PATIENCE = 15
LR_PATIENCE = 5
GRAD_CLIP = 1.0

N_TRIALS = 20                    # identical tuning budget for every model
TUNE_MAX_EPOCHS = 50
TUNE_PATIENCE = 8
TUNE_TIMEOUT_SEC = 15 * 60
TUNE_SEED = 42

# Reuse saved results. With REUSE_SAVED on (the default) a notebook that finds
# the saved outputs of a model (results/metrics, results/predictions and
# models/<model>/<STOCK>/) loads and displays them instead of training again,
# and the baseline notebook does the same. Set the environment variable
# REUSE_SAVED=0 (before importing common) to force retraining from scratch.
REUSE_SAVED = _os.environ.get("REUSE_SAVED", "1") != "0"

FAST_MODE = _os.environ.get("FAST_MODE", "0") == "1"
if FAST_MODE:                    # dry run only: NEVER report these numbers
    REUSE_SAVED = False          # a dry run always trains (tiny budget)
    SEEDS = SEEDS[:2]
    MAX_EPOCHS = 6
    PATIENCE = 3
    N_TRIALS = 2
    TUNE_MAX_EPOCHS = 3
    TUNE_PATIENCE = 2
    TUNE_TIMEOUT_SEC = 120
    LOOKBACK_CHOICES = [60]
    LOOKBACK = 60

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
MODEL_NAMES = {
    "lstm": "LSTM",
    "gru": "GRU",
    "bilstm": "BiLSTM",
    "bigru": "BiGRU",
    "cnn_lstm": "CNN-LSTM",
    "cnn_gru": "CNN-GRU",
    "tst": "TST",
    "trans_bilstm": "Transformer-BiLSTM",
    "trans_bigru": "Transformer-BiGRU",
    "mamba": "Mamba",
    "attn_mamba": "Attention-Mamba",
}
SHORT_NAMES = dict(MODEL_NAMES)
PROPOSED_MODEL = "attn_mamba"     # highlighted in the comparison figures and the dashboard
BASELINE_NAMES = {
    "naive": "Naive (random walk)",
    "drift": "Drift",
    "trend": "Trend (SMA200)",
    "momentum": "Momentum",
    "arima": "ARIMA",
    "linear": "Linear (ridge + logistic)",
}

LATENCY_RUNS = 100
LATENCY_WARMUP = 10
