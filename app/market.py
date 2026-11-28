"""Market data and fundamentals from Yahoo Finance (via yfinance)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:                 # keep each exchange's own trading date,
        idx = idx.tz_localize(None)        # exactly as in the frozen training data
    df.index = idx.normalize()
    df.index.name = "Date"
    return df[~df.index.duplicated(keep="last")]


def _drop_incomplete_nse_bar(df: pd.DataFrame) -> pd.DataFrame:
    """During NSE trading hours today's daily bar is still forming. Training
    used completed days only, so drop it until 15:45 IST."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 45):
        return df.iloc[:-1]
    return df


def history(ticker: str, period: str = "2y", nse: bool = True) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f"No price history returned for {ticker}")
    df = _flatten(df)
    return _drop_incomplete_nse_bar(df) if nse else df


def context(key: str, period: str = "5y") -> dict:
    """Live versions of every context series used by the models (same names as
    common.data.load_external). Missing series are simply left out."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import config as C
    ext = {}
    for name, t in C.MARKET_TICKERS.items():
        try:
            ext[name] = history(t, period, nse=True)
        except Exception:
            pass
    for name, t in C.GLOBAL_TICKERS.items():
        try:
            ext[name] = history(t, period, nse=False)
        except Exception:
            pass
    try:
        ext["sector"] = history(C.SECTOR_INDEX[key], period, nse=True)
    except Exception:
        pass
    peers = []
    for t in C.PEERS[key]:
        try:
            peers.append(history(t, period, nse=True))
        except Exception:
            pass
    ext["peers"] = peers
    return ext


def live_quote(ticker: str) -> dict:
    """Latest traded price (Yahoo's NSE feed is delayed by about 15 minutes)."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    q = {}
    try:
        fi = t.fast_info
        q = {"price": float(fi["last_price"]), "prev_close": float(fi["previous_close"]),
             "day_high": float(fi["day_high"]), "day_low": float(fi["day_low"]),
             "volume": float(fi.get("last_volume") or np.nan)}
    except Exception:
        pass
    if not q or not np.isfinite(q.get("price", np.nan)):
        intraday = t.history(period="1d", interval="1m")
        daily = t.history(period="5d", interval="1d")
        q = {"price": float(intraday["Close"].iloc[-1]),
             "prev_close": float(daily["Close"].iloc[-2]),
             "day_high": float(intraday["High"].max()), "day_low": float(intraday["Low"].min()),
             "volume": float(intraday["Volume"].sum())}
    q["change"] = q["price"] - q["prev_close"]
    q["change_pct"] = q["change"] / q["prev_close"] * 100
    try:
        intraday = t.history(period="1d", interval="5m")
        q["intraday"] = intraday["Close"] if not intraday.empty else None
        q["as_of"] = (intraday.index[-1].tz_convert("Asia/Kolkata").strftime("%d %b %Y, %H:%M IST")
                      if not intraday.empty else None)
    except Exception:
        q["intraday"], q["as_of"] = None, None
    return q


FUNDAMENTAL_FIELDS = [
    ("marketCap", "Market cap", "inr_cr"),
    ("trailingPE", "P/E (TTM)", "x"), ("forwardPE", "Forward P/E", "x"),
    ("priceToBook", "P/B", "x"), ("trailingEps", "EPS (TTM, ₹)", "num"),
    ("returnOnEquity", "ROE", "pct"), ("returnOnAssets", "ROA", "pct"),
    ("debtToEquity", "Debt / equity (%)", "num"), ("profitMargins", "Net margin", "pct"),
    ("operatingMargins", "Operating margin", "pct"), ("revenueGrowth", "Revenue growth (YoY)", "pct"),
    ("earningsGrowth", "Earnings growth (YoY)", "pct"), ("dividendYield", "Dividend yield", "divy"),
    ("payoutRatio", "Payout ratio", "pct"), ("beta", "Beta", "num"),
    ("bookValue", "Book value / share (₹)", "num"),
    ("fiftyTwoWeekHigh", "52-week high (₹)", "num"), ("fiftyTwoWeekLow", "52-week low (₹)", "num"),
]


def _fmt(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    try:
        v = float(v)
    except Exception:
        return str(v)
    if kind == "inr_cr":
        return f"₹{v / 1e7:,.0f} Cr"
    if kind == "pct":
        return f"{v * 100:.2f}%"
    if kind == "divy":            # yfinance has returned this both as a fraction and as %
        return f"{v:.2f}%" if v > 1 else f"{v * 100:.2f}%"
    if kind == "x":
        return f"{v:.2f}×"
    return f"{v:,.2f}"


def fundamentals(ticker: str) -> dict:
    import yfinance as yf
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    table = pd.DataFrame([{"Metric": lab, "Value": _fmt(info.get(k), kind)}
                          for k, lab, kind in FUNDAMENTAL_FIELDS])
    out = {"table": table, "info": info,
           "name": info.get("longName") or info.get("shortName") or ticker,
           "sector": info.get("sector"), "industry": info.get("industry"),
           "summary": info.get("longBusinessSummary")}
    for attr, key in (("income_stmt", "annual"), ("quarterly_income_stmt", "quarterly")):
        try:
            stmt = getattr(t, attr)
            rows = {}
            for name in ("Total Revenue", "Net Income", "Operating Income", "EBITDA"):
                if stmt is not None and name in stmt.index:
                    rows[name] = stmt.loc[name]
            fin = pd.DataFrame(rows).sort_index()
            fin.index = pd.to_datetime(fin.index)
            out[key] = fin / 1e7                  # rupees -> crore
        except Exception:
            out[key] = pd.DataFrame()
    return out
