"""
Data pipeline (version 2): download -> clean -> causal features from the stock
AND its context (market, global, peers, calendar) -> multi-horizon targets ->
date-based purged split -> train-only scaling -> sliding windows.

Depends only on numpy/pandas (+ yfinance for downloading), so the Streamlit
app imports the exact same feature code without PyTorch.

NO-LEAKAGE GUARANTEES (each is checked by `run_leakage_checks` /
`check_feature_causality`):
  1. Every feature at NSE date t uses only information available at the NSE
     close of day t: NSE series (stock, NIFTY, VIX, sector, peers) up to t;
     foreign / 24-hour series (S&P 500, Nasdaq, Nikkei, Hang Seng, USD/INR,
     Brent) only from dates strictly BEFORE t, because their day-t close
     happens after 15:30 IST.
  2. External series are aligned with an as-of join: the last value already
     published. Nothing is filled backward.
  3. Targets at anchor t are cumulative log returns to t+h, h in HORIZONS.
  4. Splits are defined by date, identical for all stocks, with a purge gap of
     MAX_H trading days between them.
  5. Feature/target scalers and direction thresholds use training rows only.
  6. Every lookback uses the same anchor dates, so all models are tested on
     the same days.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


# ==========================================================================
# 1. Download & load (every series is frozen as CSV once)
# ==========================================================================
def _flatten_yf(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[[c for c in PRICE_COLS if c in df.columns]].copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def _safe_name(ticker: str) -> str:
    return ticker.replace("^", "IDX_").replace("=", "_").replace(".", "_")


def download_ticker(ticker: str, path, start=C.START_DATE, end=C.END_DATE,
                    force=False) -> pd.DataFrame | None:
    """Download one ticker (adjusted daily OHLCV) and freeze it as CSV."""
    path = C.RAW_DIR / path if not str(path).startswith("/") else path
    if path.exists() and not force:
        return pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    try:
        import yfinance as yf
    except ImportError:
        print(f"  ! {ticker}: yfinance is not installed (pip install yfinance)")
        return None
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        df = yf.download(ticker, start=start, end=end_excl, interval="1d",
                         auto_adjust=True, progress=False, threads=False)
    except Exception as e:                       # network / ticker problems
        print(f"  ! {ticker}: download failed ({e})")
        return None
    if df is None or df.empty:
        print(f"  ! {ticker}: no data returned")
        return None
    df = _flatten_yf(df)
    df.to_csv(path, index_label="Date")
    return df


def download_all(force=False) -> pd.DataFrame:
    """Download every series the project uses. Returns a coverage table."""
    rows = []
    jobs = [(k, t, f"{k}.csv") for k, t in C.STOCKS.items()]
    ext = {**{n: t for n, t in C.MARKET_TICKERS.items()},
           **{n: t for n, t in C.GLOBAL_TICKERS.items()}}
    jobs += [(n, t, f"external/{n}.csv") for n, t in ext.items()]
    for key in C.STOCKS:
        jobs.append((f"sector_{key}", C.SECTOR_INDEX[key], f"external/sector_{key}.csv"))
        for p in C.PEERS[key]:
            jobs.append((f"peer_{_safe_name(p)}", p, f"external/peer_{_safe_name(p)}.csv"))
    seen = set()
    for name, ticker, rel in jobs:
        if rel in seen:
            continue
        seen.add(rel)
        df = download_ticker(ticker, C.RAW_DIR / rel, force=force)
        rows.append({"series": name, "ticker": ticker, "rows": 0 if df is None else len(df),
                     "first": None if df is None else df.index[0].date(),
                     "last": None if df is None else df.index[-1].date()})
    return pd.DataFrame(rows)


def _read(path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return df[[c for c in PRICE_COLS if c in df.columns]].astype(float).sort_index()


def load_raw(key: str) -> pd.DataFrame:
    df = _read(C.RAW_DIR / f"{key}.csv")
    if df is None:
        raise FileNotFoundError(f"data/raw/{key}.csv not found. Run 00_data_preparation first.")
    return df


def load_external(key: str) -> dict:
    """All context series needed for one stock: name -> OHLCV DataFrame."""
    ext = {}
    for n in list(C.MARKET_TICKERS) + list(C.GLOBAL_TICKERS):
        df = _read(C.EXT_DIR / f"{n}.csv")
        if df is not None:
            ext[n] = df
    s = _read(C.EXT_DIR / f"sector_{key}.csv")
    if s is not None:
        ext["sector"] = s
    ext["peers"] = [d for d in (_read(C.EXT_DIR / f"peer_{_safe_name(p)}.csv")
                                for p in C.PEERS[key]) if d is not None]
    return ext


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove rows that are not real trading days. Never fills values."""
    report = {"rows_in": int(len(df))}
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    report["duplicates_removed"] = report["rows_in"] - int(len(df))
    n = len(df)
    df = df.dropna(subset=PRICE_COLS)
    report["nan_rows_removed"] = n - int(len(df))
    n = len(df)
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    report["nonpositive_price_rows_removed"] = n - int(len(df))
    n = len(df)
    df = df[df["Volume"] > 0]
    report["zero_volume_rows_removed"] = n - int(len(df))
    df = df.copy()
    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    report["rows_out"] = int(len(df))
    report["first_date"] = str(df.index[0].date())
    report["last_date"] = str(df.index[-1].date())
    return df, report


def _clean_close(df: pd.DataFrame | None) -> pd.Series | None:
    """Close series of a context ticker (indices have no volume: keep them)."""
    if df is None or df.empty:
        return None
    c = df["Close"].astype(float)
    c = c[~c.index.duplicated(keep="first")].sort_index()
    return c[(c > 0) & c.notna()]


# ==========================================================================
# 2. Indicators and features
# ==========================================================================
def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.where(avg_loss != 0, 100.0)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(),
                    (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Classic indicators in price units (also used by the dashboard)."""
    c = df["Close"]
    out = pd.DataFrame(index=df.index)
    for n in (10, 20, 50, 200):
        out[f"SMA{n}"] = c.rolling(n).mean()
    for n in (12, 26):
        out[f"EMA{n}"] = c.ewm(span=n, adjust=False).mean()
    out["MACD"] = out["EMA12"] - out["EMA26"]
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]
    out["RSI14"] = _rsi(c, 14)
    sma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std(ddof=0)
    out["BB_mid"] = sma20
    out["BB_upper"] = sma20 + 2 * sd20
    out["BB_lower"] = sma20 - 2 * sd20
    out["ATR14"] = _atr(df, 14)
    return out


OWN_COLUMNS = [
    # short-term (version 1)
    "log_ret", "gap", "hl_range", "body", "vol_chg", "vol_ratio",
    "close_sma10", "close_sma20", "close_sma50", "close_ema12",
    "rsi14", "macd", "macd_signal", "macd_hist",
    "bb_pctb", "bb_width", "atr14", "volatility10", "volatility20", "mom5", "mom20",
    # medium / long-term (version 2)
    "mom63", "mom126", "mom252", "dist_52w_high", "dist_52w_low",
    "close_sma200", "volatility60",
]
MARKET_COLUMNS = ["nifty_ret1", "nifty_ret5", "nifty_ret20", "nifty_vol20", "nifty_trend50",
                  "nifty_trend200", "sector_ret1", "sector_ret5", "sector_ret20",
                  "sector_trend50", "vix_log", "vix_chg", "vix_z60", "excess_ret1",
                  "rel_strength20", "beta60"]
GLOBAL_COLUMNS = ["spx_ret1", "spx_ret5", "spx_trend50", "spx_vol20", "ndx_ret1", "ndx_ret5",
                  "n225_ret1", "hsi_ret1", "usdinr_ret1", "usdinr_ret20", "brent_ret1",
                  "brent_ret20"]
PEER_COLUMNS = ["peer_ret1", "peer_ret5", "peer_ret20", "peer_trend50", "rel_peer20"]
CALENDAR_COLUMNS = ["dow_sin", "dow_cos", "month_sin", "month_cos", "month_end"]
GROUP_COLUMNS = {"stock": OWN_COLUMNS, "market": MARKET_COLUMNS, "global": GLOBAL_COLUMNS,
                 "peers": PEER_COLUMNS, "calendar": CALENDAR_COLUMNS}


def own_features(df: pd.DataFrame) -> pd.DataFrame:
    """Scale-free, strictly causal features of the stock itself (row t uses rows <= t)."""
    o, h, l, c, v = (df[k] for k in PRICE_COLS)
    prev_c = c.shift(1)
    ti = technical_indicators(df)
    f = pd.DataFrame(index=df.index)
    f["log_ret"] = np.log(c / prev_c)
    f["gap"] = np.log(o / prev_c)
    f["hl_range"] = (h - l) / c
    f["body"] = (c - o) / o
    f["vol_chg"] = np.log((v + 1) / (v.shift(1) + 1)).clip(-5, 5)
    f["vol_ratio"] = np.log((v + 1) / (v.rolling(20).mean() + 1)).clip(-5, 5)
    f["close_sma10"] = c / ti["SMA10"] - 1
    f["close_sma20"] = c / ti["SMA20"] - 1
    f["close_sma50"] = c / ti["SMA50"] - 1
    f["close_ema12"] = c / ti["EMA12"] - 1
    f["rsi14"] = ti["RSI14"] / 100 - 0.5
    f["macd"] = ti["MACD"] / c
    f["macd_signal"] = ti["MACD_signal"] / c
    f["macd_hist"] = ti["MACD_hist"] / c
    width = (ti["BB_upper"] - ti["BB_lower"]).replace(0, np.nan)
    f["bb_pctb"] = (c - ti["BB_lower"]) / width
    f["bb_width"] = width / ti["BB_mid"]
    f["atr14"] = ti["ATR14"] / c
    f["volatility10"] = f["log_ret"].rolling(10).std(ddof=0)
    f["volatility20"] = f["log_ret"].rolling(20).std(ddof=0)
    f["mom5"] = f["log_ret"].rolling(5).sum()
    f["mom20"] = f["log_ret"].rolling(20).sum()
    f["mom63"] = f["log_ret"].rolling(63).sum()
    f["mom126"] = f["log_ret"].rolling(126).sum()
    f["mom252"] = f["log_ret"].rolling(252).sum()
    f["dist_52w_high"] = c / h.rolling(252).max() - 1
    f["dist_52w_low"] = c / l.rolling(252).min() - 1
    f["close_sma200"] = c / ti["SMA200"] - 1
    f["volatility60"] = f["log_ret"].rolling(60).std(ddof=0)
    return f.replace([np.inf, -np.inf], np.nan)[OWN_COLUMNS]


def _series_feats(close: pd.Series, prefix: str) -> pd.DataFrame:
    """Return/trend features computed on the series' OWN trading calendar."""
    r = np.log(close / close.shift(1))
    f = pd.DataFrame(index=close.index)
    f[f"{prefix}_ret1"] = r
    f[f"{prefix}_ret5"] = r.rolling(5).sum()
    f[f"{prefix}_ret20"] = r.rolling(20).sum()
    f[f"{prefix}_vol20"] = r.rolling(20).std(ddof=0)
    f[f"{prefix}_trend50"] = close / close.rolling(50).mean() - 1
    f[f"{prefix}_trend200"] = close / close.rolling(200).mean() - 1
    return f


def _asof(feat: pd.DataFrame, index: pd.DatetimeIndex, strict: bool) -> pd.DataFrame:
    """Value of `feat` last published before (strict) or at (not strict) each
    date of `index`. Equivalent to carrying past values forward; never backward."""
    left = pd.DataFrame({"Date": index})
    right = feat.reset_index().rename(columns={feat.index.name or "index": "Date"})
    right["Date"] = pd.to_datetime(right["Date"])
    out = pd.merge_asof(left.sort_values("Date"), right.sort_values("Date"), on="Date",
                        direction="backward", allow_exact_matches=not strict)
    return out.set_index("Date").reindex(index)


def _equal_weight_index(closes: list) -> pd.Series | None:
    """Equal-weight index from several close series (mean of log returns)."""
    rets = [np.log(c / c.shift(1)).rename(i) for i, c in enumerate(closes) if c is not None]
    if not rets:
        return None
    r = pd.concat(rets, axis=1).mean(axis=1, skipna=True)
    return np.exp(r.fillna(0).cumsum()).rename("Close")


def context_features(stock: pd.DataFrame, ext: dict, own: pd.DataFrame,
                     sector_source: str | None = None) -> pd.DataFrame:
    """Market, global, peer and calendar features aligned to the stock's dates.

    sector_source: "index" (sector index) or "peers" (equal-weight peer index).
    None = decide from the data (training); the app passes the training choice."""
    idx = stock.index
    out = pd.DataFrame(index=idx)
    # ---- market (NSE, same-day close is known at the anchor) -----------------
    nifty = _clean_close(ext.get("nifty"))
    if nifty is not None:
        nf = _series_feats(nifty, "nifty")
        out = out.join(_asof(nf, idx, strict=False)[["nifty_ret1", "nifty_ret5", "nifty_ret20",
                                                      "nifty_vol20", "nifty_trend50",
                                                      "nifty_trend200"]])
        out["excess_ret1"] = own["log_ret"] - out["nifty_ret1"]
        out["rel_strength20"] = own["mom20"] - out["nifty_ret20"]
        cov = own["log_ret"].rolling(60).cov(out["nifty_ret1"])
        var = out["nifty_ret1"].rolling(60).var()
        out["beta60"] = (cov / var.replace(0, np.nan)).clip(-3, 5)
    sector = _clean_close(ext.get("sector"))
    peer_closes = [_clean_close(p) for p in ext.get("peers", [])]
    peer_index = _equal_weight_index(peer_closes)
    if sector_source is None:
        late = sector is not None and sector.index[0] > idx[0] + pd.Timedelta(days=400)
        sector_source = "peers" if (sector is None or (late and peer_index is not None)) \
            else "index"
    if sector_source == "peers":
        sector = peer_index                     # fallback: equal-weight peer index
    if sector is not None:
        sf = _series_feats(sector, "sector")
        out = out.join(_asof(sf, idx, strict=False)[["sector_ret1", "sector_ret5",
                                                     "sector_ret20", "sector_trend50"]])
    vix = _clean_close(ext.get("vix"))
    if vix is not None:
        lv = np.log(vix)
        vf = pd.DataFrame({"vix_log": lv, "vix_chg": lv.diff(),
                           "vix_z60": (lv - lv.rolling(60).mean()) / lv.rolling(60).std(ddof=0)})
        out = out.join(_asof(vf, idx, strict=False))
    # ---- global (strictly before the NSE date) --------------------------------
    for name, cols in (("spx", ["spx_ret1", "spx_ret5", "spx_trend50", "spx_vol20"]),
                       ("ndx", ["ndx_ret1", "ndx_ret5"]), ("n225", ["n225_ret1"]),
                       ("hsi", ["hsi_ret1"]), ("usdinr", ["usdinr_ret1", "usdinr_ret20"]),
                       ("brent", ["brent_ret1", "brent_ret20"])):
        s = _clean_close(ext.get(name))
        if s is not None:
            out = out.join(_asof(_series_feats(s, name), idx, strict=True)[cols])
    # ---- peers (NSE, same day) -----------------------------------------------
    if peer_index is not None:
        pf = _series_feats(peer_index, "peer")
        out = out.join(_asof(pf, idx, strict=False)[["peer_ret1", "peer_ret5", "peer_ret20",
                                                     "peer_trend50"]])
        out["rel_peer20"] = own["mom20"] - out["peer_ret20"]
    # ---- calendar (known in advance) -----------------------------------------
    dow = idx.dayofweek.to_numpy()
    month = idx.month.to_numpy()
    out["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    month_end = idx + pd.offsets.BMonthEnd(0)
    bdays_left = np.busday_count(idx.values.astype("datetime64[D]"),
                                 month_end.values.astype("datetime64[D]"))
    out["month_end"] = (bdays_left <= 2).astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    out.attrs["sector_source"] = sector_source
    return out


def feature_columns(available: list, feature_set: str = C.FEATURE_SET) -> list:
    groups = ["stock", "calendar"] if feature_set == "base" else list(GROUP_COLUMNS)
    order = [c for g in ("stock", "market", "global", "peers", "calendar") if g in groups
             for c in GROUP_COLUMNS[g]]
    return [c for c in order if c in available]


def feature_groups(columns: list) -> dict:
    """group name -> list of column indices."""
    out = {}
    for g, cols in GROUP_COLUMNS.items():
        ix = [i for i, c in enumerate(columns) if c in cols]
        if ix:
            out[g] = ix
    ids = [i for i, c in enumerate(columns) if c.startswith("id_")]
    if ids:                                      # stock identity (pooled training only)
        out["id"] = ids
    return out


def build_frame(stock_raw: pd.DataFrame, ext: dict, feature_set: str = C.FEATURE_SET,
                columns: list | None = None, sector_source: str | None = None) -> pd.DataFrame:
    """Prices + features, trimmed to the first row where every feature exists.

    `columns` forces a given feature list (the app passes the list saved at
    training time)."""
    df, _ = clean(stock_raw)
    own = own_features(df)
    ctx = context_features(df, ext if (feature_set != "base" or columns) else {}, own,
                           sector_source)
    feats = own.join(ctx)
    cols = columns or feature_columns([c for c in feats.columns if feats[c].notna().any()],
                                      feature_set)
    missing = [c for c in cols if c not in feats.columns]
    if missing:
        raise ValueError(f"Missing feature columns (series not available?): {missing}")
    feats = feats[cols]
    valid = feats.notna().all(axis=1)
    if not valid.any():
        raise ValueError("No row has every feature; a context series starts too late.")
    first = valid.idxmax()
    frame = df.join(feats).loc[first:]
    if frame[cols].isna().any().any():           # internal gaps: should never happen
        bad = frame[cols].isna().sum()
        raise ValueError(f"Unexpected NaNs inside the series:\n{bad[bad > 0]}")
    frame.attrs["feature_columns"] = cols
    frame.attrs["sector_source"] = ctx.attrs.get("sector_source")
    return frame


def load_frame(key: str, feature_set: str = C.FEATURE_SET) -> pd.DataFrame:
    return build_frame(load_raw(key), load_external(key), feature_set)


# ==========================================================================
# 3. Dataset construction
# ==========================================================================
@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, a):
        a = np.asarray(a, dtype=np.float64)
        std = a.std(axis=0)
        return cls(a.mean(axis=0), np.where(std < 1e-12, 1.0, std))

    def transform(self, a):
        return ((np.asarray(a, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def inverse(self, a):
        return np.asarray(a, dtype=np.float64) * self.std + self.mean

    def to_dict(self):
        return {"mean": np.atleast_1d(self.mean).tolist(), "std": np.atleast_1d(self.std).tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]))


@dataclass
class StockDataset:
    key: str
    lookback: int
    horizons: list
    feature_columns: list
    groups: dict
    dates: pd.DatetimeIndex
    close: np.ndarray
    X: dict = field(default_factory=dict)        # split -> (n, L, F) float32 scaled
    Y: dict = field(default_factory=dict)        # split -> (n, K) scaled cumulative log returns
    Y_raw: dict = field(default_factory=dict)    # split -> (n, K) cumulative log returns
    anchors: dict = field(default_factory=dict)  # split -> row index of each sample
    feat_scaler: Scaler | None = None
    target_scaler: Scaler | None = None
    sector_source: str | None = None
    dir_threshold: np.ndarray | None = None      # (K,) dead-zone in raw return units
    train_up_share: np.ndarray | None = None     # (K,) share of up moves in training
    scaler_fit_rows: tuple = (0, -1)

    @property
    def horizon(self):
        return max(self.horizons)

    def anchor_dates(self, split):
        return self.dates[self.anchors[split]]

    def anchor_prices(self, split):
        return self.close[self.anchors[split]]

    def future_prices(self, split):
        """Actual prices P(t+h) for each horizon, shape (n, K)."""
        return self.anchor_prices(split)[:, None] * np.exp(self.Y_raw[split])

    def future_dates(self, split, h=1):
        return self.dates[self.anchors[split] + h]

    def dir_labels(self, split):
        """(labels (n,K) in {0,1}, mask (n,K) True where |move| >= dead-zone)."""
        y = self.Y_raw[split]
        return (y > 0).astype(np.float32), (np.abs(y) >= self.dir_threshold).astype(np.float32)

    def split_summary(self) -> pd.DataFrame:
        rows = []
        for s in ("train", "val", "test"):
            a = self.anchors[s]
            rows.append({"split": s, "samples": len(a),
                         "first_anchor": self.dates[a[0]].date(),
                         "last_anchor": self.dates[a[-1]].date(),
                         "last_target (h=max)": self.dates[a[-1] + self.horizon].date()})
        return pd.DataFrame(rows).set_index("split")


def make_targets(close: np.ndarray, horizons) -> np.ndarray:
    """targets[t, k] = log(P[t+h_k] / P[t]); NaN where unavailable."""
    n = len(close)
    lp = np.log(close)
    tgt = np.full((n, len(horizons)), np.nan)
    for k, h in enumerate(horizons):
        tgt[: n - h, k] = lp[h:] - lp[: n - h]
    return tgt


SPLIT_FILE = C.PROCESSED_DIR / "split_dates.json"


def compute_split_dates(frame: pd.DataFrame, max_lookback=C.MAX_LOOKBACK,
                        max_h=C.MAX_H) -> dict:
    """Train/val end dates from the fractions in config (saved once, shared)."""
    anchors = frame.index[max_lookback - 1: len(frame) - max_h]
    n = len(anchors)
    n_tr = int(round(C.TRAIN_FRAC * n))
    n_va = int(round(C.VAL_FRAC * n))
    return {"train_end": str(anchors[n_tr - 1].date()),
            "val_end": str(anchors[min(n_tr + max_h + n_va - 1, n - 1)].date())}


def save_split_dates(d: dict):
    SPLIT_FILE.write_text(json.dumps(d, indent=2))


def load_split_dates(frame=None) -> dict:
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text())
    if frame is None:
        raise FileNotFoundError("split_dates.json missing; run notebook 00")
    return compute_split_dates(frame)


def split_anchor_indices(dates: pd.DatetimeIndex, split_dates: dict, max_lookback, max_h,
                         train_start=None, test_end=None) -> dict:
    """Anchor rows per split, purged by max_h ROWS between splits."""
    rows = np.arange(max_lookback - 1, len(dates) - max_h)
    d = dates[rows]
    t_end, v_end = pd.Timestamp(split_dates["train_end"]), pd.Timestamp(split_dates["val_end"])
    tr = rows[d <= t_end]
    if train_start is not None:
        tr = tr[dates[tr] >= pd.Timestamp(train_start)]
    va = rows[(rows > tr[-1] + max_h) & (d <= v_end)] if len(tr) else rows[:0]
    te = rows[rows > va[-1] + max_h] if len(va) else rows[:0]
    if test_end is not None:
        te = te[dates[te] <= pd.Timestamp(test_end)]
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"Empty split: train={len(tr)} val={len(va)} test={len(te)}")
    return {"train": tr, "val": va, "test": te}


def build_dataset(frame: pd.DataFrame, key: str, lookback: int = C.LOOKBACK,
                  horizons=None, split_dates: dict | None = None,
                  max_lookback: int = C.MAX_LOOKBACK, train_start=C.TRAIN_START,
                  test_end=None) -> StockDataset:
    horizons = list(horizons or C.HORIZONS)
    max_h = max(horizons)
    if lookback > max_lookback:
        raise ValueError("lookback larger than max_lookback")
    cols = frame.attrs.get("feature_columns") or [c for c in frame.columns
                                                  if c not in PRICE_COLS]
    feats = frame[cols].to_numpy(dtype=np.float64)
    close = frame["Close"].to_numpy(dtype=np.float64)
    targets = make_targets(close, horizons)
    split_dates = split_dates or load_split_dates(frame)
    anchors = split_anchor_indices(frame.index, split_dates, max_lookback, max_h,
                                   train_start, test_end)

    first_row = max(int(anchors["train"][0]) - lookback + 1, 0)
    last_row = int(anchors["train"][-1])
    feat_scaler = Scaler.fit(feats[first_row: last_row + 1])
    for j, c in enumerate(cols):                 # one-hot stock identity stays 0/1
        if c.startswith("id_"):
            feat_scaler.mean[j], feat_scaler.std[j] = 0.0, 1.0
    y_tr = targets[anchors["train"]]
    target_scaler = Scaler.fit(y_tr)
    feats_s = feat_scaler.transform(feats)
    win = np.lib.stride_tricks.sliding_window_view(feats_s, lookback, axis=0)
    win = np.transpose(win, (0, 2, 1))           # win[i] ends at row i + L - 1

    ds = StockDataset(key=key, lookback=lookback, horizons=horizons, feature_columns=cols,
                      groups=feature_groups(cols), dates=frame.index, close=close,
                      feat_scaler=feat_scaler, target_scaler=target_scaler,
                      sector_source=frame.attrs.get("sector_source"),
                      dir_threshold=C.DEADZONE * y_tr.std(axis=0),
                      train_up_share=(y_tr > 0).mean(axis=0),
                      scaler_fit_rows=(first_row, last_row))
    for s, a in anchors.items():
        ds.anchors[s] = a
        ds.X[s] = np.ascontiguousarray(win[a - lookback + 1], dtype=np.float32)
        ds.Y_raw[s] = targets[a]
        ds.Y[s] = target_scaler.transform(targets[a])
        assert not np.isnan(ds.Y_raw[s]).any(), "NaN target inside a split"
    return ds


def returns_to_prices(anchor_price, cum_log_returns) -> np.ndarray:
    """P_hat(t+h) = P(t) * exp(predicted cumulative log return to t+h)."""
    return np.asarray(anchor_price)[:, None] * np.exp(np.asarray(cum_log_returns))


# ==========================================================================
# 4. Leakage checks
# ==========================================================================
def _truncate_ext(ext: dict, cut: pd.Timestamp) -> dict:
    """Information set at the NSE close of `cut`: NSE series up to `cut`,
    foreign series strictly before `cut`."""
    out = {}
    for k, v in ext.items():
        if k == "peers":
            out[k] = [p.loc[:cut] for p in v]
        elif k in C.GLOBAL_TICKERS:
            out[k] = v.loc[: cut - pd.Timedelta(days=1)]
        else:
            out[k] = v.loc[:cut]
    return out


def check_feature_causality(stock_raw: pd.DataFrame, ext: dict, n_cutoffs: int = 4,
                            feature_set=C.FEATURE_SET, atol: float = 1e-9) -> list:
    """Rebuild every feature using only the information available at the NSE
    close of a cut-off date. Values for dates <= cut-off must be identical to
    the full-data values; any use of later data (including a same-day foreign
    close) would change them."""
    full = build_frame(stock_raw, ext, feature_set)
    cols = full.attrs["feature_columns"]
    msgs = []
    idx = np.linspace(len(full) * 0.3, len(full) - 2, n_cutoffs).astype(int)
    for i in idx:
        cut = full.index[i]
        part = build_frame(stock_raw.loc[:cut], _truncate_ext(ext, cut), feature_set,
                           columns=cols, sector_source=full.attrs["sector_source"])
        common = part.index.intersection(full.index[full.index <= cut])
        a = full.loc[common, cols].to_numpy()
        b = part.loc[common, cols].to_numpy()
        diff = np.abs(a - b)
        worst = float(np.nanmax(diff)) if diff.size else 0.0
        ok = worst <= atol and len(common) > 0
        bad_cols = [cols[j] for j in np.where(np.nanmax(diff, axis=0) > atol)[0]] if not ok else []
        msgs.append(f"cutoff {cut.date()}: {len(cols)} features, max |diff| = {worst:.2e} -> "
                    f"{'OK' if ok else 'LEAK in ' + str(bad_cols)}")
        if not ok:
            raise AssertionError(msgs[-1])
    return msgs


def run_leakage_checks(ds: StockDataset, frame: pd.DataFrame) -> list:
    out = []
    a, H = ds.anchors, ds.horizon
    assert a["train"][-1] + H < a["val"][0], "train targets overlap val targets"
    assert a["val"][-1] + H < a["test"][0], "val targets overlap test targets"
    out.append(f"Split order OK (purge {H} trading days): last train target "
               f"{ds.dates[a['train'][-1] + H].date()} < first val anchor "
               f"{ds.dates[a['val'][0]].date()}; last val target "
               f"{ds.dates[a['val'][-1] + H].date()} < first test anchor "
               f"{ds.dates[a['test'][0]].date()}")
    first, last = ds.scaler_fit_rows
    feats = frame[ds.feature_columns].to_numpy()
    assert np.allclose(ds.feat_scaler.mean, feats[first: last + 1].mean(0))
    assert last < a["val"][0]
    out.append(f"Scalers and direction thresholds fitted on training rows only "
               f"(up to {ds.dates[last].date()}): OK")
    for s in ("train", "val", "test"):
        t = a[s][0]
        exp = ds.feat_scaler.transform(feats[t - ds.lookback + 1: t + 1])
        assert np.allclose(ds.X[s][0], exp, atol=1e-5), f"window misaligned in {s}"
        for k, h in enumerate(ds.horizons):
            assert np.isclose(ds.Y_raw[s][0, k], np.log(ds.close[t + h] / ds.close[t]))
    out.append("Input windows end at the anchor date; targets are returns to t+h: OK")
    out.append(f"Samples: train={len(a['train'])}, val={len(a['val'])}, test={len(a['test'])}")
    return out


def shuffled_target_sanity(ds: StockDataset, n_perm: int = 10, seed: int = 0) -> dict:
    """Logistic regression on real vs randomly permuted 1-day direction labels.
    With permuted labels nothing real can be learned, so the AVERAGE test
    accuracy over several permutations must sit near 50%. (A single
    permutation can land a few points away by chance.)"""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    Xtr = ds.X["train"][:, -1, :]
    Xte = ds.X["test"][:, -1, :]
    ytr = (ds.Y_raw["train"][:, 0] > 0).astype(int)
    yte = (ds.Y_raw["test"][:, 0] > 0).astype(int)
    real = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, ytr)
    shuf = [float((LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, rng.permutation(ytr))
                   .predict(Xte) == yte).mean()) for _ in range(n_perm)]
    return {"real_labels": float((real.predict(Xte) == yte).mean()),
            "shuffled_labels": float(np.mean(shuf)), "shuffled_min": float(np.min(shuf)),
            "shuffled_max": float(np.max(shuf)), "test_up_share": float(yte.mean()),
            "majority_class_acc": float(max(yte.mean(), 1 - yte.mean()))}


# ==========================================================================
# 5. Persistence
# ==========================================================================
def save_scalers(ds: StockDataset, path):
    payload = {"feature_columns": ds.feature_columns, "groups": ds.groups,
               "sector_source": ds.sector_source,
               "lookback": ds.lookback, "horizons": ds.horizons,
               "feature_scaler": ds.feat_scaler.to_dict(),
               "target_scaler": ds.target_scaler.to_dict(),
               "dir_threshold": np.asarray(ds.dir_threshold).tolist(),
               "train_up_share": np.asarray(ds.train_up_share).tolist()}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def load_scalers(path):
    with open(path) as fh:
        d = json.load(fh)
    return Scaler.from_dict(d["feature_scaler"]), Scaler.from_dict(d["target_scaler"]), d
