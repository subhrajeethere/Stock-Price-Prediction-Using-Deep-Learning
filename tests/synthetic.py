"""Simulated stock + context series for tests (no download needed)."""
import numpy as np
import pandas as pd

from common import config as C


def _ohlcv(dates, rets, p0, rng, volume=True):
    c = p0 * np.exp(np.cumsum(rets))
    o = c * np.exp(rng.normal(0, 0.004, len(c)))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, len(c))))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, len(c))))
    v = rng.lognormal(15, 0.4, len(c)) if volume else np.zeros(len(c))
    return pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": v},
                        index=pd.Index(dates, name="Date"))


def make_universe(n_days=3300, seed=0, start="2008-01-01", n_peers=4):
    """Returns (stock_raw, ext) with a shared market factor so context matters."""
    rng = np.random.default_rng(seed)
    nse = pd.bdate_range(start, periods=n_days)
    nse = nse[rng.random(len(nse)) > 0.03]                  # NSE holidays
    us = pd.bdate_range(start, periods=n_days)
    us = us[rng.random(len(us)) > 0.03]                     # different US holidays
    mkt_us = pd.Series(rng.normal(0.0003, 0.011, len(us)), index=us)
    # Indian market partly follows the previous US day (a real, causal effect)
    lag_us = mkt_us.reindex(nse, method="ffill").shift(1).fillna(0).to_numpy()
    mkt_in = 0.3 * lag_us + rng.normal(0.0003, 0.010, len(nse))
    stock = 1.0 * mkt_in + rng.normal(0.0002, 0.012, len(nse))
    ext = {
        "nifty": _ohlcv(nse, mkt_in, 5000, rng, volume=False),
        "vix": _ohlcv(nse, rng.normal(0, 0.05, len(nse)) - 0.0, 18, rng, volume=False),
        "sector": _ohlcv(nse, mkt_in + rng.normal(0, 0.006, len(nse)), 9000, rng, False),
        "peers": [_ohlcv(nse, mkt_in + rng.normal(0, 0.012, len(nse)), 300 + 100 * i, rng)
                  for i in range(n_peers)],
    }
    for name in C.GLOBAL_TICKERS:
        ext[name] = _ohlcv(us, mkt_us.to_numpy() + rng.normal(0, 0.004, len(us)), 1000, rng,
                           volume=False)
    return _ohlcv(nse, stock, 800, rng), ext
