"""Baselines evaluated on exactly the same test samples as the deep models.

Each function returns a dict like the deep models' decoded output:
    ret (n, K) cumulative log returns, prob (n, K) probability of up,
    lo / hi (n, K) 10% / 90% range (or None).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

from . import config as C
from .data import StockDataset


def _daily_returns(ds: StockDataset) -> np.ndarray:
    r = np.full(len(ds.close), np.nan)
    r[1:] = np.log(ds.close[1:] / ds.close[:-1])
    return r


def _train_quantiles(ds: StockDataset, n: int):
    """Empirical 10%/90% quantiles of the TRAINING targets (historical range)."""
    lo = np.quantile(ds.Y_raw["train"], C.QUANTILES[0], axis=0)
    hi = np.quantile(ds.Y_raw["train"], C.QUANTILES[1], axis=0)
    return np.tile(lo, (n, 1)), np.tile(hi, (n, 1))


def naive_forecast(ds: StockDataset, split="test") -> dict:
    """Random walk for prices (no change). For direction it predicts the
    majority direction of the TRAINING period (in practice: always up)."""
    n = len(ds.anchors[split])
    lo, hi = _train_quantiles(ds, n)
    return {"ret": np.zeros((n, len(ds.horizons))),
            "prob": np.tile(ds.train_up_share, (n, 1)), "lo": lo, "hi": hi}


def drift_forecast(ds: StockDataset, split="test") -> dict:
    """Random walk with drift: mean TRAINING daily return x h."""
    r = _daily_returns(ds)
    mu = np.nanmean(r[1: ds.anchors["train"][-1] + 1])
    n = len(ds.anchors[split])
    ret = np.tile(mu * np.asarray(ds.horizons, float), (n, 1))
    lo, hi = _train_quantiles(ds, n)
    return {"ret": ret, "prob": (ret > 0).astype(float), "lo": lo, "hi": hi}


def trend_forecast(ds: StockDataset, split="test") -> dict:
    """Direction: up if the close is above its 200-day average (else down).
    Price: drift forecast."""
    d = drift_forecast(ds, split)
    c = ds.close
    sma = np.convolve(c, np.ones(200) / 200, mode="full")[: len(c)]
    a = ds.anchors[split]
    up = (c[a] > sma[a]).astype(float)
    d["prob"] = np.tile(up[:, None], (1, len(ds.horizons)))
    return d


def momentum_forecast(ds: StockDataset, split="test") -> dict:
    """Direction for horizon h: sign of the past h-day return (time-series momentum)."""
    d = drift_forecast(ds, split)
    a = ds.anchors[split]
    lp = np.log(ds.close)
    d["prob"] = np.stack([(lp[a] - lp[np.maximum(a - h, 0)] > 0).astype(float)
                          for h in ds.horizons], axis=1)
    return d


def arima_forecast(ds: StockDataset, split="test", max_p=3, max_q=3, verbose=True):
    """ARMA(p, q) on daily log returns = ARIMA(p,1,q) on log prices. Order by
    AIC and parameters on TRAINING returns only; for each test anchor the
    fitted model is re-filtered on returns up to that day and forecasts
    max(H) days; cumulative sums give each horizon."""
    from statsmodels.tsa.arima.model import ARIMA
    r = _daily_returns(ds)
    train_r = r[1: ds.anchors["train"][-1] + 1]
    best = (np.inf, None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
            try:
                res = ARIMA(train_r, order=(p, 0, q), trend="c").fit()
                if res.aic < best[0]:
                    best = (res.aic, (p, 0, q), res)
            except Exception:
                continue
        aic, order, res = best
        if verbose:
            print(f"  ARIMA order selected on train by AIC: {order} (AIC={aic:.1f})")
        H = max(ds.horizons)
        idx = np.asarray(ds.horizons) - 1
        ret = np.zeros((len(ds.anchors[split]), len(ds.horizons)))
        for i, t in enumerate(ds.anchors[split]):
            ret[i] = np.cumsum(res.apply(r[1: t + 1]).forecast(H))[idx]
    lo, hi = _train_quantiles(ds, len(ret))
    out = {"ret": ret, "prob": (ret > 0).astype(float), "lo": lo, "hi": hi}
    return out, {"order": order, "aic": float(aic)}


def _linear_inputs(ds: StockDataset, split: str) -> np.ndarray:
    X = ds.X[split]
    return np.concatenate([X[:, -1, :], X[:, -20:, :].mean(axis=1)], axis=1)


def linear_forecast(ds: StockDataset, split="test", verbose=True):
    """Ridge regression for returns + logistic regression for direction on the
    last day's features and their 20-day mean. Regularisation is chosen on the
    VALIDATION set."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import log_loss
    Xtr, Xva, Xte = (_linear_inputs(ds, s) for s in ("train", "val", split))
    K = len(ds.horizons)
    ret, prob, info = np.zeros((len(Xte), K)), np.zeros((len(Xte), K)), {}
    lab_tr, m_tr = ds.dir_labels("train")
    lab_va, _ = ds.dir_labels("val")
    for k in range(K):
        best = min(((np.mean((Ridge(alpha=a).fit(Xtr, ds.Y["train"][:, k]).predict(Xva)
                              - ds.Y["val"][:, k]) ** 2), a) for a in (1, 10, 100, 1000, 10000)))
        reg = Ridge(alpha=best[1]).fit(Xtr, ds.Y["train"][:, k])
        ret[:, k] = ds.target_scaler.inverse(np.tile(reg.predict(Xte)[:, None], (1, K)))[:, k]
        keep = m_tr[:, k] > 0
        scores = []
        for c in (0.001, 0.01, 0.1, 1.0):
            clf = LogisticRegression(C=c, max_iter=3000).fit(Xtr[keep], lab_tr[keep, k])
            scores.append((log_loss(lab_va[:, k], clf.predict_proba(Xva)[:, 1], labels=[0, 1]), c))
        c = min(scores)[1]
        clf = LogisticRegression(C=c, max_iter=3000).fit(Xtr[keep], lab_tr[keep, k])
        prob[:, k] = clf.predict_proba(Xte)[:, 1]
        info[ds.horizons[k]] = {"ridge_alpha": best[1], "logistic_C": c}
    if verbose:
        print("  linear model regularisation (chosen on validation):", info)
    lo, hi = _train_quantiles(ds, len(Xte))
    return {"ret": ret, "prob": prob, "lo": lo, "hi": hi}, info
