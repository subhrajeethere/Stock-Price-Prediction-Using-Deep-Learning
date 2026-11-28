"""Decode the raw model output (numpy only; shared by training, quantization and the app).

Every model returns one tensor of shape (batch, 4K) for K horizons:
    [ return (K) | direction logit (K) | quantile 10% (K) | quantile 90% (K) ]
Returns and quantiles are in standardised units of the cumulative log return.
"""
import numpy as np


def decode(raw, target_scaler, n_h: int) -> dict:
    raw = np.asarray(raw, dtype=np.float64)
    ret = target_scaler.inverse(raw[:, :n_h])
    logit = raw[:, n_h: 2 * n_h]
    lo = target_scaler.inverse(raw[:, 2 * n_h: 3 * n_h])
    hi = target_scaler.inverse(raw[:, 3 * n_h: 4 * n_h])
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)       # quantiles never cross
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    return {"ret": ret, "prob": prob, "lo": lo, "hi": hi}


def average(decoded: list) -> dict:
    return {k: np.mean([d[k] for d in decoded], axis=0) for k in decoded[0]}
