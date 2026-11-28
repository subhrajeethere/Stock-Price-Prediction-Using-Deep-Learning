"""
Evaluation metrics (numpy / scipy / sklearn only).

Conventions
-----------
* Models predict cumulative log returns to t+h for each horizon h, plus the
  probability that the price at t+h is above P(t), plus a 10%-90% range.
* Prices: P_hat(t+h) = P(t) * exp(predicted cumulative log return).
* Direction is always relative to the LAST ACTUAL price P(t). "Up" is the
  positive class; an unchanged price counts as "not up".
* Headline metrics are flattened as "<metric>@<h>", e.g. "dir_acc@1".
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def mse(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def rmse(y, p):
    return float(np.sqrt(mse(y, p)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def mape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def r2_oos_vs_zero(y, p):
    """Out-of-sample R^2 against the zero-return (random walk) forecast."""
    y, p = np.asarray(y), np.asarray(p)
    den = np.sum(y ** 2)
    return float(1 - np.sum((y - p) ** 2) / den) if den > 0 else float("nan")


def direction_metrics(actual_up, prob_up, binom_test: bool = True) -> dict:
    a = np.asarray(actual_up).astype(bool)
    prob = np.asarray(prob_up, dtype=float)
    p = prob > 0.5
    tp = int(np.sum(a & p)); tn = int(np.sum(~a & ~p))
    fp = int(np.sum(~a & p)); fn = int(np.sum(a & ~p))
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    out = {"dir_acc": acc * 100, "bal_acc": (rec + spec) / 2 * 100, "precision": prec * 100,
           "recall": rec * 100, "f1": f1 * 100, "mcc": float(mcc),
           "brier": float(np.mean((prob - a) ** 2)),
           "majority_acc": float(max(a.mean(), 1 - a.mean()) * 100),
           "pred_up_share": float(p.mean() * 100),
           "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}
    try:
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(a, prob)) if 0 < a.mean() < 1 and \
            np.unique(prob).size > 1 else 0.5
    except Exception:
        out["auc"] = float("nan")
    out["dir_pvalue_vs_50"] = float(stats.binomtest(tp + tn, n, 0.5).pvalue) \
        if (binom_test and n) else float("nan")
    return out


def coverage_curve(actual_up, prob_up, coverages=(0.1, 0.2, 0.3, 0.5, 1.0)) -> dict:
    """Accuracy on the most confident fraction of days (ranked by |p - 0.5|)."""
    a = np.asarray(actual_up).astype(bool)
    prob = np.asarray(prob_up, dtype=float)
    conf = np.round(np.abs(prob - 0.5), 12)
    correct = (a == (prob > 0.5)).astype(float)
    srt = np.sort(conf)[::-1]
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(a))))
        ck = srt[k - 1]
        above, tie = conf > ck, conf == ck
        # days tied at the cut-off count with their average accuracy, so a
        # constant forecast gets its overall accuracy at every coverage
        acc = (correct[above].sum() + (k - above.sum()) * correct[tie].mean()) / k
        out[f"acc_top{int(c * 100)}"] = float(acc * 100)
    return out


def evaluate_forecast(anchor_price, actual_cum, pred_cum, horizons, prob_up=None,
                      q_lo=None, q_hi=None, big_move_thr=None) -> dict:
    """anchor_price (n,), actual_cum/pred_cum/prob_up/q_lo/q_hi (n, K)."""
    P0 = np.asarray(anchor_price, dtype=np.float64)
    ar = np.asarray(actual_cum, dtype=np.float64)
    pr = np.asarray(pred_cum, dtype=np.float64)
    K = ar.shape[1]
    if prob_up is None:                       # no direction head: sign of the return forecast
        prob_up = (pr > 0).astype(float)
    prob_up = np.asarray(prob_up, dtype=np.float64)
    actual_p = P0[:, None] * np.exp(ar)
    pred_p = P0[:, None] * np.exp(pr)
    out = {"n_samples": int(len(P0)), "horizons": list(horizons), "per_horizon": []}
    for k, h in enumerate(horizons):
        y, p = actual_p[:, k], pred_p[:, k]
        up = ar[:, k] > 0
        m = {"h": int(h),
             "price_mse": mse(y, p), "price_rmse": rmse(y, p), "price_mae": mae(y, p),
             "price_mape": mape(y, p), "price_r2": r2(y, p),
             "ret_rmse": rmse(ar[:, k], pr[:, k]), "ret_mae": mae(ar[:, k], pr[:, k]),
             "ret_r2_oos": r2_oos_vs_zero(ar[:, k], pr[:, k]),
             "naive_price_rmse": rmse(y, P0), "naive_price_mae": mae(y, P0),
             "naive_price_mape": mape(y, P0), "naive_price_r2": r2(y, P0)}
        m["rmse_improvement_vs_naive_pct"] = (m["naive_price_rmse"] - m["price_rmse"]) \
            / m["naive_price_rmse"] * 100
        m["mae_improvement_vs_naive_pct"] = (m["naive_price_mae"] - m["price_mae"]) \
            / m["naive_price_mae"] * 100
        # binomial test assumes independent days: only valid for h = 1
        m.update(direction_metrics(up, prob_up[:, k], binom_test=(h == 1)))
        m["dir_acc_from_return"] = float(np.mean((pr[:, k] > 0) == up) * 100)
        m.update(coverage_curve(up, prob_up[:, k]))
        if big_move_thr is not None:
            big = np.abs(ar[:, k]) >= big_move_thr[k]
            m["big_move_share"] = float(big.mean() * 100)
            m["dir_acc_big_moves"] = float(np.mean(up[big] == (prob_up[big, k] > 0.5)) * 100) \
                if big.any() else float("nan")
        if q_lo is not None and q_hi is not None:
            lo, hi = np.asarray(q_lo)[:, k], np.asarray(q_hi)[:, k]
            m["range_coverage"] = float(np.mean((ar[:, k] >= lo) & (ar[:, k] <= hi)) * 100)
            m["range_width_pct"] = float(np.mean(np.exp(hi) - np.exp(lo)) * 100)
        out["per_horizon"].append(m)
        for key, v in m.items():
            if isinstance(v, (int, float)) and key != "h":
                out[f"{key}@{h}"] = v
    return out


HEADLINE_BASE = ["price_rmse", "price_mae", "price_mape", "price_r2", "ret_r2_oos",
                 "dir_acc", "bal_acc", "f1", "mcc", "auc", "acc_top20", "dir_acc_big_moves",
                 "rmse_improvement_vs_naive_pct", "range_coverage"]


def headline_keys(horizons):
    return [f"{k}@{h}" for h in horizons for k in HEADLINE_BASE]


def aggregate_runs(runs: list, horizons) -> dict:
    out = {}
    for k in headline_keys(horizons):
        vals = np.array([r.get(k, np.nan) for r in runs], dtype=float)
        if np.all(np.isnan(vals)):
            continue
        out[k] = {"mean": float(np.nanmean(vals)),
                  "std": float(np.nanstd(vals, ddof=1)) if np.sum(~np.isnan(vals)) > 1 else 0.0}
    return out


def diebold_mariano(e1, e2, h: int = 1, power: int = 2) -> dict:
    """HLN-corrected DM test; h = forecast horizon (overlap-aware variance).
    Negative statistic: model 1 has the smaller loss."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    dm_ = d.mean()

    def acov(k):
        return np.sum((d[k:] - dm_) * (d[: n - k] - dm_)) / n
    lrv = acov(0) + 2 * sum(acov(k) for k in range(1, h))
    if lrv <= 0:
        lrv = acov(0)                           # fall back if the HAC sum turns negative
    if lrv <= 0:
        return {"dm_stat": float("nan"), "p_value": float("nan")}
    stat = dm_ / np.sqrt(lrv / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"dm_stat": float(stat), "p_value": float(2 * stats.t.sf(np.abs(stat), df=n - 1))}
