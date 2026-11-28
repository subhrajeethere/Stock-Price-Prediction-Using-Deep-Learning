"""Publication-quality plots (matplotlib, 300 dpi PNG)."""
from __future__ import annotations

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from . import config as C

ACTUAL = "#1f2937"
PRED = "#2563eb"
ALT = ["#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "legend.frameon": False,
})


def _save(fig, name):
    path = C.PLOTS_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def loss_curves(history: dict, title: str, name: str):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(history["train_loss"], color=PRED, label="train")
    ax.plot(history["val_loss"], color=ALT[0], label="validation")
    best = int(np.argmin(history["val_loss"]))
    ax.axvline(best, color="grey", ls="--", lw=0.8, label=f"best epoch {best}")
    ax.set(xlabel="epoch", ylabel="loss (scaled MSE)", title=title)
    ax.legend()
    return fig, _save(fig, name)


def actual_vs_pred(dates, actual, preds: dict, title: str, name: str, zoom: int = 100):
    """Full test period + zoomed last `zoom` days. preds: label -> array."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5),
                             gridspec_kw={"height_ratios": [1.2, 1]})
    for ax, sl, sub in ((axes[0], slice(None), "full test period"),
                        (axes[1], slice(-zoom, None), f"last {zoom} trading days")):
        ax.plot(dates[sl], actual[sl], color=ACTUAL, lw=1.4, label="Actual")
        for i, (lab, p) in enumerate(preds.items()):
            ax.plot(dates[sl], np.asarray(p)[sl], color=([PRED] + ALT)[i], lw=1.1,
                    alpha=0.9, ls="-" if i == 0 else "--", label=lab)
        ax.set(ylabel="Price (₹)", title=f"{title} — {sub}")
        loc = mdates.AutoDateLocator(minticks=4, maxticks=9)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.legend(loc="upper left", ncols=len(preds) + 1)
    fig.tight_layout()
    return fig, _save(fig, name)


def error_analysis(dates, actual, pred, title: str, name: str):
    actual, pred = np.asarray(actual), np.asarray(pred)
    err = pred - actual
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    lo, hi = min(actual.min(), pred.min()), max(actual.max(), pred.max())
    axes[0].scatter(actual, pred, s=6, alpha=0.5, color=PRED)
    axes[0].plot([lo, hi], [lo, hi], color=ALT[0], lw=1)
    axes[0].set(xlabel="Actual (₹)", ylabel="Predicted (₹)", title="Predicted vs actual")
    axes[1].plot(dates, err, color=PRED, lw=0.7)
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set(ylabel="Error (₹)", title="Residuals over time")
    axes[1].tick_params(axis="x", rotation=30)
    axes[2].hist(err, bins=50, color=PRED, alpha=0.8)
    axes[2].axvline(0, color="grey", lw=0.8)
    axes[2].set(xlabel="Error (₹)", ylabel="count", title="Error distribution")
    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    return fig, _save(fig, name)


def confusion(conf: dict, title: str, name: str):
    m = np.array([[conf["tn"], conf["fp"]], [conf["fn"], conf["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(m, cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]}\n({m[i, j] / m.sum() * 100:.1f}%)", ha="center",
                    va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Down", "Up"])
    ax.set_yticks([0, 1], ["Down", "Up"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=title)
    return fig, _save(fig, name)


def per_horizon(per_h: list, title: str, name: str):
    h = [d["h"] for d in per_h]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    axes[0].plot(h, [d["price_rmse"] for d in per_h], "o-", color=PRED, label="model")
    axes[0].plot(h, [d["naive_price_rmse"] for d in per_h], "s--", color=ALT[0],
                 label="naive")
    axes[0].set(xlabel="horizon (days)", ylabel="RMSE (₹)", title="RMSE by horizon")
    axes[0].legend()
    axes[1].plot(h, [d["price_r2"] for d in per_h], "o-", color=PRED)
    axes[1].set(xlabel="horizon (days)", ylabel="R²", title="R² by horizon")
    axes[2].plot(h, [d["dir_acc"] for d in per_h], "o-", color=PRED)
    axes[2].axhline(50, color="grey", ls="--", lw=0.8)
    axes[2].set(xlabel="horizon (days)", ylabel="%", title="Directional accuracy")
    fig.suptitle(title, y=1.04)
    fig.tight_layout()
    return fig, _save(fig, name)


def bar_compare(labels, means, stds, ylabel, title, name, highlight_min=True):
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels)), 3.4))
    best = int(np.argmin(means) if highlight_min else np.argmax(means))
    colors = [ALT[1] if i == best else PRED for i in range(len(labels))]
    ax.bar(labels, means, yerr=stds, color=colors, capsize=3, alpha=0.9)
    ax.set(ylabel=ylabel, title=title)
    ax.tick_params(axis="x", rotation=45)
    for t in ax.get_xticklabels():
        t.set_ha("right")
    fig.tight_layout()
    return fig, _save(fig, name)


def coverage_curves(per_h: list, title: str, name: str):
    """Directional accuracy on the most confident x% of days, per horizon."""
    covs = [10, 20, 30, 50, 100]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, d in enumerate(per_h):
        ax.plot(covs, [d[f"acc_top{c}"] for c in covs], "o-", color=([PRED] + ALT)[i % 7],
                label=f"{d['h']}-day")
    ax.axhline(50, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="coverage: most confident % of days", ylabel="directional accuracy (%)",
           title=title)
    ax.invert_xaxis()
    ax.legend(ncols=4)
    return fig, _save(fig, name)


def range_forecast(dates, actual, pred, lo, hi, title: str, name: str, last: int = 250):
    """Point forecast with its 10%-90% range for one horizon."""
    d = np.asarray(dates)[-last:]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(d, np.asarray(lo)[-last:], np.asarray(hi)[-last:], color=PRED, alpha=0.15,
                    label="80% range")
    ax.plot(d, np.asarray(actual)[-last:], color=ACTUAL, lw=1.3, label="Actual")
    ax.plot(d, np.asarray(pred)[-last:], color=PRED, lw=1.1, label="Predicted")
    loc = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set(ylabel="Price (₹)", title=title)
    ax.legend(loc="upper left", ncols=3)
    return fig, _save(fig, name)
