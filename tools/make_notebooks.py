"""
Generates the notebooks (00, 01, 03-13, 21) from one template, so every model
notebook has an identical structure. Run:  python tools/make_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)
for old in NB_DIR.glob("*.ipynb"):
    old.unlink()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


def write(name, cells):
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python"}, "accelerator": "GPU",
                       "colab": {"provenance": []}}}
    (NB_DIR / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("wrote", name)


SETUP = r'''
# ---- Setup: works on Google Colab (project folder on Google Drive) and locally ----
import os, sys
from pathlib import Path

if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_DIR = Path("/content/drive/MyDrive/stock-forecasting")   # <- the folder you uploaded
    %pip install -q -r "{PROJECT_DIR}/requirements-train.txt"
else:
    PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))
# os.environ["REUSE_SAVED"] = "0"  # uncomment to retrain / recompute instead of loading saved results
# os.environ["FAST_MODE"] = "1"    # uncomment for a quick dry run (never report these numbers)
print("Project directory:", PROJECT_DIR)
'''

# ==========================================================================
# 00 data preparation
# ==========================================================================
nb00 = [
    md("""
# 00 · Data preparation and leakage checks

Downloads and freezes daily data for **Reliance (RELIANCE.NS)** and **HDFC Bank (HDFCBANK.NS)**
plus their context: NIFTY 50, India VIX, sector indices, sector peers, S&P 500, Nasdaq, Nikkei,
Hang Seng, USD/INR and Brent crude. Series already saved in `data/raw/` are read from disk. Builds the causal features, fixes the
date-based purged split shared by every stock, and runs every leakage check.

Run once before any other notebook.
"""),
    code(SETUP),
    code(r'''
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import config as C, data as D
from common.plots import _save
pd.set_option("display.width", 200)
print("Study period:", C.START_DATE, "→", C.END_DATE, "| horizons", C.HORIZONS,
      "| lookbacks", C.LOOKBACK_CHOICES)
'''),
    md("## 1. Download every series once (frozen as CSV)"),
    code(r'''
coverage = D.download_all()          # reads the saved CSVs if they already exist
coverage.to_csv(C.TABLES_DIR / "data_coverage.csv", index=False)
coverage
'''),
    md("## 2. Clean, build features, check where each stock's usable history starts"),
    code(r'''
frames, reports = {}, {}
for key in C.STOCKS:
    raw = D.load_raw(key)
    _, reports[key] = D.clean(raw)
    frames[key] = D.load_frame(key)
    reports[key]["first_usable_row"] = str(frames[key].index[0].date())
    reports[key]["n_features"] = len(frames[key].attrs["feature_columns"])
    frames[key].to_csv(C.PROCESSED_DIR / f"{key}_features.csv")
pd.DataFrame(reports).T
'''),
    code(r'''
cols = frames[list(C.STOCKS)[0]].attrs["feature_columns"]
groups = D.feature_groups(cols)
print({g: len(ix) for g, ix in groups.items()})
missing = [c for g in D.GROUP_COLUMNS.values() for c in g if c not in cols]
print("Features not available (series missing):", missing or "none")
'''),
    md("## 3. Fix the date-based split (shared by all stocks)"),
    code(r'''
split_dates = D.compute_split_dates(frames[list(C.STOCKS)[0]])
D.save_split_dates(split_dates)
print(split_dates)
datasets = {k: D.build_dataset(f, k, lookback=C.LOOKBACK, split_dates=split_dates)
            for k, f in frames.items()}
split_df = pd.concat([ds.split_summary().assign(stock=k) for k, ds in datasets.items()])
split_df.to_csv(C.TABLES_DIR / "dataset_splits.csv")
split_df
'''),
    md("## 4. Exploratory analysis"),
    code(r'''
fig, axes = plt.subplots(len(C.STOCKS), 1, figsize=(11, 2.7 * len(C.STOCKS)), sharex=True)
for ax, key in zip(np.ravel(axes), C.STOCKS):
    f = frames[key]
    ax.plot(f.index, f["Close"], lw=1, color="#2563eb")
    for d in (split_dates["train_end"], split_dates["val_end"]):
        ax.axvline(pd.Timestamp(d), color="grey", ls="--", lw=0.8)
    ax.set(title=f"{C.STOCK_NAMES[key]} — adjusted close (dashed: split dates)", ylabel="₹")
fig.tight_layout(); _save(fig, "eda_prices"); plt.show()
'''),
    code(r'''
from scipy import stats
rows = {}
for key, f in frames.items():
    r = f["log_ret"]
    ds = datasets[key]
    row = {"observations": len(f), "start": f.index[0].date(), "end": f.index[-1].date(),
           "min price (₹)": f["Close"].min(), "max price (₹)": f["Close"].max(),
           "mean daily log ret (%)": r.mean() * 100, "std daily log ret (%)": r.std() * 100,
           "annualised vol (%)": r.std() * np.sqrt(252) * 100, "skewness": stats.skew(r),
           "excess kurtosis": stats.kurtosis(r)}
    for k, h in enumerate(ds.horizons):
        row[f"test up-share {h}d (%)"] = (ds.Y_raw["test"][:, k] > 0).mean() * 100
    try:
        from statsmodels.tsa.stattools import adfuller
        row["ADF p (log price)"] = adfuller(np.log(f["Close"]), autolag="AIC")[1]
        row["ADF p (log return)"] = adfuller(r, autolag="AIC")[1]
    except Exception as e:
        print("ADF test skipped:", e)
    rows[key] = row
desc = pd.DataFrame(rows).T
desc.to_csv(C.TABLES_DIR / "descriptive_statistics.csv")
desc
'''),
    md("""
**Read the test up-share columns.** If, say, 62% of 3-month windows in the test period ended
higher, a model that always says "up" scores 62% directional accuracy there. Every directional
result must be compared with this number (the naive baseline in notebook 01 reports it).
"""),
    code(r'''
# Which features carry information about next-day direction? (TRAINING rows only)
key = list(C.STOCKS)[0]; ds = datasets[key]
y = ds.Y_raw["train"][:, 0]
X_last = ds.X["train"][:, -1, :]
ic = pd.Series([stats.spearmanr(X_last[:, j], y)[0] for j in range(X_last.shape[1])],
               index=ds.feature_columns).sort_values(key=abs, ascending=False)
ic.head(15).to_frame("Spearman corr. with next-day return (train)")
'''),
    md("## 5. Leakage checks (all must pass)"),
    code(r'''
checks = {}
for key in C.STOCKS:
    print(f"\n--- {key} ---")
    msgs = D.check_feature_causality(D.load_raw(key), D.load_external(key))
    msgs += D.run_leakage_checks(datasets[key], frames[key])
    s = D.shuffled_target_sanity(datasets[key])
    msgs.append(f"Shuffled-label sanity (logistic, 10 permutations): real={s['real_labels']*100:.2f}% | "
                f"shuffled mean={s['shuffled_labels']*100:.2f}% (range {s['shuffled_min']*100:.1f}–"
                f"{s['shuffled_max']*100:.1f}%) | majority class={s['majority_class_acc']*100:.2f}%")
    assert abs(s["shuffled_labels"] - 0.5) < 0.04, "shuffled-label accuracy far from 50%: investigate"
    for m in msgs: print("✓", m)
    checks[key] = {"messages": msgs, "shuffled_label_sanity": s}
(C.TABLES_DIR / "leakage_checks.json").write_text(json.dumps(checks, indent=2))
print("\nAll leakage checks passed.")
'''),
    md("""
**What the causality check proves.** For each cut-off date, every feature is rebuilt from only
the information available at the NSE close that day: Indian series up to the cut-off and
foreign series strictly before it. The values must match the full-data values exactly. Using any
later value, including a same-day US close, would make them differ and the check would fail.
"""),
]
write("00_data_preparation.ipynb", nb00)

# ==========================================================================
# 01 baselines
# ==========================================================================
nb01 = [
    md("""
# 01 · Baselines

| Baseline | Price forecast | Direction forecast |
|---|---|---|
| Naive (random walk) | no change | majority direction of the training period (≈ always up) |
| Drift | mean training return × h | sign of the drift |
| Trend (SMA200) | drift | up if price > 200-day average |
| Momentum | drift | sign of the past h-day return |
| ARIMA | ARMA on daily returns (order by AIC on train) | sign of the forecast |
| Linear | ridge regression | logistic regression (regularisation chosen on validation) |

Every deep model is compared with these on exactly the same test days and horizons.
"""),
    code(SETUP),
    code(r'''
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import config as C, baselines as B, plots
from common.data import load_frame, build_dataset, load_split_dates
from common.metrics import evaluate_forecast, aggregate_runs
from common.utils import _jsonable, predictions_frame
'''),
    code(r'''
def summary_rows(stock, key, m):
    return [{"Stock": stock, "Horizon": C.HORIZON_LABELS[h], "Model": C.BASELINE_NAMES[key],
             "RMSE (₹)": m[f"price_rmse@{h}"], "MAPE (%)": m[f"price_mape@{h}"],
             "R²": m[f"price_r2@{h}"], "Dir. acc (%)": m[f"dir_acc@{h}"],
             "Bal. acc (%)": m[f"bal_acc@{h}"], "MCC": m[f"mcc@{h}"]} for h in C.HORIZONS]

# Saved baseline results are reused (set REUSE_SAVED=0 in the setup cell to recompute them).
REUSE = C.REUSE_SAVED and all((C.METRICS_DIR / f"{k}_{s}.json").exists() and
                              (C.PRED_DIR / f"{k}_{s}.csv").exists()
                              for k in C.BASELINE_NAMES for s in C.STOCKS)
summary = []
for stock in C.STOCKS:
    if REUSE:
        print(f"{stock}: loaded saved baseline results (nothing recomputed)")
        for key in C.BASELINE_NAMES:
            saved = json.loads((C.METRICS_DIR / f"{key}_{stock}.json").read_text())
            if key == "arima" and saved.get("baseline_info"):
                print("  ARIMA order selected on train by AIC:", saved["baseline_info"].get("order"))
            summary += summary_rows(stock, key, saved["selected"])
        img = C.PLOTS_DIR / f"baselines_{stock}_actual_vs_pred.png"
        if img.exists():
            from IPython.display import Image, display
            display(Image(filename=str(img)))
        continue
    frame = load_frame(stock)
    ds = build_dataset(frame, stock, lookback=C.LOOKBACK_CHOICES[0], split_dates=load_split_dates(frame))
    P0, actual = ds.anchor_prices("test"), ds.Y_raw["test"]
    print(f"{stock}:")
    preds = {"naive": B.naive_forecast(ds), "drift": B.drift_forecast(ds),
             "trend": B.trend_forecast(ds), "momentum": B.momentum_forecast(ds)}
    preds["arima"], arima_info = B.arima_forecast(ds)
    preds["linear"], lin_info = B.linear_forecast(ds)
    for key, d in preds.items():
        m = evaluate_forecast(P0, actual, d["ret"], ds.horizons, d["prob"], d["lo"], d["hi"],
                              ds.dir_threshold)
        agg = {k: {"mean": v["mean"], "std": 0.0} for k, v in aggregate_runs([m], ds.horizons).items()}
        info = arima_info if key == "arima" else lin_info if key == "linear" else None
        payload = {"config": {"model_key": key, "model_name": C.BASELINE_NAMES[key], "stock": stock,
                              "horizons": ds.horizons},
                   "aggregate": agg, "selected": m, "ensemble": m, "runs": [m], "baseline_info": info}
        (C.METRICS_DIR / f"{key}_{stock}.json").write_text(json.dumps(_jsonable(payload), indent=2))
        predictions_frame(ds, d, d).to_csv(C.PRED_DIR / f"{key}_{stock}.csv", index=False)
        summary += summary_rows(stock, key, m)
    fig, _ = plots.actual_vs_pred(np.asarray(ds.future_dates("test", 1)), ds.future_prices("test")[:, 0],
                                  {"ARIMA": P0 * np.exp(preds["arima"]["ret"][:, 0]), "Naive": P0},
                                  f"Baselines — {stock}", f"baselines_{stock}_actual_vs_pred")
    plt.show()
base = pd.DataFrame(summary).set_index(["Stock", "Horizon", "Model"]).round(4)
base.to_csv(C.TABLES_DIR / "baselines.csv")
base
'''),
    md("""
Two things to note before reading any deep-model result:

1. **Price R² of the naive forecast is already very high at 1 day** and falls as the horizon
   grows. High R² is the starting point, not an achievement.
2. **The naive direction (≈ always up) can score well above 50%** when the test period trended
   upward, especially at 1–3 months. Balanced accuracy and MCC are 50% and 0 for it, which is
   why they are reported for every model.
"""),
]
write("01_baselines.ipynb", nb01)

# ==========================================================================
# 03-13 model notebooks
# ==========================================================================
MODELS = [
    ("03_LSTM", "lstm", "RNNModel", "LSTM", "Stacked LSTM; the final hidden state feeds the head."),
    ("04_GRU", "gru", "RNNModel", "GRU", "Stacked GRU; fewer parameters than an LSTM of the same width."),
    ("05_BiLSTM", "bilstm", "RNNModel", "Bidirectional LSTM", """
Forward and backward LSTMs over the window; the backward pass stays inside the past window, so
no future information is used."""),
    ("06_BiGRU", "bigru", "RNNModel", "Bidirectional GRU", "Bidirectional GRU encoder."),
    ("07_CNN_LSTM", "cnn_lstm", "CNNRNNModel", "CNN-LSTM", "1-D convolutions followed by an LSTM."),
    ("08_CNN_GRU", "cnn_gru", "CNNRNNModel", "CNN-GRU", "1-D convolutions followed by a GRU."),
    ("09_TST", "tst", "TSTModel", "Time Series Transformer (TST)", """
Encoder-only Transformer (Zerveas et al., 2021): input projection, positional encoding, pre-norm
self-attention blocks, last-token + mean pooling."""),
    ("10_Transformer_BiLSTM", "trans_bilstm", "TransformerRNNModel", "Transformer + BiLSTM",
     "Transformer encoder blocks followed by a BiLSTM."),
    ("11_Transformer_BiGRU", "trans_bigru", "TransformerRNNModel", "Transformer + BiGRU",
     "Transformer encoder blocks followed by a BiGRU."),
    ("12_Mamba", "mamba", "MambaModel", "Mamba (selective state-space model)", """
Residual Mamba blocks (Gu & Dao, 2023): input-dependent state-space recurrence with a causal
depthwise convolution and SiLU gating. Pure PyTorch, runs on CPU and GPU."""),
    ("13_Attention_Mamba", "attn_mamba", "AttentionMambaModel", "Attention-Mamba",
     "Mamba blocks + a multi-head self-attention block + learned attention pooling over time."),
]

for fname, key, cls, title, desc in MODELS:
    cells = [
        md(f"""
# {fname[:2]} · {title}

{desc.strip()}

**Protocol (identical for all models):** Optuna tuning on the validation loss (same budget) →
retrain the best configuration with 5 seeds → evaluate once on the test set → INT8 quantization
→ export. **Saved results are reused:** if this model has already been trained (its files are in
`results/` and `models/`), every step below loads and displays the saved outputs and nothing is
retrained. To train again from scratch, uncomment the `REUSE_SAVED` line in the setup cell. Every model predicts the cumulative log return to 1, 5, 21 and 63 trading days
(→ prices), the probability that each will be higher than today's close, and an 80% range.
All code lives in `common/`, shared by every notebook.
"""),
        code(SETUP),
        code(f'''
import inspect
import pandas as pd
from common import config as C, models, notebook as nb
from common.train import get_device

MODEL_KEY = "{key}"
print("Model:", C.MODEL_NAMES[MODEL_KEY], "| device:", get_device(), "| FAST_MODE:", C.FAST_MODE)
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220)
'''),
        md("## 1. Model definition"),
        code(f'print(inspect.getsource(models.{cls}))'),
        md("## 2. Data (frozen CSVs, identical splits for every model)"),
        code('caches = nb.load_caches()'),
        md("## 3. Hyperparameter tuning (validation set only)"),
        code('best = nb.tune_all(MODEL_KEY, caches)   # reuses saved tuning after a disconnect'),
        md("## 4. Final training with 5 seeds and test evaluation"),
        code('results = nb.train_all(MODEL_KEY, caches, best)   # loads the saved results if they exist'),
        md("## 5. Architecture summary (layers, shapes, hidden units, parameters)"),
        code('nb.show_architecture(MODEL_KEY, results)'),
        md("## 6. Training curves"),
        code('nb.show_training_curves(MODEL_KEY, results)'),
        md("## 7. Raw price predictions, ranges and direction (test set)"),
        code('nb.show_predictions(MODEL_KEY, results, n=10)'),
        md("""
## 8. Metrics for every horizon

Compare **Dir. accuracy** with **Majority-class acc.** (what always guessing the more common
direction scores) and look at **Balanced acc.** and **MCC**, which do not reward that.
"""),
        code('nb.show_metrics(MODEL_KEY, results)'),
        md("## 9. Plots: actual vs predicted, ranges, errors, direction, confidence"),
        code('nb.show_plots(MODEL_KEY, results)'),
    ]
    cells += [
        md("""
## 10. INT8 quantization

Post-training dynamic INT8 in two forms (ONNX Runtime — deployed — and PyTorch), compared with
FP32 on size, single-sample CPU latency and every metric, followed by the full layer/graph
summary of the quantized model.
"""),
        code('quant = nb.quantize_all(MODEL_KEY, results)'),
        md("## 11. Exported files"),
        code('nb.list_exports(MODEL_KEY)'),
    ]
    write(f"{fname}.ipynb", cells)

# ==========================================================================
# 21 final comparison
# ==========================================================================
nb21 = [
    md("""
# 21 · Final comparison, statistical tests and paper tables

Aggregates the saved results of the eleven deep models and six baselines for the stocks in
`common/config.py` (nothing is trained here), builds the paper tables (CSV + LaTeX) for each
horizon, runs Diebold–Mariano tests, draws the comparison figures and writes
`results/paper_numbers.md` with every number the paper's placeholders need.
"""),
    code(SETUP),
    code(r'''
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import config as C, plots
from common.metrics import diebold_mariano
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80)

ALL = {**C.BASELINE_NAMES, **C.SHORT_NAMES}
records, missing = [], []
for key, name in ALL.items():
    for stock in C.STOCKS:
        p = C.METRICS_DIR / f"{key}_{stock}.json"
        if not p.exists():
            missing.append(f"{key}_{stock}"); continue
        d = json.loads(p.read_text())
        rec = {"key": key, "Model": name, "Stock": stock, "baseline": key in C.BASELINE_NAMES,
               "n_params": d.get("config", {}).get("n_params")}
        for k, v in d["aggregate"].items():
            rec[k] = v["mean"]; rec[k + "_std"] = v["std"]
        rec["per_horizon"] = d["selected"]["per_horizon"]
        records.append(rec)
res = pd.DataFrame(records)
print("Missing results:", missing or "none")
'''),
    md("## 1. Main results per stock and horizon (mean ± std over 5 seeds)"),
    code(r'''
COLS = [("price_rmse", "RMSE (₹)", 2, True), ("price_mape", "MAPE (%)", 3, True),
        ("price_r2", "R²", 4, False), ("rmse_improvement_vs_naive_pct", "ΔRMSE (%)", 2, False),
        ("dir_acc", "Dir. acc (%)", 2, False), ("bal_acc", "Bal. acc (%)", 2, False),
        ("mcc", "MCC", 3, False), ("acc_top20", "Top-20% acc (%)", 2, False)]

def fmt_table(df, h, latex=False):
    out = df[["Model"]].copy()
    for k, lab, dec, lower in COLS:
        col = f"{k}@{h}"
        if col not in df: continue
        deep = df.loc[~df["baseline"], col]
        best = deep.min() if lower else deep.max()
        cells = []
        for _, r in df.iterrows():
            s = f"{r[col]:.{dec}f}" + ("" if r["baseline"] else f" ± {r[col + '_std']:.{dec}f}")
            if not r["baseline"] and np.isclose(r[col], best):
                s = f"\\textbf{{{s}}}" if latex else f"**{s}**"
            cells.append(s)
        out[lab] = cells
    return out.set_index("Model")

for stock in C.STOCKS:
    sub = res[res.Stock == stock]
    for h in C.HORIZONS:
        t = fmt_table(sub, h)
        if h in (1, 21):
            print(f"\n### {stock} — {C.HORIZON_LABELS[h]}"); display(t)
        t.to_csv(C.TABLES_DIR / f"main_results_{stock}_h{h}.csv")
        (C.TABLES_DIR / f"main_results_{stock}_h{h}.tex").write_text(
            fmt_table(sub, h, latex=True).to_latex(escape=False,
            caption=f"{stock}, {C.HORIZON_LABELS[h]} ahead: test results (mean $\\pm$ std over {len(C.SEEDS)} seeds).",
            label=f"tab:{stock.lower()}_h{h}"))
'''),
    md("## 2. Ranking across stocks"),
    code(r'''
dl = res[~res.baseline].copy()
rank_cols = {}
for h in C.HORIZONS:
    dl[f"rank_rmse@{h}"] = dl.groupby("Stock")[f"price_rmse@{h}"].rank()
    dl[f"rank_bal@{h}"] = dl.groupby("Stock")[f"bal_acc@{h}"].rank(ascending=False)
rank = dl.groupby("Model")[[c for c in dl.columns if c.startswith("rank_")]].mean()
rank["avg_rank"] = rank.mean(axis=1)
rank = rank.sort_values("avg_rank").round(2)
rank.to_csv(C.TABLES_DIR / "ranking.csv")
(C.TABLES_DIR / "ranking.tex").write_text(rank.to_latex(float_format="%.2f",
    caption=f"Average rank across the {len(C.STOCKS)} stocks (RMSE and balanced accuracy, each horizon).", label="tab:ranking"))
rank
'''),
    md("## 3. Diebold–Mariano tests (squared price error; overlap-aware for h > 1)"),
    code(r'''
def load_pred(key, stock):
    p = C.PRED_DIR / f"{key}_{stock}.csv"
    return pd.read_csv(p) if p.exists() else None

dm_rows = []
for stock in C.STOCKS:
    naive = load_pred("naive", stock)
    for h in C.HORIZONS:
        sub = res[(res.Stock == stock) & ~res.baseline]
        if sub.empty or naive is None: continue
        best_key = sub.sort_values(f"price_rmse@{h}").iloc[0]["key"]
        best = load_pred(best_key, stock)
        for key in list(C.MODEL_NAMES) + ["arima", "linear"]:
            d = load_pred(key, stock)
            if d is None: continue
            e = d[f"pred_h{h}"] - d[f"actual_h{h}"]
            r1 = diebold_mariano(e, naive[f"pred_h{h}"] - naive[f"actual_h{h}"], h=h)
            row = {"Stock": stock, "Horizon": h, "Model": ALL[key], "DM vs naive": r1["dm_stat"],
                   "p vs naive": r1["p_value"], "best model": ALL[best_key]}
            if key != best_key:
                r2 = diebold_mariano(e, best[f"pred_h{h}"] - best[f"actual_h{h}"], h=h)
                row.update({"DM vs best": r2["dm_stat"], "p vs best": r2["p_value"]})
            dm_rows.append(row)
dm = pd.DataFrame(dm_rows).round(4)
dm.to_csv(C.TABLES_DIR / "diebold_mariano.csv", index=False)
(C.TABLES_DIR / "diebold_mariano.tex").write_text(dm[dm.Horizon == 1].to_latex(index=False, float_format="%.3f",
    caption="Diebold--Mariano tests, 1-day horizon (HLN-corrected). Negative: lower squared error than the comparison.",
    label="tab:dm"))
dm[dm.Horizon == 1]
'''),
    md("## 4. Figures"),
    code(r'''
for h in C.HORIZONS:
    for metric, lab, lower in [("price_mape", "MAPE (%)", True), ("bal_acc", "Balanced accuracy (%)", False),
                               ("dir_acc", "Directional accuracy (%)", False)]:
        for stock in C.STOCKS:
            sub = res[res.Stock == stock]
            if f"{metric}@{h}" not in sub: continue
            fig, _ = plots.bar_compare(sub["Model"].tolist(), sub[f"{metric}@{h}"].to_numpy(),
                                       sub[f"{metric}@{h}_std"].to_numpy(), lab,
                                       f"{lab} — {stock}, {C.HORIZON_LABELS[h]}",
                                       f"compare_{metric}_{stock}_h{h}", highlight_min=lower)
            if h == 1 and metric == "bal_acc": plt.show()
            plt.close(fig)
'''),
    code(r'''
for stock in C.STOCKS:
    keys = [k for k in C.MODEL_NAMES if (C.PRED_DIR / f"{k}_{stock}.csv").exists()]
    if not keys: continue
    cols = 3; rows_ = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(14, 2.5 * rows_), sharex=True)
    for ax, key in zip(np.ravel(axes), keys):
        d = load_pred(key, stock).tail(120)
        dates = pd.to_datetime(d["target_date_h1"])
        ax.plot(dates, d["actual_h1"], color="#1f2937", lw=1.2, label="Actual")
        ax.plot(dates, d["pred_h1"], color="#2563eb", lw=1, label="Predicted")
        ax.set_title(C.SHORT_NAMES[key], fontsize=9); ax.tick_params(axis="x", rotation=30, labelsize=7)
    for ax in np.ravel(axes)[len(keys):]: ax.axis("off")
    np.ravel(axes)[0].legend(fontsize=7)
    fig.suptitle(f"{stock}: actual vs predicted (1 day ahead), last 120 test days", y=1.01)
    fig.tight_layout(); plots._save(fig, f"grid_actual_vs_pred_{stock}"); plt.show()
'''),
    code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for key in list(C.MODEL_NAMES) + ["naive", "linear"]:
    sub = res[res.key == key]
    if sub.empty: continue
    ph = [np.mean([[x[m] for x in r] for r in sub["per_horizon"]], 0) for m in
          ("rmse_improvement_vs_naive_pct", "bal_acc", "acc_top20")]
    style = dict(marker="o", lw=2.2 if key == C.PROPOSED_MODEL else 1, ls="--" if key in C.BASELINE_NAMES else "-")
    for ax, y in zip(axes, ph): ax.plot([str(h) for h in C.HORIZONS], y, label=ALL[key], **style)
axes[0].axhline(0, color="grey", ls="--"); axes[1].axhline(50, color="grey", ls="--")
axes[0].set(xlabel="horizon (trading days)", ylabel="%", title="ΔRMSE vs naive")
axes[1].set(xlabel="horizon (trading days)", ylabel="%", title="Balanced accuracy")
axes[2].set(xlabel="horizon (trading days)", ylabel="%", title="Accuracy, top-20% most confident")
axes[0].legend(fontsize=6, ncols=2); fig.tight_layout(); plots._save(fig, "horizon_summary"); plt.show()
'''),
    md("## 5. FP32 vs INT8 (ONNX Runtime, deployed variant)"),
    code(r'''
qrows = []
for key in C.MODEL_NAMES:
    for stock in C.STOCKS:
        p = C.METRICS_DIR / f"{key}_{stock}_quant.json"
        if not p.exists(): continue
        v = json.loads(p.read_text())["variants"]
        b = v.get("ONNX FP32") or v["PyTorch FP32"]
        q = v.get("ONNX INT8 (deployed)") or v.get("PyTorch INT8 (dynamic)")
        if q is None: continue
        qrows.append({"Model": C.SHORT_NAMES[key], "Stock": stock, "FP32 MB": b["size_mb"], "INT8 MB": q["size_mb"],
                      "Size ratio (%)": q["size_mb"] / b["size_mb"] * 100,
                      "FP32 ms": b["latency"]["mean_ms"], "INT8 ms": q["latency"]["mean_ms"],
                      "Speed-up": b["latency"]["mean_ms"] / q["latency"]["mean_ms"],
                      "ΔRMSE@1 (%)": (q["metrics"]["price_rmse@1"] / b["metrics"]["price_rmse@1"] - 1) * 100,
                      "FP32 BalAcc@1": b["metrics"]["bal_acc@1"], "INT8 BalAcc@1": q["metrics"]["bal_acc@1"]})
quant = pd.DataFrame(qrows)
if not quant.empty:
    qa = quant.groupby("Model").mean(numeric_only=True).round(3)
    qa.to_csv(C.TABLES_DIR / "quantization_summary.csv")
    (C.TABLES_DIR / "quantization_summary.tex").write_text(qa.to_latex(float_format="%.3f",
        caption="FP32 vs INT8 (ONNX Runtime), averaged over stocks.", label="tab:quant"))
    display(qa)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(qa["Size ratio (%)"], qa["ΔRMSE@1 (%)"], color="#2563eb")
    for m, r in qa.iterrows(): ax.annotate(m, (r["Size ratio (%)"], r["ΔRMSE@1 (%)"]), fontsize=7)
    ax.axhline(0, color="grey", ls="--")
    ax.set(xlabel="INT8 size as % of FP32", ylabel="RMSE change (%)", title="Quantization trade-off")
    fig.tight_layout(); plots._save(fig, "quant_tradeoff"); plt.show()
'''),
    md("## 6. Numbers for the paper"),
    code(r'''
def table_md(path):
    return pd.read_csv(path).to_markdown(index=False) if path.exists() else "(not run)"
lines = ["# Numbers for the paper (auto-generated by 21_final_comparison)\n"]
for name, f in [("Data coverage", "data_coverage.csv"), ("Dataset splits", "dataset_splits.csv"),
                ("Descriptive statistics", "descriptive_statistics.csv"), ("Baselines", "baselines.csv")]:
    lines.append(f"## {name}\n" + table_md(C.TABLES_DIR / f) + "\n")
for stock in C.STOCKS:
    for h in C.HORIZONS:
        lines.append(f"## Main results — {stock}, {C.HORIZON_LABELS[h]}\n" +
                     table_md(C.TABLES_DIR / f"main_results_{stock}_h{h}.csv") + "\n")
lines.append("## Ranking\n" + rank.to_markdown() + "\n")
lines.append("## Diebold–Mariano\n" + dm.to_markdown(index=False) + "\n")
if not quant.empty: lines.append("## Quantization (mean over stocks)\n" + qa.to_markdown() + "\n")
lines.append("## Automatic findings (check before using)\n")
for stock in C.STOCKS:
    for h in C.HORIZONS:
        sub = res[(res.Stock == stock) & ~res.baseline]
        if sub.empty or f"bal_acc@{h}" not in sub: continue
        b = sub.sort_values(f"price_rmse@{h}").iloc[0]
        d = sub.sort_values(f"bal_acc@{h}").iloc[-1]
        naive = res[(res.Stock == stock) & (res.key == "naive")]
        maj = naive[f"dir_acc@{h}"].iloc[0] if not naive.empty else float("nan")
        sig = dm[(dm.Stock == stock) & (dm.Horizon == h) & (dm["p vs naive"] < 0.05) & (dm["DM vs naive"] < 0)]
        lines.append(f"- {stock}, {C.HORIZON_LABELS[h]}: lowest RMSE = {b['Model']} ({b[f'rmse_improvement_vs_naive_pct@{h}']:+.2f}% vs naive; "
                     f"{len(sig)} models significantly better than naive). Best balanced accuracy = {d['Model']} "
                     f"({d[f'bal_acc@{h}']:.2f}%, dir. acc {d[f'dir_acc@{h}']:.2f}% vs always-up {maj:.2f}%).")
(C.RESULTS_DIR / "paper_numbers.md").write_text("\n".join(lines))
print("\n".join(lines[-(len(C.STOCKS) * len(C.HORIZONS)):]))
print("\nWrote results/paper_numbers.md")
'''),
]
write("21_final_comparison.ipynb", nb21)
