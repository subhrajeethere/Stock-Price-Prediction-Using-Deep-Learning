"""
High-level steps called by the model notebooks (03-13).

Every model notebook runs the same sequence with a different MODEL_KEY, so
all models get identical treatment (a reviewer can verify fairness here).

Saved results are reused: when the outputs of a finished experiment are found
on disk (see `has_saved`), the notebook loads and displays them instead of
training again. Set REUSE_SAVED=0 (see common/config.py) to retrain.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import plots
from .data import load_frame, load_split_dates
from .train import (DatasetCache, get_device, model_for, results_table, run_seeds,
                    save_experiment, tune)
from .utils import _jsonable

HL = C.HORIZON_LABELS


def _display(obj):
    try:
        from IPython.display import display
        display(obj)
    except Exception:
        print(obj)


def _show(fig):
    import matplotlib.pyplot as plt
    try:
        from IPython.display import display
        display(fig)
    except Exception:
        pass
    plt.close(fig)


def _show_saved_plot(name: str) -> bool:
    """Display results/plots/<name>.png if it exists (used when reusing saved results)."""
    path = C.PLOTS_DIR / f"{name}.png"
    if not path.exists():
        print(f"(saved figure results/plots/{name}.png not found)")
        return False
    try:
        from IPython.display import Image, display
        display(Image(filename=str(path)))
    except Exception:
        print(f"saved figure: {path}")
    return True


# --------------------------------------------------------------------------
# Reusing saved results (no retraining)
# --------------------------------------------------------------------------
def saved_paths(model_key: str, stock: str) -> dict:
    return {"metrics": C.METRICS_DIR / f"{model_key}_{stock}.json",
            "predictions": C.PRED_DIR / f"{model_key}_{stock}.csv",
            "weights": C.MODELS_DIR / model_key / stock / "model_fp32.pt"}


def has_saved(model_key: str, stock: str) -> bool:
    """True if the metrics and the test predictions of this experiment are on disk."""
    sp = saved_paths(model_key, stock)
    return sp["metrics"].exists() and sp["predictions"].exists()


def load_saved(model_key: str, stock: str, cache) -> dict:
    """Rebuild the result of a finished experiment from the files it saved.

    Nothing is trained and no saved file is changed. The selected model is
    re-created from its saved configuration and weights; if the weights are
    not on disk the model is None and the notebook shows the saved summaries
    and figures instead."""
    sp = saved_paths(model_key, stock)
    d = json.loads(sp["metrics"].read_text())
    cfg = d["config"]
    params = cfg["params"]
    ds = cache.get(int(cfg.get("lookback", params.get("lookback", C.LOOKBACK))))
    runs = d["runs"]
    seed = cfg.get("selected_seed")
    sel = next((i for i, r in enumerate(runs) if r.get("seed") == seed), 0)
    model = None
    if sp["weights"].exists():
        try:
            import torch
            model = model_for(model_key, ds, params)
            model.load_state_dict(torch.load(sp["weights"], map_location="cpu"))
            model.eval()
        except Exception as e:                      # keep going with the saved outputs
            print(f"   (saved weights could not be loaded: {e})")
            model = None
    return {"model_key": model_key, "stock": stock, "params": params, "dataset": ds,
            "runs": runs, "aggregate": d["aggregate"], "selected_index": sel,
            "selected_seed": seed, "selected_metrics": d["selected"],
            "selected_model": model, "selected_history": None,
            "ensemble_metrics": d["ensemble"], "n_params": cfg.get("n_params"),
            "tuning": d.get("tuning"), "loaded": True}


# --------------------------------------------------------------------------
def load_caches(feature_set: str = C.FEATURE_SET) -> dict:
    caches = {}
    for stock in C.STOCKS:
        frame = load_frame(stock, feature_set)
        caches[stock] = DatasetCache(frame, stock, split_dates=load_split_dates(frame))
        ds = caches[stock].get(C.LOOKBACK)
        print(f"{stock:9s} features={len(ds.feature_columns)} groups={list(ds.groups)} | "
              f"train={len(ds.anchors['train'])} val={len(ds.anchors['val'])} "
              f"test={len(ds.anchors['test'])} | test anchors "
              f"{ds.anchor_dates('test')[0].date()} → {ds.anchor_dates('test')[-1].date()}")
    return caches


def tune_all(model_key: str, caches: dict, reuse: bool = True) -> dict:
    """Optuna on the validation loss; saved results are reused after a disconnect."""
    best = {}
    for stock, cache in caches.items():
        path = C.METRICS_DIR / f"{model_key}_{stock}_tuning.json"
        if reuse and path.exists() and not C.FAST_MODE:
            best[stock] = json.loads(path.read_text())
            print(f"{stock}: reusing saved tuning ({best[stock]['info']['n_trials_completed']} trials)")
            continue
        print(f"{stock}: tuning {C.MODEL_NAMES[model_key]} ({C.N_TRIALS} trials, "
              f"timeout {C.TUNE_TIMEOUT_SEC // 60} min) ...")
        params, info, study = tune(model_key, cache)
        study.trials_dataframe().to_csv(C.METRICS_DIR / f"{model_key}_{stock}_trials.csv",
                                        index=False)
        best[stock] = {"params": params, "info": info}
        path.write_text(json.dumps(_jsonable(best[stock]), indent=2))
        print(f"   best val loss {info['best_val_loss']:.4f} | {info['n_trials_completed']} complete, "
              f"{info['n_trials_pruned']} pruned | {info['tuning_time_sec'] / 60:.1f} min")
    _display(pd.DataFrame({s: b["params"] for s, b in best.items()}))
    return best


def train_all(model_key: str, caches: dict, best: dict, reuse: bool | None = None) -> dict:
    """Train with every seed and save, or (default) load the saved results of a
    finished experiment. reuse=None follows C.REUSE_SAVED."""
    reuse = C.REUSE_SAVED if reuse is None else reuse
    results = {}
    for stock, cache in caches.items():
        if reuse and has_saved(model_key, stock):
            res = load_saved(model_key, stock, cache)
            print(f"\n=== {C.MODEL_NAMES[model_key]} | {stock} | loaded saved results "
                  f"({len(res['runs'])} seeds, no training) ===")
            hl = res["dataset"].horizons[-1]
            for m in res["runs"]:
                print(f"  seed {m.get('seed', '?'):>5}: val={m['best_val_loss']:.4f} | 1d: "
                      f"RMSE=₹{m['price_rmse@1']:.2f} MAPE={m['price_mape@1']:.3f}% "
                      f"R²={m['price_r2@1']:.4f} Dir={m['dir_acc@1']:.1f}% "
                      f"BalAcc={m['bal_acc@1']:.1f}% | {hl}d Dir={m[f'dir_acc@{hl}']:.1f}%")
            print(f"  selected seed (lowest validation loss): {res['selected_seed']}"
                  + ("" if res["selected_model"] is not None else
                     " | weights not found on disk: showing saved summaries and figures"))
            results[stock] = res
            continue
        print(f"\n=== {C.MODEL_NAMES[model_key]} | {stock} | {len(C.SEEDS)} seeds ===")
        res = run_seeds(model_key, cache, best[stock]["params"], device=get_device())
        save_experiment(res, tuning_info=best[stock]["info"])
        results[stock] = res
    print(f"\nTest-set results, mean ± std over {len(C.SEEDS)} seeds:")
    _display(results_table(results))
    return results


def show_architecture(model_key: str, results: dict):
    from .summary import architecture_summary, hyperparameter_table
    for stock, res in results.items():
        ds = res["dataset"]
        print(f"\n{'=' * 100}\n{C.MODEL_NAMES[model_key]} — {stock} (selected seed "
              f"{res['selected_seed']}, lookback {ds.lookback}, {len(ds.feature_columns)} "
              f"features)\n{'=' * 100}")
        _display(hyperparameter_table(res["params"]).T)
        if res["selected_model"] is None:           # reused results, weights not on disk
            saved = C.SUMMARY_DIR / f"{model_key}_{stock}_fp32.txt"
            print(saved.read_text() if saved.exists() else
                  "(model weights and saved summary not found)")
            continue
        print(res["selected_model"])
        print(architecture_summary(res["selected_model"], ds.lookback, len(ds.feature_columns),
                                   f"{model_key}_{stock}_fp32"))


def show_training_curves(model_key: str, results: dict):
    for stock, res in results.items():
        if res.get("selected_history") is None:     # reused results: show the saved figure
            _show_saved_plot(f"{model_key}_{stock}_loss")
            continue
        fig, _ = plots.loss_curves(res["selected_history"],
                                   f"{C.MODEL_NAMES[model_key]} — {stock}: training curves",
                                   f"{model_key}_{stock}_loss")
        _show(fig)


def prediction_table(model_key: str, stock: str, h: int = 1) -> pd.DataFrame:
    df = pd.read_csv(C.PRED_DIR / f"{model_key}_{stock}.csv", parse_dates=["anchor_date"])
    t = pd.DataFrame({
        "Forecast made on": df["anchor_date"].dt.date,
        "Last close (₹)": df["anchor_price"].round(2),
        f"Actual price in {HL.get(h, h)} (₹)": df[f"actual_h{h}"].round(2),
        "Predicted price (₹)": df[f"pred_h{h}"].round(2),
        "80% range (₹)": [f"{a:,.0f} – {b:,.0f}" for a, b in zip(df[f"lo_h{h}"], df[f"hi_h{h}"])],
        "P(up)": df[f"prob_up_h{h}"].round(3),
        "Actual direction": np.where(df[f"actual_h{h}"] > df["anchor_price"], "▲ Up", "▼ Down"),
        "Predicted direction": np.where(df[f"prob_up_h{h}"] > 0.5, "▲ Up", "▼ Down"),
    })
    t["Correct?"] = np.where(t["Actual direction"] == t["Predicted direction"], "✓", "✗")
    t.to_csv(C.TABLES_DIR / f"raw_predictions_{model_key}_{stock}_h{h}.csv", index=False)
    return t


def show_predictions(model_key: str, results: dict, n: int = 10):
    for stock in results:
        for h in C.HORIZONS:
            t = prediction_table(model_key, stock, h)
            if h in (1, C.HORIZONS[-1]):
                print(f"\n{C.MODEL_NAMES[model_key]} — {stock}, {HL.get(h, h)} ahead: last {n} test "
                      f"forecasts (full table: results/tables/raw_predictions_{model_key}_{stock}_h{h}.csv)")
                _display(t.tail(n).reset_index(drop=True))


METRIC_ROWS = [("price_rmse", "RMSE (₹)"), ("price_mse", "MSE"), ("price_mae", "MAE (₹)"),
               ("price_mape", "MAPE (%)"), ("price_r2", "R²"), ("naive_price_rmse", "Naive RMSE (₹)"),
               ("naive_price_r2", "Naive R²"), ("rmse_improvement_vs_naive_pct", "ΔRMSE vs naive (%)"),
               ("ret_r2_oos", "R²_OOS (returns)"), ("dir_acc", "Dir. accuracy (%)"),
               ("majority_acc", "Majority-class acc. (%)"), ("bal_acc", "Balanced acc. (%)"),
               ("precision", "Precision (%)"), ("recall", "Recall (%)"), ("f1", "F1 (%)"),
               ("mcc", "MCC"), ("auc", "AUC"), ("brier", "Brier score"),
               ("dir_acc_big_moves", "Dir. acc. on larger moves (%)"),
               ("acc_top10", "Acc. top-10% confident (%)"), ("acc_top20", "Acc. top-20% confident (%)"),
               ("acc_top30", "Acc. top-30% confident (%)"), ("dir_acc_from_return", "Dir. acc. from return head (%)"),
               ("range_coverage", "80% range coverage (%)"), ("dir_pvalue_vs_50", "p-value acc ≠ 50% (1-day only)")]


def metrics_frame(m: dict) -> pd.DataFrame:
    cols = {}
    for d in m["per_horizon"]:
        cols[HL.get(d["h"], d["h"])] = {lab: d.get(k, np.nan) for k, lab in METRIC_ROWS}
    return pd.DataFrame(cols)


def show_metrics(model_key: str, results: dict):
    for stock, res in results.items():
        print(f"\n{C.MODEL_NAMES[model_key]} — {stock}: test metrics of the selected model "
              f"(seed chosen on validation)")
        _display(metrics_frame(res["selected_metrics"]).round(4))
        print("5-seed ensemble (average of the 5 models):")
        _display(metrics_frame(res["ensemble_metrics"]).round(4).loc[
            ["RMSE (₹)", "MAPE (%)", "R²", "Dir. accuracy (%)", "Balanced acc. (%)", "MCC",
             "Acc. top-20% confident (%)"]])


def show_plots(model_key: str, results: dict):
    name = C.MODEL_NAMES[model_key]
    for stock, res in results.items():
        df = pd.read_csv(C.PRED_DIR / f"{model_key}_{stock}.csv", parse_dates=["anchor_date"])
        ds = res["dataset"]
        h0 = C.HORIZONS[0]
        d1 = ds.future_dates("test", h0)
        fig, _ = plots.actual_vs_pred(np.asarray(d1), df[f"actual_h{h0}"].to_numpy(),
                                      {f"{name} (predicted)": df[f"pred_h{h0}"].to_numpy()},
                                      f"{name} — {stock}: actual vs predicted ({HL.get(h0)})",
                                      f"{model_key}_{stock}_actual_vs_pred")
        _show(fig)
        for h in C.HORIZONS[1:]:
            fig, _ = plots.range_forecast(np.asarray(ds.future_dates("test", h)),
                                          df[f"actual_h{h}"], df[f"pred_h{h}"], df[f"lo_h{h}"],
                                          df[f"hi_h{h}"],
                                          f"{name} — {stock}: {HL.get(h)} ahead, with 80% range",
                                          f"{model_key}_{stock}_range_h{h}")
            _show(fig)
        fig, _ = plots.error_analysis(np.asarray(d1), df[f"actual_h{h0}"], df[f"pred_h{h0}"],
                                      f"{name} — {stock}: error analysis ({HL.get(h0)})",
                                      f"{model_key}_{stock}_errors")
        _show(fig)
        ph = res["selected_metrics"]["per_horizon"]
        fig, _ = plots.confusion(ph[0]["confusion"], f"{name} — {stock}: 1-day direction",
                                 f"{model_key}_{stock}_confusion")
        _show(fig)
        fig, _ = plots.per_horizon(ph, f"{name} — {stock}: accuracy by horizon",
                                   f"{model_key}_{stock}_horizon")
        _show(fig)
        fig, _ = plots.coverage_curves(ph, f"{name} — {stock}: accuracy vs confidence",
                                       f"{model_key}_{stock}_coverage")
        _show(fig)


def show_saved_quantization(model_key: str, stock: str) -> dict | None:
    """Display the saved FP32-vs-INT8 comparison of a finished experiment."""
    jpath = C.METRICS_DIR / f"{model_key}_{stock}_quant.json"
    tpath = C.TABLES_DIR / f"quant_{model_key}_{stock}.csv"
    if not (jpath.exists() and tpath.exists()):
        return None
    q = json.loads(jpath.read_text())
    if q.get("onnx_max_abs_diff_vs_torch") is not None:
        print(f"ONNX exporter: {q.get('onnx_exporter')} | max |ONNX − PyTorch| = "
              f"{q['onnx_max_abs_diff_vs_torch']:.2e} | INT8 ops: "
              f"{(q.get('onnx_int8_info') or {}).get('op_types')}")
    for k, v in (q.get("errors") or {}).items():
        print(f"WARNING {k}: {v}")
    t = pd.read_csv(tpath)
    for h in (C.HORIZONS[0], C.HORIZONS[-1]):
        print(f"FP32 vs INT8, {HL.get(h)} ahead:")
        _display(t[t["horizon"] == h].drop(columns="horizon").dropna(axis=1, how="all")
                 .set_index("Variant"))
    layers = C.SUMMARY_DIR / f"{model_key}_{stock}_int8_torch_layers.csv"
    if layers.exists():
        print("\nPyTorch dynamic-INT8 model (layers):")
        _display(pd.read_csv(layers))
    graph = C.SUMMARY_DIR / f"{model_key}_{stock}_int8_onnx.txt"
    if graph.exists():
        text = graph.read_text()
        print("\n" + text.split("\n\nweights:")[0])   # header + operator counts
    _show_saved_plot(f"{model_key}_{stock}_fp32_vs_int8")
    return q


def quantize_all(model_key: str, results: dict, reuse: bool | None = None) -> dict:
    """Quantize and benchmark, or (default) display the saved comparison of a
    finished experiment so sizes, latencies and metrics stay as reported."""
    from .quantize import (comparison_table, onnx_graph_summary, quantize_and_compare,
                           torch_quantized_summary)
    from .train import model_dir
    reuse = C.REUSE_SAVED if reuse is None else reuse
    out = {}
    name = C.MODEL_NAMES[model_key]
    for stock, res in results.items():
        ds = res["dataset"]
        print(f"\n{'=' * 100}\nINT8 quantization — {name} — {stock}\n{'=' * 100}")
        if reuse and res.get("loaded"):
            saved = show_saved_quantization(model_key, stock)
            if saved is not None:
                out[stock] = saved
                continue
            if res["selected_model"] is None:
                print("(no saved quantization results and no model weights on disk)")
                continue
        q = quantize_and_compare(res["selected_model"], ds, model_dir(model_key, stock))
        for k in ("torch_int8_error", "onnx_error"):
            if k in q:
                print(f"WARNING {k}: {q[k]}")
        if "onnx_max_abs_diff_vs_torch" in q:
            print(f"ONNX exporter: {q['onnx_exporter']} | max |ONNX − PyTorch| = "
                  f"{q['onnx_max_abs_diff_vs_torch']:.2e} | INT8 ops: "
                  f"{q.get('onnx_int8_info', {}).get('op_types')}")
        tables = {h: comparison_table(q, h) for h in C.HORIZONS}
        for h in (C.HORIZONS[0], C.HORIZONS[-1]):
            print(f"FP32 vs INT8, {HL.get(h)} ahead:")
            _display(tables[h])
        pd.concat(tables, names=["horizon"]).to_csv(C.TABLES_DIR / f"quant_{model_key}_{stock}.csv")
        if "torch_int8_model" in q:
            print("\nPyTorch dynamic-INT8 model (module tree):")
            print(q["torch_int8_model"])
            qs = torch_quantized_summary(q["torch_int8_model"])
            _display(qs)
            qs.to_csv(C.SUMMARY_DIR / f"{model_key}_{stock}_int8_torch_layers.csv", index=False)
        summaries = {}
        for variant, fname in (("fp32", "model_fp32.onnx"), ("int8", "model_int8.onnx")):
            p = model_dir(model_key, stock) / fname
            if p.exists():
                try:
                    summaries[variant] = onnx_graph_summary(p)
                except Exception as e:
                    print(f"(ONNX summary unavailable: {e})")
        if "int8" in summaries:
            g8, g32 = summaries["int8"], summaries.get("fp32", {})
            print(f"\nONNX INT8 graph: {g8['n_nodes']} nodes (FP32: {g32.get('n_nodes')}), opset "
                  f"{g8['opset']}, INT8 share of weights = {g8['int8_weight_fraction'] * 100:.1f}%")
            print("Quantized operators:", g8["quantized_ops"])
            print("Weight elements by dtype:", g8["elements_by_dtype"])
            ops = pd.DataFrame({"FP32 graph": pd.Series(g32.get("op_counts", {})),
                                "INT8 graph": pd.Series(g8["op_counts"])}).fillna(0).astype(int)
            _display(ops)
            g8["initializers"].to_csv(C.SUMMARY_DIR / f"{model_key}_{stock}_int8_onnx_weights.csv",
                                      index=False)
            (C.SUMMARY_DIR / f"{model_key}_{stock}_int8_onnx.txt").write_text(
                f"ONNX INT8 graph summary — {name} — {stock}\nnodes: {g8['n_nodes']}\n"
                f"quantized ops: {g8['quantized_ops']}\nweights by dtype: {g8['elements_by_dtype']}\n"
                f"INT8 weight fraction: {g8['int8_weight_fraction']:.4f}\n\nop counts:\n"
                f"{ops.to_string()}\n\nweights:\n{g8['initializers'].to_string()}\n")
        P0 = ds.anchor_prices("test")
        preds = {v: P0 * np.exp(x["decoded"]["ret"][:, 0]) for v, x in q["variants"].items()}
        fig, _ = plots.actual_vs_pred(np.asarray(ds.future_dates("test", C.HORIZONS[0])),
                                      ds.future_prices("test")[:, 0], preds,
                                      f"{name} — {stock}: FP32 vs INT8",
                                      f"{model_key}_{stock}_fp32_vs_int8")
        _show(fig)
        save = {"onnx_exporter": q.get("onnx_exporter"),
                "onnx_max_abs_diff_vs_torch": q.get("onnx_max_abs_diff_vs_torch"),
                "onnx_int8_info": q.get("onnx_int8_info"),
                "int8_weight_fraction": summaries.get("int8", {}).get("int8_weight_fraction"),
                "errors": {k: q[k] for k in ("torch_int8_error", "onnx_error") if k in q},
                "variants": {v: {"size_mb": x["size_mb"], "latency": x["latency"],
                                 "metrics": {k: val for k, val in x["metrics"].items()
                                             if k != "per_horizon"}}
                             for v, x in q["variants"].items()}}
        (C.METRICS_DIR / f"{model_key}_{stock}_quant.json").write_text(
            json.dumps(_jsonable(save), indent=2))
        out[stock] = q
    return out


def list_exports(model_key: str):
    for stock in C.STOCKS:
        d = C.MODELS_DIR / model_key / stock
        files = sorted(p.name + f" ({p.stat().st_size / 1e3:.1f} KB)" for p in d.glob("*"))
        print(f"models/{model_key}/{stock}/: " + ", ".join(files))
