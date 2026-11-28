"""
Training, multi-task loss, Optuna tuning (validation set only) and the
multi-seed protocol shared by every model notebook (version 2).

Protocol
--------
1. Tune hyperparameters with Optuna on the VALIDATION loss (same budget for
   every model). The test set is never touched during tuning.
2. Retrain the best configuration with 5 seeds (early stopping on validation).
3. Evaluate each seed ONCE on the test set -> mean +/- std.
4. The deployed model is the seed with the lowest VALIDATION loss.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .data import StockDataset, build_dataset, save_scalers
from .metrics import aggregate_runs, evaluate_forecast
from .models import TRAIN_DEFAULTS, build_model, count_parameters, suggest_params
from .outputs import average, decode
from .utils import _jsonable, predictions_frame


# --------------------------------------------------------------------------
def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DatasetCache:
    """One StockDataset per lookback; every lookback uses the same anchor dates."""

    def __init__(self, frame: pd.DataFrame, key: str, **dataset_kwargs):
        self.frame, self.key, self.kw, self._cache = frame, key, dataset_kwargs, {}

    def get(self, lookback: int) -> StockDataset:
        if lookback not in self._cache:
            self._cache[lookback] = build_dataset(self.frame, self.key, lookback=lookback,
                                                  **self.kw)
        return self._cache[lookback]


def model_for(key: str, ds: StockDataset, params: dict) -> nn.Module:
    return build_model(key, len(ds.feature_columns), ds.lookback, len(ds.horizons), params)


# --------------------------------------------------------------------------
# Multi-task loss
# --------------------------------------------------------------------------
class MultiTaskLoss(nn.Module):
    """Return MSE + masked direction BCE + quantile (pinball) loss.

    Training: the three terms are weighted by learned uncertainties
    (Kendall et al., 2018): sum_i exp(-s_i) * L_i + s_i.
    Validation / model selection: the plain, unweighted sum (a fixed yardstick).
    """

    def __init__(self, n_h: int, use_dir: bool = True, learn_weights: bool = True):
        super().__init__()
        self.n_h, self.use_dir = n_h, use_dir
        self.log_vars = nn.Parameter(torch.zeros(3), requires_grad=learn_weights)
        self.q = torch.tensor(C.QUANTILES)

    def parts(self, out, y, lab, mask):
        k = self.n_h
        l_ret = F.mse_loss(out[:, :k], y)
        bce = F.binary_cross_entropy_with_logits(out[:, k:2 * k], lab, reduction="none")
        l_dir = (bce * mask).sum() / mask.sum().clamp_min(1.0)
        q = self.q.to(out.device)
        l_q = 0.0
        for j in range(2):
            e = y - out[:, (2 + j) * k:(3 + j) * k]
            l_q = l_q + torch.maximum(q[j] * e, (q[j] - 1) * e).mean()
        return l_ret, l_dir, l_q

    def forward(self, out, y, lab, mask):
        l_ret, l_dir, l_q = self.parts(out, y, lab, mask)
        s = self.log_vars.clamp(-4, 4)
        terms = [l_ret, l_dir if self.use_dir else 0.0 * l_dir, l_q]
        return sum(torch.exp(-s[i]) * t + (s[i] if (i != 1 or self.use_dir) else 0.0)
                   for i, t in enumerate(terms))

    @torch.no_grad()
    def plain(self, out, y, lab, mask):
        l_ret, l_dir, l_q = self.parts(out, y, lab, mask)
        return float(l_ret + (l_dir if self.use_dir else 0.0) + l_q)


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
def _tensors(ds: StockDataset, split: str, device):
    lab, mask = ds.dir_labels(split)
    return (torch.from_numpy(ds.X[split]).to(device), torch.from_numpy(ds.Y[split]).to(device),
            torch.from_numpy(lab).to(device), torch.from_numpy(mask).to(device))


@torch.no_grad()
def predict_raw(model, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch_size]).to(device)).float().cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.concatenate(out, axis=0)


def predict(model, ds: StockDataset, split: str, use_dir_head: bool = True) -> dict:
    d = decode(predict_raw(model, ds.X[split]), ds.target_scaler, len(ds.horizons))
    if not use_dir_head:
        d["prob"] = (d["ret"] > 0).astype(float)
    return d


def evaluate(ds: StockDataset, split: str, d: dict) -> dict:
    return evaluate_forecast(ds.anchor_prices(split), ds.Y_raw[split], d["ret"], ds.horizons,
                             prob_up=d["prob"], q_lo=d["lo"], q_hi=d["hi"],
                             big_move_thr=ds.dir_threshold)


def _val_loss(model, crit, Xv, Yv, Lv, Mv):
    model.eval()
    with torch.no_grad():
        outs = [model(Xv[i:i + 512]) for i in range(0, len(Xv), 512)]
    return crit.plain(torch.cat(outs), Yv, Lv, Mv)


def train_model(model: nn.Module, ds: StockDataset, params: dict, seed: int,
                max_epochs: int = C.MAX_EPOCHS, patience: int = C.PATIENCE, device=None,
                trial=None, verbose: bool = False, use_dir_head: bool = True) -> dict:
    """AdamW + ReduceLROnPlateau + early stopping on the validation loss.
    Mini-batches are shuffled within the TRAINING split only."""
    set_seed(seed)
    device = device or get_device()
    model.to(device)
    Xt, Yt, Lt, Mt = _tensors(ds, "train", device)
    Xv, Yv, Lv, Mv = _tensors(ds, "val", device)
    crit = MultiTaskLoss(len(ds.horizons), use_dir=use_dir_head).to(device)
    bs = int(params.get("batch_size", TRAIN_DEFAULTS["batch_size"]))
    opt = torch.optim.AdamW(list(model.parameters()) + list(crit.parameters()),
                            lr=params.get("lr", TRAIN_DEFAULTS["lr"]),
                            weight_decay=params.get("weight_decay", TRAIN_DEFAULTS["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=C.LR_PATIENCE)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "lr": []}
    best, best_state, best_epoch, wait, stopped = float("inf"), None, -1, 0, "max_epochs"
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(device)
        tot, finite = 0.0, True
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xt[idx]), Yt[idx], Lt[idx], Mt[idx])
            if not torch.isfinite(loss):
                finite = False
                break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            opt.step()
            tot += loss.item() * len(idx)
        val = _val_loss(model, crit, Xv, Yv, Lv, Mv) if finite else float("nan")
        if not finite or not math.isfinite(val):           # diverged: stop this run
            stopped = "non-finite loss"
            if trial is not None:
                import optuna
                raise optuna.TrialPruned()
            break
        sched.step(val)
        hist["train_loss"].append(tot / len(Xt))
        hist["val_loss"].append(val)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if verbose and epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  train {tot / len(Xt):.4f}  val {val:.4f}")
        if val < best - 1e-7:
            best, best_epoch, wait = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if trial is not None:
            trial.report(val, epoch)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if wait >= patience:
            stopped = "early stopping"
            break
    if best_state is None:
        raise FloatingPointError("Training diverged in the first epoch (NaN/inf loss). "
                                 "Lower the learning rate or check the input data.")
    model.load_state_dict(best_state)
    if stopped == "non-finite loss":
        print(f"  ! seed {seed}: loss became non-finite at epoch {len(hist['val_loss'])}; "
              f"using the best weights from epoch {best_epoch}")
    return {"best_val_loss": best, "best_epoch": best_epoch, "epochs_run": len(hist["val_loss"]),
            "train_time_sec": time.time() - t0, "history": hist, "stopped": stopped,
            "loss_weights": torch.exp(-crit.log_vars.detach().clamp(-4, 4)).cpu().tolist()}


# --------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------
def tune(model_key: str, cache: DatasetCache, n_trials=C.N_TRIALS, timeout=C.TUNE_TIMEOUT_SEC,
         device=None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = device or get_device()

    def objective(trial):
        p = suggest_params(trial, model_key, C.LOOKBACK_CHOICES)
        ds = cache.get(p["lookback"])
        set_seed(C.TUNE_SEED)
        model = model_for(model_key, ds, p)
        try:
            res = train_model(model, ds, p, seed=C.TUNE_SEED, max_epochs=C.TUNE_MAX_EPOCHS,
                              patience=C.TUNE_PATIENCE, device=device, trial=trial)
        except FloatingPointError:
            raise optuna.TrialPruned()
        except RuntimeError as e:                       # e.g. CUDA out of memory
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                raise optuna.TrialPruned()
            raise
        return res["best_val_loss"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=C.TUNE_SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5,
                                                                   n_warmup_steps=5),
                                study_name=f"{model_key}_{cache.key}")
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not done:
        raise RuntimeError("No Optuna trial completed; check the smoke test output.")
    info = {"n_trials_completed": len(done),
            "n_trials_pruned": len([t for t in study.trials if t.state.name == "PRUNED"]),
            "best_val_loss": study.best_value, "tuning_time_sec": time.time() - t0}
    return dict(study.best_params), info, study


# --------------------------------------------------------------------------
# Multi-seed experiment
# --------------------------------------------------------------------------
def run_on_dataset(model_key: str, ds: StockDataset, params: dict, seeds=C.SEEDS, device=None,
                   verbose=True, use_dir_head=True, splits=("test",)) -> dict:
    device = device or get_device()
    runs, preds, models, histories, val_preds = [], [], [], [], []
    for seed in seeds:
        set_seed(seed)
        model = model_for(model_key, ds, params)
        tr = train_model(model, ds, params, seed=seed, device=device, use_dir_head=use_dir_head)
        d = predict(model, ds, "test", use_dir_head)
        m = evaluate(ds, "test", d)
        m.update({"seed": seed, "best_val_loss": tr["best_val_loss"],
                  "best_epoch": tr["best_epoch"], "epochs_run": tr["epochs_run"],
                  "train_time_sec": tr["train_time_sec"], "loss_weights": tr["loss_weights"]})
        if "val" in splits:
            m["val"] = evaluate(ds, "val", predict(model, ds, "val", use_dir_head))
        if verbose:
            print(f"  seed {seed:>5}: val={tr['best_val_loss']:.4f} | 1d: RMSE=₹{m['price_rmse@1']:.2f} "
                  f"MAPE={m['price_mape@1']:.3f}% R²={m['price_r2@1']:.4f} "
                  f"Dir={m['dir_acc@1']:.1f}% BalAcc={m['bal_acc@1']:.1f}% | "
                  f"{ds.horizons[-1]}d Dir={m[f'dir_acc@{ds.horizons[-1]}']:.1f}%")
        runs.append(m); preds.append(d); models.append(model.cpu()); histories.append(tr["history"])
    sel = int(np.argmin([r["best_val_loss"] for r in runs]))        # chosen on VALIDATION
    ens = average(preds)
    total, trainable = count_parameters(models[sel])
    return {"model_key": model_key, "stock": ds.key, "params": params, "dataset": ds,
            "runs": runs, "aggregate": aggregate_runs(runs, ds.horizons), "selected_index": sel,
            "selected_seed": seeds[sel], "selected_metrics": runs[sel],
            "selected_model": models[sel], "selected_history": histories[sel],
            "ensemble_metrics": evaluate(ds, "test", ens), "test_preds": preds,
            "ensemble_preds": ens, "n_params": total, "n_trainable": trainable}


def run_seeds(model_key: str, cache: DatasetCache, params: dict, seeds=C.SEEDS, **kw) -> dict:
    return run_on_dataset(model_key, cache.get(int(params.get("lookback", C.LOOKBACK))), params,
                          seeds, **kw)


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def model_dir(model_key: str, stock: str):
    d = C.MODELS_DIR / model_key / stock
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_experiment(res: dict, tuning_info: dict | None = None, tag: str = "") -> dict:
    key, stock, ds = res["model_key"], res["stock"], res["dataset"]
    name = f"{key}{tag}"
    d = model_dir(name, stock)
    torch.save(res["selected_model"].state_dict(), d / "model_fp32.pt")
    cfg = {"model_key": key, "model_name": C.MODEL_NAMES.get(key, key), "stock": stock,
           "ticker": C.STOCKS.get(stock, stock), "n_features": len(ds.feature_columns),
           "lookback": ds.lookback, "horizons": ds.horizons, "params": res["params"],
           "selected_seed": res["selected_seed"], "n_params": res["n_params"],
           "feature_set": C.FEATURE_SET,
           "train_period": [str(ds.anchor_dates("train")[0].date()),
                            str(ds.anchor_dates("train")[-1].date())],
           "test_period": [str(ds.anchor_dates("test")[0].date()),
                           str(ds.anchor_dates("test")[-1].date())]}
    (d / "config.json").write_text(json.dumps(_jsonable(cfg), indent=2))
    save_scalers(ds, d / "scaler.json")
    payload = {"config": cfg, "tuning": tuning_info, "aggregate": res["aggregate"],
               "selected": res["selected_metrics"], "ensemble": res["ensemble_metrics"],
               "runs": res["runs"]}
    (C.METRICS_DIR / f"{name}_{stock}.json").write_text(json.dumps(_jsonable(payload), indent=2))
    sel = res["test_preds"][res["selected_index"]]
    predictions_frame(ds, sel, res["ensemble_preds"]).to_csv(C.PRED_DIR / f"{name}_{stock}.csv",
                                                             index=False)
    return payload


HEADLINE_TABLE = [("price_rmse", "RMSE (₹)", "{:.2f}"), ("price_mape", "MAPE (%)", "{:.3f}"),
                  ("price_r2", "R²", "{:.4f}"), ("dir_acc", "Dir. acc (%)", "{:.2f}"),
                  ("bal_acc", "Bal. acc (%)", "{:.2f}"), ("mcc", "MCC", "{:.3f}"),
                  ("acc_top20", "Acc top-20% (%)", "{:.2f}"),
                  ("rmse_improvement_vs_naive_pct", "ΔRMSE vs naive (%)", "{:+.2f}")]


def results_table(results: dict) -> pd.DataFrame:
    rows = []
    for stock, res in results.items():
        agg = res["aggregate"]
        for h in res["dataset"].horizons:
            row = {"Stock": stock, "Horizon": C.HORIZON_LABELS.get(h, f"{h}d")}
            for k, lab, fmt in HEADLINE_TABLE:
                v = agg.get(f"{k}@{h}")
                row[lab] = "—" if v is None else f"{fmt.format(v['mean'])} ± {fmt.format(v['std']).lstrip('+')}"
            rows.append(row)
    return pd.DataFrame(rows).set_index(["Stock", "Horizon"])
