"""
Smoke test: run this FIRST on Colab (about 5-10 minutes on a T4 GPU).

    python -m tests.smoke_test

Uses simulated prices and context series (no download) and checks every
part of the pipeline that needs PyTorch:
  * features, leakage checks, all 11 models (forward pass, 2 epochs, all heads)
  * torchinfo summaries, ONNX export, ONNX + PyTorch INT8 quantization
  * the multi-seed protocol, saving, notebook display steps, Optuna (1 trial)
  * reloading saved results without training, the dashboard inference path
Outputs go to a temporary folder; results/ and models/ are not touched.
"""
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import config as C  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="smoke_"))
for name in ("MODELS_DIR", "METRICS_DIR", "PRED_DIR", "PLOTS_DIR", "SUMMARY_DIR", "TABLES_DIR"):
    p = TMP / name.lower()
    p.mkdir()
    setattr(C, name, p)
C.SEEDS, C.MAX_EPOCHS, C.PATIENCE = [1, 2], 2, 2
C.N_TRIALS, C.TUNE_MAX_EPOCHS, C.TUNE_PATIENCE, C.LOOKBACK_CHOICES = 1, 1, 1, [60]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
from common import data as D  # noqa: E402
from tests.synthetic import make_universe  # noqa: E402


def main():
    import torch
    import common.notebook as nbk
    from common.metrics import evaluate_forecast  # noqa: F401
    from common.models import count_parameters
    from common.quantize import comparison_table, quantize_and_compare
    from common.summary import architecture_summary
    from common.train import (DatasetCache, evaluate, model_for, predict, run_seeds,
                              save_experiment, train_model, tune)
    for mod in (nbk,):
        mod.C = C
    ok, failed = [], []
    t0 = time.time()
    raw, ext = make_universe(n_days=2600)
    D.check_feature_causality(raw, ext, n_cutoffs=2)
    frame = D.build_frame(raw, ext)
    sd = D.compute_split_dates(frame, max_lookback=120)
    cache = DatasetCache(frame, "SMOKE", split_dates=sd, max_lookback=120)
    ds = cache.get(60)
    D.run_leakage_checks(ds, frame)
    print(f"data OK: {ds.X['train'].shape} train, {ds.X['test'].shape} test, groups {list(ds.groups)}")
    K = len(ds.horizons)

    for key in C.MODEL_NAMES:
        try:
            t = time.time()
            model = model_for(key, ds, {"lookback": 60})
            y = model(torch.from_numpy(ds.X["train"][:4]))
            assert y.shape == (4, 4 * K), y.shape
            train_model(model, ds, {"lr": 1e-3, "batch_size": 64}, seed=0, max_epochs=2, patience=2)
            m = evaluate(ds, "test", predict(model, ds, "test"))
            architecture_summary(model, ds.lookback, len(ds.feature_columns), f"smoke_{key}")
            qdir = TMP / "q" / key
            qdir.mkdir(parents=True)
            q = quantize_and_compare(model, ds, qdir)
            errs = {k: q[k] for k in ("torch_int8_error", "onnx_error") if k in q}
            print(f"✓ {C.SHORT_NAMES[key]:20s} params={count_parameters(model)[0]:>8,} "
                  f"R²@1={m['price_r2@1']:.3f} dir@1={m['dir_acc@1']:.1f}% "
                  f"variants={len(q['variants'])} ({time.time() - t:.0f}s)"
                  + (f"  WARN {errs}" if errs else ""))
            if "onnx_error" in q:
                failed.append((key, q["onnx_error"]))
            else:
                ok.append(key)
                if key == C.PROPOSED_MODEL:
                    print(comparison_table(q, 1).to_string())
        except Exception:
            failed.append((key, traceback.format_exc()))
            print(f"✗ {key} FAILED")

    # ---- protocol: tuning, seeds, saving, notebook display steps ---------------
    try:
        best, info, _ = tune("gru", cache, n_trials=1, timeout=120)
        res = run_seeds("gru", cache, {**best, "lookback": 60}, verbose=False)
        save_experiment(res, info)
        results = {"SMOKE": res}
        orig = dict(C.STOCKS)
        C.STOCKS.clear(); C.STOCKS["SMOKE"] = "SMOKE"
        nbk.show_metrics("gru", results)
        nbk.show_predictions("gru", results, n=3)
        nbk.show_plots("gru", results)
        # reuse path: the saved experiment is loaded back without training
        assert nbk.has_saved("gru", "SMOKE")
        loaded = nbk.train_all("gru", {"SMOKE": cache}, {"SMOKE": {"params": best, "info": info}},
                               reuse=True)["SMOKE"]
        assert loaded["loaded"] and loaded["selected_model"] is not None
        a = predict(res["selected_model"], ds, "test")["ret"]
        b = predict(loaded["selected_model"], cache.get(60), "test")["ret"]
        assert np.allclose(a, b, atol=1e-5), "reloaded model gives different predictions"
        assert loaded["selected_metrics"]["price_rmse@1"] == res["selected_metrics"]["price_rmse@1"]
        nbk.show_architecture("gru", {"SMOKE": loaded})
        nbk.show_training_curves("gru", {"SMOKE": loaded})
        nbk.show_metrics("gru", {"SMOKE": loaded})
        nbk.quantize_all("gru", {"SMOKE": loaded}, reuse=True)
        C.STOCKS.clear(); C.STOCKS.update(orig)
        print("✓ tuning, multi-seed protocol, saving, notebook steps, reuse of saved results")
    except Exception:
        failed.append(("protocol", traceback.format_exc()))

    # ---- dashboard inference path (ONNX + JSON scaler, no torch) ---------------
    try:
        sys.path.insert(0, str(ROOT / "app"))
        from inference import Forecaster
        d = TMP / "q" / C.PROPOSED_MODEL
        D.save_scalers(ds, d / "scaler.json")
        (d / "config.json").write_text('{"model_name": "Attention-Mamba"}')
        fc = Forecaster(d, precision="int8")
        out = fc.forecast(raw, ext)
        assert len(out) == K and out["prob_up"].between(0, 1).all()
        fc.backtest(raw, ext, n=20)
        print("✓ dashboard inference:", out[["horizon", "predicted_price", "prob_up"]]
              .round(3).to_dict("records"))
    except Exception:
        failed.append(("app", traceback.format_exc()))

    print(f"\n{len(ok)}/{len(C.MODEL_NAMES)} models passed in {time.time() - t0:.0f}s.")
    for k, e in failed:
        print(f"\n--- {k} ---\n{e}")
    print("\nSMOKE TEST", "PASSED" if not failed else "FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
