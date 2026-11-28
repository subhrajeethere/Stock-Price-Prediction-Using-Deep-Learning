"""
INT8 post-training quantization, export and FP32-vs-INT8 benchmarking.

Two INT8 variants are produced for every model:

1. ONNX Runtime dynamic INT8 (DEPLOYED in the dashboard)
   Weights of MatMul / Gemm-as-MatMul / Conv / LSTM nodes are stored as INT8;
   activations are quantized on the fly per batch. Covers attention
   projections, convolutions, LSTMs and Mamba projections.
2. PyTorch dynamic INT8 (torch.ao.quantization.quantize_dynamic)
   Quantizes nn.Linear, nn.LSTM and nn.GRU. Conv1d layers stay FP32 because
   PyTorch's dynamic quantization does not support convolutions; the
   ONNX variant covers them.

Both are post-training (no re-training), use symmetric per-tensor INT8
weights, and are evaluated with exactly the same test samples and metrics.
"""
from __future__ import annotations

import io
import os
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config as C
from .metrics import evaluate_forecast
from .outputs import decode


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def export_onnx(model: nn.Module, lookback: int, n_features: int, path,
                opset: int = 17) -> str:
    """Export with a dynamic batch dimension. Tries the classic TorchScript
    exporter first (most robust for RNNs), then the dynamo exporter."""
    model = model.cpu().eval()
    dummy = torch.randn(2, lookback, n_features)
    path = str(path)
    kw = dict(input_names=["x"], output_names=["y"], opset_version=opset,
              dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}})
    errors = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for attempt in ("legacy", "plain", "dynamo"):
            try:
                if attempt == "legacy":
                    torch.onnx.export(model, (dummy,), path, dynamo=False, **kw)
                elif attempt == "plain":
                    torch.onnx.export(model, (dummy,), path, **kw)
                else:
                    batch = torch.export.Dim("batch", min=1, max=4096)
                    torch.onnx.export(model, (dummy,), path, dynamo=True,
                                      input_names=["x"], output_names=["y"],
                                      dynamic_shapes={"x": {0: batch}})
                return attempt
            except Exception as e:  # try the next exporter
                errors.append(f"{attempt}: {type(e).__name__}: {e}")
    raise RuntimeError("ONNX export failed:\n" + "\n".join(errors))


def ort_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # fair, single-thread latency
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=so,
                                providers=["CPUExecutionProvider"])


def ort_predict(sess, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    out = []
    for i in range(0, len(X), batch_size):
        out.append(sess.run(["y"], {"x": X[i:i + batch_size].astype(np.float32)})[0])
    return np.concatenate(out, axis=0)


def quantize_onnx_int8(fp32_path, int8_path, X_check: np.ndarray) -> dict:
    """ONNX Runtime dynamic INT8. Falls back to fewer op types if a kernel is
    unavailable (e.g. grouped ConvInteger in some ORT builds)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    attempts = [None, ["MatMul", "Gemm", "LSTM", "Attention"], ["MatMul"]]
    last_err = None
    for ops in attempts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8,
                                 op_types_to_quantize=ops, per_channel=False,
                                 extra_options={"MatMulConstBOnly": True})
            sess = ort_session(int8_path)
            ort_predict(sess, X_check[:4])                 # make sure it actually runs
            return {"op_types": "all supported" if ops is None else ops}
        except Exception as e:
            last_err = e
            if os.path.exists(int8_path):
                os.remove(int8_path)
    raise RuntimeError(f"ONNX INT8 quantization failed: {last_err}")


def torch_dynamic_int8(model: nn.Module) -> nn.Module:
    try:
        from torch.ao.quantization import quantize_dynamic
    except Exception:                                      # very old torch
        from torch.quantization import quantize_dynamic
    engines = torch.backends.quantized.supported_engines
    for eng in ("x86", "fbgemm", "qnnpack", "onednn"):     # x86 CPUs first, ARM last
        if eng in engines:
            torch.backends.quantized.engine = eng
            break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return quantize_dynamic(copy_cpu(model), {nn.Linear, nn.LSTM, nn.GRU},
                                dtype=torch.qint8)


def copy_cpu(model):
    import copy
    return copy.deepcopy(model).cpu().eval()


# --------------------------------------------------------------------------
# Size, latency, summaries
# --------------------------------------------------------------------------
def torch_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def file_size_mb(path) -> float:
    return os.path.getsize(path) / 1e6


def latency_ms(fn, x, runs=C.LATENCY_RUNS, warmup=C.LATENCY_WARMUP) -> dict:
    for _ in range(warmup):
        fn(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"mean_ms": float(ts.mean()), "std_ms": float(ts.std()),
            "p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def torch_quantized_summary(qmodel: nn.Module) -> pd.DataFrame:
    """Layer table of a dynamically quantized PyTorch model."""
    rows = []
    for name, mod in qmodel.named_modules():
        if name == "" or len(list(mod.children())) > 0:
            continue
        tname = type(mod).__module__.split(".")[-1] + "." + type(mod).__name__
        is_q = "quantized" in type(mod).__module__
        n_params = sum(p.numel() for p in mod.parameters(recurse=False))
        detail = ""
        if hasattr(mod, "in_features"):
            detail = f"{mod.in_features}→{mod.out_features}"
            n_params = mod.in_features * mod.out_features + mod.out_features
        elif hasattr(mod, "hidden_size"):
            detail = (f"in={mod.input_size}, hidden={mod.hidden_size}, "
                      f"layers={mod.num_layers}, bidir={mod.bidirectional}")
        elif isinstance(mod, nn.Conv1d):
            detail = f"{mod.in_channels}→{mod.out_channels}, k={mod.kernel_size[0]}, g={mod.groups}"
        rows.append({"layer": name, "type": tname,
                     "precision": "INT8 weights" if is_q else "FP32",
                     "details": detail, "params": n_params})
    return pd.DataFrame(rows)


def onnx_graph_summary(path) -> dict:
    """Node/op counts and initializer precision breakdown of an ONNX graph."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(path))
    ops = Counter(n.op_type for n in m.graph.node)
    dtypes = Counter()
    rows = []
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        dtypes[str(arr.dtype)] += arr.size
        rows.append({"initializer": init.name, "dtype": str(arr.dtype),
                     "shape": list(arr.shape), "elements": int(arr.size),
                     "bytes": int(arr.nbytes)})
    q_ops = {k: v for k, v in ops.items()
             if any(s in k for s in ("Integer", "Quantize", "DynamicQuantize"))}
    total = sum(dtypes.values())
    int8 = dtypes.get("int8", 0) + dtypes.get("uint8", 0)
    return {"n_nodes": len(m.graph.node), "op_counts": dict(ops),
            "quantized_ops": q_ops, "elements_by_dtype": dict(dtypes),
            "int8_weight_fraction": int8 / total if total else 0.0,
            "initializers": pd.DataFrame(rows), "opset": m.opset_import[0].version}


# --------------------------------------------------------------------------
# Full FP32 vs INT8 comparison for one trained model
# --------------------------------------------------------------------------
def _variant(ds, raw, size_mb, lat):
    d = decode(raw, ds.target_scaler, len(ds.horizons))
    m = evaluate_forecast(ds.anchor_prices("test"), ds.Y_raw["test"], d["ret"], ds.horizons,
                          prob_up=d["prob"], q_lo=d["lo"], q_hi=d["hi"],
                          big_move_thr=ds.dir_threshold)
    return {"size_mb": size_mb, "latency": lat, "metrics": m, "decoded": d}


def quantize_and_compare(model: nn.Module, ds, out_dir) -> dict:
    """Export FP32/INT8 ONNX + PyTorch INT8, evaluate all on the test set,
    benchmark single-sample CPU latency and model size."""
    out_dir = str(out_dir)
    model = copy_cpu(model)
    L, Fn = ds.lookback, len(ds.feature_columns)
    Xte = ds.X["test"]
    x1_t = torch.from_numpy(Xte[:1])
    x1_np = Xte[:1]
    res = {"variants": {}}

    def run_torch(m):
        with torch.no_grad():
            return np.concatenate([m(torch.from_numpy(Xte[i:i + 512])).numpy()
                                   for i in range(0, len(Xte), 512)])

    torch.set_num_threads(1)
    fp32_raw = run_torch(model)
    with torch.no_grad():
        lat = latency_ms(lambda x: model(x), x1_t)
    res["variants"]["PyTorch FP32"] = _variant(ds, fp32_raw, torch_size_mb(model), lat)

    try:
        qmodel = torch_dynamic_int8(model)
        q_raw = run_torch(qmodel)
        with torch.no_grad():
            lat = latency_ms(lambda x: qmodel(x), x1_t)
        torch.save(qmodel.state_dict(), os.path.join(out_dir, "model_int8_torch.pt"))
        res["variants"]["PyTorch INT8 (dynamic)"] = _variant(ds, q_raw, torch_size_mb(qmodel), lat)
        res["torch_int8_model"] = qmodel
    except Exception as e:
        res["torch_int8_error"] = f"{type(e).__name__}: {e}"

    fp32_path = os.path.join(out_dir, "model_fp32.onnx")
    int8_path = os.path.join(out_dir, "model_int8.onnx")
    try:
        res["onnx_exporter"] = export_onnx(model, L, Fn, fp32_path)
        s32 = ort_session(fp32_path)
        o32 = ort_predict(s32, Xte)
        res["onnx_max_abs_diff_vs_torch"] = float(np.max(np.abs(o32 - fp32_raw)))
        res["variants"]["ONNX FP32"] = _variant(
            ds, o32, file_size_mb(fp32_path),
            latency_ms(lambda x: s32.run(["y"], {"x": x}), x1_np))
        res["onnx_int8_info"] = quantize_onnx_int8(fp32_path, int8_path, Xte)
        s8 = ort_session(int8_path)
        res["variants"]["ONNX INT8 (deployed)"] = _variant(
            ds, ort_predict(s8, Xte), file_size_mb(int8_path),
            latency_ms(lambda x: s8.run(["y"], {"x": x}), x1_np))
    except Exception as e:
        res["onnx_error"] = f"{type(e).__name__}: {e}"
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return res


def comparison_table(qres: dict, h: int = 1) -> pd.DataFrame:
    base = qres["variants"]["PyTorch FP32"]
    b = base["metrics"]
    rows = []
    for name, v in qres["variants"].items():
        m = v["metrics"]
        rows.append({
            "Variant": name, "Size (MB)": round(v["size_mb"], 4),
            "Size vs FP32": f"{v['size_mb'] / base['size_mb'] * 100:.1f}%",
            "Latency (ms)": round(v["latency"]["mean_ms"], 3),
            "Speed-up": round(base["latency"]["mean_ms"] / v["latency"]["mean_ms"], 2),
            f"RMSE@{h} (₹)": round(m[f"price_rmse@{h}"], 3),
            f"MAPE@{h} (%)": round(m[f"price_mape@{h}"], 4),
            f"R²@{h}": round(m[f"price_r2@{h}"], 5),
            f"DirAcc@{h} (%)": round(m[f"dir_acc@{h}"], 2),
            f"ΔRMSE vs FP32 (%)": round((m[f"price_rmse@{h}"] - b[f"price_rmse@{h}"])
                                       / b[f"price_rmse@{h}"] * 100, 3),
            "Direction agreement with FP32 (%)": round(float(np.mean(
                (v["decoded"]["prob"] > 0.5) == (base["decoded"]["prob"] > 0.5)) * 100), 2),
        })
    return pd.DataFrame(rows).set_index("Variant")
