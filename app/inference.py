"""
Model inference for the dashboard: ONNX Runtime only (no PyTorch needed).

Uses exactly the same feature code as training (common/data.py) and the
scalers / feature list saved at training time, so live data is processed
identically.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import HORIZON_LABELS  # noqa: E402
from common.data import build_frame, load_scalers  # noqa: E402
from common.outputs import decode  # noqa: E402


class Forecaster:
    def __init__(self, model_dir, precision: str = "int8"):
        import onnxruntime as ort
        self.dir = Path(model_dir)
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.feat_scaler, self.target_scaler, meta = load_scalers(self.dir / "scaler.json")
        self.lookback = int(meta["lookback"])
        self.horizons = list(meta["horizons"])
        self.columns = meta["feature_columns"]
        self.sector_source = meta.get("sector_source")
        path = self.dir / f"model_{precision}.onnx"
        if not path.exists():
            raise FileNotFoundError(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), sess_options=so,
                                            providers=["CPUExecutionProvider"])
        self.precision = precision

    def frame(self, stock_raw: pd.DataFrame, ext: dict) -> pd.DataFrame:
        return build_frame(stock_raw, ext, columns=self.columns, sector_source=self.sector_source)

    def _run(self, X: np.ndarray) -> dict:
        raw = self.session.run(["y"], {"x": X.astype(np.float32)})[0]
        return decode(raw, self.target_scaler, len(self.horizons))

    def forecast(self, stock_raw: pd.DataFrame, ext: dict) -> pd.DataFrame:
        """Forecast every horizon from the latest available close."""
        fr = self.frame(stock_raw, ext)
        if len(fr) < self.lookback:
            raise ValueError(f"Need at least {self.lookback} complete rows, got {len(fr)}")
        X = self.feat_scaler.transform(fr[self.columns].to_numpy()[-self.lookback:])[None]
        d = self._run(X)
        last_close, last_date = float(fr["Close"].iloc[-1]), fr.index[-1]
        rows = []
        for k, h in enumerate(self.horizons):
            rows.append({
                "horizon": HORIZON_LABELS.get(h, f"{h} days"), "h": h,
                "date": (last_date + pd.offsets.BDay(h)),
                "predicted_price": last_close * np.exp(d["ret"][0, k]),
                "change_pct": (np.exp(d["ret"][0, k]) - 1) * 100,
                "prob_up": float(d["prob"][0, k]),
                "low": last_close * np.exp(d["lo"][0, k]),
                "high": last_close * np.exp(d["hi"][0, k]),
            })
        out = pd.DataFrame(rows)
        out["direction"] = np.where(out["prob_up"] > 0.5, "▲ Up", "▼ Down")
        out.attrs["last_close"], out.attrs["last_date"] = last_close, last_date
        return out

    def backtest(self, stock_raw: pd.DataFrame, ext: dict, n: int = 60) -> pd.DataFrame:
        """1-day-ahead forecasts for the last n days whose outcome is known."""
        fr = self.frame(stock_raw, ext)
        Xs = self.feat_scaler.transform(fr[self.columns].to_numpy())
        close = fr["Close"].to_numpy()
        last = len(fr) - 2
        first = max(self.lookback - 1, last - n + 1)
        anchors = np.arange(first, last + 1)
        X = np.stack([Xs[t - self.lookback + 1: t + 1] for t in anchors])
        d = self._run(X)
        P0, actual = close[anchors], close[anchors + 1]
        k = self.horizons.index(1) if 1 in self.horizons else 0
        out = pd.DataFrame({"date": fr.index[anchors + 1], "previous_close": P0, "actual": actual,
                            "predicted": P0 * np.exp(d["ret"][:, k]), "prob_up": d["prob"][:, k]})
        out["actual_dir"] = np.where(actual > P0, "Up", "Down")
        out["pred_dir"] = np.where(out["prob_up"] > 0.5, "Up", "Down")
        out["correct"] = out["actual_dir"] == out["pred_dir"]
        return out
