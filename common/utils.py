"""Small helpers without heavy dependencies."""
import numpy as np
import pandas as pd


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return o


def predictions_frame(ds, d: dict, ens: dict | None = None) -> pd.DataFrame:
    P0 = ds.anchor_prices("test")
    df = pd.DataFrame({"anchor_date": ds.anchor_dates("test"),
                       "target_date_h1": ds.future_dates("test", ds.horizons[0]),
                       "anchor_price": P0})
    ap = ds.future_prices("test")
    for k, h in enumerate(ds.horizons):
        df[f"actual_h{h}"] = ap[:, k]
        df[f"pred_h{h}"] = P0 * np.exp(d["ret"][:, k])
        df[f"prob_up_h{h}"] = d["prob"][:, k]
        df[f"lo_h{h}"] = P0 * np.exp(d["lo"][:, k])
        df[f"hi_h{h}"] = P0 * np.exp(d["hi"][:, k])
        if ens is not None:
            df[f"ens_h{h}"] = P0 * np.exp(ens["ret"][:, k])
            df[f"ens_prob_up_h{h}"] = ens["prob"][:, k]
    return df
