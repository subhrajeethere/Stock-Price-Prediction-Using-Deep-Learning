"""Architecture summaries (torchinfo) saved as text for the paper appendix."""
from __future__ import annotations

import pandas as pd
import torch.nn as nn

from . import config as C
from .models import count_parameters
from .quantize import torch_size_mb


def architecture_summary(model: nn.Module, lookback: int, n_features: int,
                         name: str, depth: int = 4) -> str:
    """Layer-by-layer table: type, input/output shapes, kernel sizes, params,
    multiply-adds. Saved to results/summaries/<name>.txt."""
    from torchinfo import summary
    model = model.cpu().eval()
    stats = summary(model, input_size=(1, lookback, n_features), depth=depth, verbose=0,
                    col_names=("input_size", "output_size", "num_params",
                               "kernel_size", "mult_adds", "trainable"),
                    row_settings=("var_names",), device="cpu")
    total, trainable = count_parameters(model)
    text = (str(stats) + f"\nFP32 state_dict size: {torch_size_mb(model):.4f} MB"
            f"\nTotal parameters: {total:,} | trainable: {trainable:,}\n")
    (C.SUMMARY_DIR / f"{name}.txt").write_text(text)
    return text


def hyperparameter_table(params: dict) -> pd.DataFrame:
    return pd.DataFrame({"value": {k: str(v) for k, v in params.items()}})
