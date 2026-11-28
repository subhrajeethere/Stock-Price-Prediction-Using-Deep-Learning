"""
All model architectures (PyTorch), version 2.

Input  x: (batch, lookback, n_features)
Output   : (batch, 4K) for K horizons = [returns | direction logits | q10 | q90]
           (see common/outputs.py). Every model ends in the same ForecastHead,
           so differences between models come from the sequence encoder.

* Attention uses plain nn.Linear layers -> clean ONNX export + INT8 quantization.
* Mamba is a pure-PyTorch selective state-space block (Gu & Dao, 2023): no
  CUDA kernels, runs on CPU and GPU.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================================================
# Building blocks
# ==========================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class MultiHeadAttention(nn.Module):
    """Multi-head (self- or cross-) attention built from Linear layers."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dh = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, xq, xkv=None):
        xkv = xq if xkv is None else xkv
        b, lq, d = xq.shape
        lk = xkv.shape[1]
        q = self.q(xq).reshape(b, lq, self.h, self.dh).transpose(1, 2)
        kv = self.kv(xkv).reshape(b, lk, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        att = self.drop(torch.softmax(att, dim=-1))
        y = torch.matmul(att, v).transpose(1, 2).reshape(b, lq, d)
        return self.proj(y)


class TransformerBlock(nn.Module):
    """Pre-norm encoder block: x + MHSA(LN(x)); x + FFN(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ff_mult * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ff_mult * d_model, d_model))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop1(self.attn(self.norm1(x)))
        return x + self.drop2(self.ffn(self.norm2(x)))


class RNNEncoder(nn.Module):
    """(Bi)LSTM/GRU returning the final hidden state of the top layer."""

    def __init__(self, input_size, hidden, n_layers, cell="lstm", bidirectional=False,
                 dropout=0.0):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.bidirectional = bidirectional
        self.rnn = rnn(input_size, hidden, num_layers=n_layers, batch_first=True,
                       dropout=dropout if n_layers > 1 else 0.0, bidirectional=bidirectional)
        self.out_dim = hidden * (2 if bidirectional else 1)

    def forward(self, x):
        _, h = self.rnn(x)
        if isinstance(h, tuple):
            h = h[0]
        return torch.cat([h[-2], h[-1]], dim=-1) if self.bidirectional else h[-1]


class ForecastHead(nn.Module):
    """Shared trunk + three heads: returns, direction logits, 10%/90% quantiles."""

    def __init__(self, d_in: int, n_h: int, dropout: float):
        super().__init__()
        self.trunk = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, d_in), nn.GELU())
        self.ret = nn.Linear(d_in, n_h)
        self.dir = nn.Linear(d_in, n_h)
        self.quant = nn.Linear(d_in, 2 * n_h)

    def forward(self, z):
        z = self.trunk(z)
        return torch.cat([self.ret(z), self.dir(z), self.quant(z)], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaBlock(nn.Module):
    """Selective state-space (S6) block of Mamba, pure PyTorch."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(1e-3))
                       + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        l = x.shape[1]
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = self.conv1d(u.transpose(1, 2))[..., :l].transpose(1, 2)     # causal conv
        u = F.silu(u)
        y = self.selective_scan(u) * F.silu(z)
        return self.out_proj(self.drop(y))

    def selective_scan(self, u):
        A = -torch.exp(self.A_log)
        dbc = self.x_proj(u)
        delta, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta))
        dA = torch.exp(delta.unsqueeze(-1) * A)                         # (b, l, d_inner, N)
        dBu = delta.unsqueeze(-1) * Bm.unsqueeze(2) * u.unsqueeze(-1)
        h = torch.zeros_like(dBu[:, 0])
        ys = []
        for i in range(u.shape[1]):
            h = dA[:, i] * h + dBu[:, i]
            ys.append((h * Cm[:, i].unsqueeze(1)).sum(-1))
        return torch.stack(ys, dim=1) + u * self.D


class ResidualMamba(nn.Module):
    def __init__(self, d_model, d_state, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mixer = MambaBlock(d_model, d_state, d_conv, expand, dropout)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class MambaStack(nn.Module):
    """Linear input projection + n residual Mamba blocks + final RMSNorm (sequence out)."""

    def __init__(self, d_in, d_model, d_state, n_layers, dropout):
        super().__init__()
        self.input_proj = nn.Linear(d_in, d_model)
        self.layers = nn.ModuleList([ResidualMamba(d_model, d_state, dropout=dropout)
                                     for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)

    def forward(self, x):
        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


# ==========================================================================
# The eleven sequence models (all end in the same multi-task head)
# ==========================================================================
class RNNModel(nn.Module):
    def __init__(self, n_features, lookback, n_h, cell="lstm", bidirectional=False,
                 hidden=64, n_layers=2, dropout=0.2):
        super().__init__()
        self.encoder = RNNEncoder(n_features, hidden, n_layers, cell, bidirectional, dropout)
        self.head = ForecastHead(self.encoder.out_dim, n_h, dropout)

    def forward(self, x):
        return self.head(self.encoder(x))


def conv_frontend(n_features, channels, kernel, n_conv, pool, dropout):
    convs, c_in = [], n_features
    for _ in range(n_conv):
        convs += [nn.Conv1d(c_in, channels, kernel, padding=kernel // 2), nn.ReLU(),
                  nn.Dropout(dropout)]
        c_in = channels
    if pool:
        convs.append(nn.MaxPool1d(2))
    return nn.Sequential(*convs)


class CNNRNNModel(nn.Module):
    def __init__(self, n_features, lookback, n_h, cell="lstm", channels=64, kernel=3,
                 n_conv=2, pool=False, hidden=64, n_layers=1, dropout=0.2):
        super().__init__()
        self.conv = conv_frontend(n_features, channels, kernel, n_conv, pool, dropout)
        self.encoder = RNNEncoder(channels, hidden, n_layers, cell, False, dropout)
        self.head = ForecastHead(self.encoder.out_dim, n_h, dropout)

    def forward(self, x):
        return self.head(self.encoder(self.conv(x.transpose(1, 2)).transpose(1, 2)))


class TSTModel(nn.Module):
    def __init__(self, n_features, lookback, n_h, d_model=64, n_heads=4, n_layers=2,
                 ff_mult=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max(512, lookback))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ff_mult, dropout)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = ForecastHead(2 * d_model, n_h, dropout)

    def forward(self, x):
        h = self.drop(self.pos(self.input_proj(x)))
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return self.head(torch.cat([h[:, -1], h.mean(dim=1)], dim=-1))


class TransformerRNNModel(nn.Module):
    def __init__(self, n_features, lookback, n_h, cell="lstm", d_model=64, n_heads=4,
                 n_layers=1, ff_mult=2, hidden=64, rnn_layers=1, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max(512, lookback))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ff_mult, dropout)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.encoder = RNNEncoder(d_model, hidden, rnn_layers, cell, True, dropout)
        self.head = ForecastHead(self.encoder.out_dim, n_h, dropout)

    def forward(self, x):
        h = self.drop(self.pos(self.input_proj(x)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.encoder(self.norm(h)))


class MambaModel(nn.Module):
    def __init__(self, n_features, lookback, n_h, d_model=64, d_state=16, n_layers=2,
                 dropout=0.1):
        super().__init__()
        self.stack = MambaStack(n_features, d_model, d_state, n_layers, dropout)
        self.head = ForecastHead(d_model, n_h, dropout)

    def forward(self, x):
        return self.head(self.stack(x)[:, -1])


class AttentionMambaModel(nn.Module):
    def __init__(self, n_features, lookback, n_h, d_model=64, d_state=16, n_layers=2,
                 n_heads=4, dropout=0.1):
        super().__init__()
        self.stack = MambaStack(n_features, d_model, d_state, n_layers, dropout)
        self.attn_block = TransformerBlock(d_model, n_heads, ff_mult=2, dropout=dropout)
        self.norm = RMSNorm(d_model)
        self.pool_score = nn.Linear(d_model, 1)
        self.head = ForecastHead(2 * d_model, n_h, dropout)

    def forward(self, x):
        h = self.norm(self.attn_block(self.stack(x)))
        w = torch.softmax(self.pool_score(h), dim=1)
        return self.head(torch.cat([(w * h).sum(dim=1), h[:, -1]], dim=-1))


# ==========================================================================
# Registry, defaults, search spaces
# ==========================================================================
ARCH_DEFAULTS = {
    "lstm": dict(hidden=64, n_layers=2),
    "gru": dict(hidden=64, n_layers=2),
    "bilstm": dict(hidden=64, n_layers=2),
    "bigru": dict(hidden=64, n_layers=2),
    "cnn_lstm": dict(channels=64, kernel=3, n_conv=2, pool=False, hidden=64, n_layers=1),
    "cnn_gru": dict(channels=64, kernel=3, n_conv=2, pool=False, hidden=64, n_layers=1),
    "tst": dict(d_model=64, n_heads=4, n_layers=2, ff_mult=4),
    "trans_bilstm": dict(d_model=64, n_heads=4, n_layers=1, ff_mult=2, hidden=64, rnn_layers=1),
    "trans_bigru": dict(d_model=64, n_heads=4, n_layers=1, ff_mult=2, hidden=64, rnn_layers=1),
    "mamba": dict(d_model=64, d_state=16, n_layers=2),
    "attn_mamba": dict(d_model=64, d_state=16, n_layers=2, n_heads=4),
}
TRAIN_DEFAULTS = dict(lr=1e-3, weight_decay=1e-4, batch_size=64, dropout=0.2, lookback=120)


def build_model(key: str, n_features: int, lookback: int, n_h: int,
                params: dict | None = None) -> nn.Module:
    p = {**ARCH_DEFAULTS[key], **(params or {})}
    arch = {k: p[k] for k in ARCH_DEFAULTS[key]}
    dropout = p.get("dropout", TRAIN_DEFAULTS["dropout"])
    args = (n_features, lookback, n_h)
    if key in ("lstm", "gru", "bilstm", "bigru"):
        return RNNModel(*args, cell="lstm" if "lstm" in key else "gru",
                        bidirectional=key.startswith("bi"), dropout=dropout, **arch)
    if key in ("cnn_lstm", "cnn_gru"):
        return CNNRNNModel(*args, cell=key.split("_")[1], dropout=dropout, **arch)
    if key == "tst":
        return TSTModel(*args, dropout=dropout, **arch)
    if key in ("trans_bilstm", "trans_bigru"):
        return TransformerRNNModel(*args, cell="lstm" if key.endswith("lstm") else "gru",
                                   dropout=dropout, **arch)
    if key == "mamba":
        return MambaModel(*args, dropout=dropout, **arch)
    if key == "attn_mamba":
        return AttentionMambaModel(*args, dropout=dropout, **arch)
    raise KeyError(key)


def suggest_params(trial, key: str, lookback_choices) -> dict:
    """Optuna search space: identical training-level space for every model."""
    p = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4, step=0.05),
        "lookback": trial.suggest_categorical("lookback", list(lookback_choices)),
    }
    if key in ("lstm", "gru", "bilstm", "bigru"):
        p["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128])
        p["n_layers"] = trial.suggest_int("n_layers", 1, 3)
    elif key in ("cnn_lstm", "cnn_gru"):
        p["channels"] = trial.suggest_categorical("channels", [32, 64])
        p["kernel"] = trial.suggest_categorical("kernel", [3, 5])
        p["n_conv"] = trial.suggest_int("n_conv", 1, 2)
        p["pool"] = trial.suggest_categorical("pool", [False, True])
        p["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128])
        p["n_layers"] = trial.suggest_int("n_layers", 1, 2)
    elif key == "tst":
        p["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
        p["n_heads"] = trial.suggest_categorical("n_heads", [2, 4])
        p["n_layers"] = trial.suggest_int("n_layers", 1, 3)
        p["ff_mult"] = trial.suggest_categorical("ff_mult", [2, 4])
    elif key in ("trans_bilstm", "trans_bigru"):
        p["d_model"] = trial.suggest_categorical("d_model", [32, 64])
        p["n_heads"] = trial.suggest_categorical("n_heads", [2, 4])
        p["n_layers"] = trial.suggest_int("n_layers", 1, 2)
        p["ff_mult"] = trial.suggest_categorical("ff_mult", [2, 4])
        p["hidden"] = trial.suggest_categorical("hidden", [32, 64])
        p["rnn_layers"] = trial.suggest_int("rnn_layers", 1, 2)
    elif key == "mamba":
        p["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
        p["d_state"] = trial.suggest_categorical("d_state", [8, 16])
        p["n_layers"] = trial.suggest_int("n_layers", 1, 3)
    elif key == "attn_mamba":
        p["d_model"] = trial.suggest_categorical("d_model", [32, 64])
        p["d_state"] = trial.suggest_categorical("d_state", [8, 16])
        p["n_layers"] = trial.suggest_int("n_layers", 1, 2)
        p["n_heads"] = trial.suggest_categorical("n_heads", [2, 4])
    return p


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    return total, sum(p.numel() for p in model.parameters() if p.requires_grad)
