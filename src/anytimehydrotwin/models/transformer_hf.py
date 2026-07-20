"""Transformer high-fidelity backbone.

Added in response to Reviewer 1 comment R1.3 (JoH HYDROL81933), which asks whether the
bounded operating envelope is an artifact of the TCN/LSTM-class high-fidelity models we
evaluated, or whether it survives a stronger, attention-based backbone.

The module deliberately satisfies the same contract as `TemporalConvRegressor` and the
`LSTMHF` adapter used elsewhere:

    forward(inputs: Tensor[B, T, F]) -> Tensor[B, 1]

so it is a drop-in HF backbone for the existing trainer (`training.engine.run_epoch`) and
for the causal-routing harness. Nothing in the routing protocol changes when it is swapped
in; that is the point of the experiment.

Capacity is matched to the recommended LSTM HF (hidden 64, 2 layers) so the comparison
tests the *architecture family*, not the parameter budget.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class _SinusoidalPositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positional encoding (Vaswani et al., 2017).

    Fixed rather than learned so the encoding cannot silently memorise absolute
    positions in the (strictly temporal, non-shuffled) split.
    """

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, D]
        return x + self.pe[:, : x.size(1)]


class TransformerHF(nn.Module):
    """Encoder-only Transformer regressor over a lookback window.

    Args mirror the LSTM HF adapter so the two can be constructed interchangeably by the
    routing harness: `input_channels`, `hidden_channels`, `num_layers`, `dropout`.
    """

    def __init__(self, input_channels: int, hidden_channels: int = 64,
                 num_layers: int = 2, dropout: float = 0.1, n_heads: int = 4,
                 ffn_mult: int = 2) -> None:
        super().__init__()
        d_model = hidden_channels
        if d_model % n_heads != 0:
            raise ValueError(f"hidden_channels ({d_model}) must be divisible by "
                             f"n_heads ({n_heads})")
        self.input_proj = nn.Linear(input_channels, d_model)
        self.pos = _SinusoidalPositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ffn_mult,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # pre-LN: stable without a warmup schedule
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: [B, T, F] -> [B, 1]
        h = self.pos(self.input_proj(inputs))
        h = self.encoder(h)
        # Nowcast at time t reads the most recent step of the window. Causal by
        # construction: the window ends at t-1 and never contains the target.
        return self.head(self.norm(h[:, -1, :]))
