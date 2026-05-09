from __future__ import annotations

import torch
from torch import nn


class PersistenceBaseline(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs[:, -1, 0:1]


class LinearHeadBaseline(nn.Module):
    def __init__(self, lookback: int, input_channels: int) -> None:
        super().__init__()
        self.linear = nn.Linear(lookback * input_channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        flat = inputs.reshape(inputs.size(0), -1)
        return self.linear(flat)
