from __future__ import annotations

import numpy as np
import torch
from torch import nn


class SwitchMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class UncertaintyGate:
    """Threshold-based routing on MC-dropout predictive variance.

    No learned parameters — routes to HF when uncertainty exceeds a threshold.
    """

    def __call__(self, uncertainty: np.ndarray, threshold: float) -> np.ndarray:
        return (uncertainty >= threshold).astype(float)
