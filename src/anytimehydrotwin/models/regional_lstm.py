"""Regional LSTM high-fidelity model for CAMELS-style multi-basin training.

Inspired by Kratzert et al. (2019) — a single LSTM trained on pooled basin
sequences with static catchment attributes optionally concatenated to each
timestep's forcing vector. This acts as a stronger HF baseline than the
per-basin TCN used elsewhere in the paper.
"""
from __future__ import annotations

import torch
from torch import nn


class RegionalLSTM(nn.Module):
    def __init__(
        self,
        dynamic_input_dim: int,
        static_input_dim: int = 0,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.static_input_dim = static_input_dim
        input_dim = dynamic_input_dim + static_input_dim
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, dynamic: torch.Tensor, static: torch.Tensor | None = None) -> torch.Tensor:
        """
        dynamic: (B, T, F_dyn)
        static:  (B, F_static) broadcast over T if provided
        """
        x = dynamic
        if self.static_input_dim > 0 and static is not None:
            static_rep = static.unsqueeze(1).expand(-1, x.size(1), -1)
            x = torch.cat([x, static_rep], dim=-1)
        out, _ = self.lstm(x)
        last = self.dropout(out[:, -1, :])
        return self.head(last)

    def mc_forward(
        self,
        dynamic: torch.Tensor,
        static: torch.Tensor | None = None,
        n_samples: int = 20,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.train()
        with torch.no_grad():
            preds = torch.stack(
                [self.forward(dynamic, static).squeeze(-1) for _ in range(n_samples)],
                dim=0,
            )
        self.eval()
        return preds.mean(dim=0), preds.var(dim=0)
