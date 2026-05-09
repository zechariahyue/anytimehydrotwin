from __future__ import annotations

import torch
from torch import nn


class TemporalConvRegressor(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size - 1
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, hidden_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.transpose(1, 2)
        features = self.network(x)[..., -1]
        return self.head(features)

    def mc_forward(self, inputs: torch.Tensor, n_samples: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
        """MC-dropout forward: run n_samples stochastic passes with dropout enabled.

        Returns (mean_prediction, predictive_variance) each of shape (batch,).
        """
        self.train()  # enable dropout
        with torch.no_grad():
            preds = torch.stack([self.forward(inputs).squeeze(-1) for _ in range(n_samples)], dim=0)
        self.eval()
        return preds.mean(dim=0), preds.var(dim=0)

    def amortized_mc_forward(
        self, inputs: torch.Tensor, n_samples: int = 20, refresh_interval: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Amortized MC-dropout: run full MC only every refresh_interval steps.

        For intermediate steps, reuse the most recent variance estimate and run
        a single deterministic forward pass. This reduces overhead from T passes
        to T/refresh_interval + 1 on average.

        Returns (prediction, predictive_variance) each of shape (batch,).
        """
        batch_size = inputs.size(0)
        all_means = torch.zeros(batch_size, device=inputs.device)
        all_vars = torch.zeros(batch_size, device=inputs.device)

        # Determine which samples in the batch get a full MC estimate
        refresh_mask = torch.zeros(batch_size, dtype=torch.bool, device=inputs.device)
        refresh_mask[::refresh_interval] = True

        # Full MC for refresh positions
        if refresh_mask.any():
            mc_mean, mc_var = self.mc_forward(inputs[refresh_mask], n_samples=n_samples)
            all_means[refresh_mask] = mc_mean
            all_vars[refresh_mask] = mc_var

        # Single deterministic pass for non-refresh positions
        if (~refresh_mask).any():
            self.eval()
            with torch.no_grad():
                det_pred = self.forward(inputs[~refresh_mask]).squeeze(-1)
            all_means[~refresh_mask] = det_pred

        # Propagate variance from nearest refresh position
        last_var = all_vars[0]
        for i in range(batch_size):
            if refresh_mask[i]:
                last_var = all_vars[i]
            else:
                all_vars[i] = last_var

        return all_means, all_vars
