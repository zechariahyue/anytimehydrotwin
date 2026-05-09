from __future__ import annotations

import torch


def mse_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return torch.mean((predictions - targets) ** 2)


def physical_consistency_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Hydrologic physical consistency: penalize negative streamflow predictions
    and ensure that sudden spikes are not physically impossible (simple rate-of-change proxy).
    """
    # 1. Positivity constraint
    neg_penalty = torch.mean(torch.relu(-predictions) ** 2)

    # 2. Simple rate-of-change constraint (optional, but good for stability)
    # We'll stick to positivity for the first PI-Loss v1
    return neg_penalty


def hybrid_loss(predictions: torch.Tensor, targets: torch.Tensor, alpha: float = 0.1) -> torch.Tensor:
    mse = mse_loss(predictions, targets)
    phys = physical_consistency_loss(predictions, targets)
    return mse + alpha * phys
