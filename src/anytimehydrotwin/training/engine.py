from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EpochResult:
    loss: float


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    loss_fn: callable | None = None,
) -> EpochResult:
    criterion = loss_fn or (lambda predictions, targets: torch.mean((predictions - targets) ** 2))
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        predictions = model(features)
        loss = criterion(predictions, targets)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        batch_size = features.size(0)
        total_loss += loss.item() * batch_size
        total_items += batch_size
    return EpochResult(loss=total_loss / max(total_items, 1))
