from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    if denominator == 0:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denominator)


def kge(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Kling-Gupta Efficiency (Gupta et al., 2009)."""
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_true) > 0 and np.std(y_pred) > 0 else 0.0
    alpha = float(np.std(y_pred) / np.std(y_true)) if np.std(y_true) > 0 else 0.0
    beta = float(np.mean(y_pred) / np.mean(y_true)) if np.mean(y_true) != 0 else 0.0
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def dump_metrics(path: str | Path, metrics: dict[str, float]) -> None:
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
