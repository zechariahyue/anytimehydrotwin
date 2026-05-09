from __future__ import annotations

from typing import Tuple

import numpy as np


def build_sequences(features: np.ndarray, targets: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for end in range(lookback, len(features)):
        xs.append(features[end - lookback:end])
        ys.append(targets[end])
    if not xs:
        raise ValueError("Not enough rows to build sequences")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)
