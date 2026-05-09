from __future__ import annotations

import math


def cyclical_hour(hour: int) -> tuple[float, float]:
    angle = 2.0 * math.pi * hour / 24.0
    return math.sin(angle), math.cos(angle)
