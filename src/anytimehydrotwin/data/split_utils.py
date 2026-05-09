from __future__ import annotations

from typing import Iterable

import pandas as pd


def assert_chronological(frame: pd.DataFrame, datetime_column: str = "datetime") -> None:
    series = pd.to_datetime(frame[datetime_column])
    if not series.is_monotonic_increasing:
        raise ValueError("Expected chronological ordering")


def train_only_fit_columns(columns: Iterable[str]) -> list[str]:
    return list(columns)
