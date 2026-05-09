from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class StandardScaler:
    mean_: pd.Series
    std_: pd.Series

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "StandardScaler":
        std = frame.std(ddof=0).replace(0, 1.0)
        return cls(mean_=frame.mean(), std_=std)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return (frame - self.mean_) / self.std_

    def inverse_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame * self.std_ + self.mean_
