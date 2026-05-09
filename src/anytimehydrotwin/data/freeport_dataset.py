from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from anytimehydrotwin.data.scalers import StandardScaler
from anytimehydrotwin.data.split_utils import assert_chronological
from anytimehydrotwin.features.sequence_builders import build_sequences


@dataclass
class FreeportArtifacts:
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame
    feature_scaler: StandardScaler
    target_scaler: StandardScaler


class TimeSeriesTensorDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).view(-1, 1)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index], self.targets[index]


class FreeportDataModule:
    def __init__(self, dataset_path: str | Path, feature_columns: list[str], target_column: str, lookback: int) -> None:
        self.dataset_path = Path(dataset_path)
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.lookback = lookback

    def load_frames(self) -> FreeportArtifacts:
        train_frame = pd.read_csv(self.dataset_path / "streamflow_train.csv")
        val_frame = pd.read_csv(self.dataset_path / "streamflow_val.csv")
        test_frame = pd.read_csv(self.dataset_path / "streamflow_test.csv")
        for frame in (train_frame, val_frame, test_frame):
            assert_chronological(frame)
        feature_scaler = StandardScaler.fit(train_frame[self.feature_columns])
        target_scaler = StandardScaler.fit(train_frame[[self.target_column]])
        return FreeportArtifacts(train_frame, val_frame, test_frame, feature_scaler, target_scaler)

    def _to_dataset(self, frame: pd.DataFrame, feature_scaler: StandardScaler, target_scaler: StandardScaler) -> TimeSeriesTensorDataset:
        scaled = feature_scaler.transform(frame[self.feature_columns])
        scaled_targets = target_scaler.transform(frame[[self.target_column]])
        features, targets = build_sequences(
            scaled.to_numpy(dtype=np.float32),
            scaled_targets[self.target_column].to_numpy(dtype=np.float32),
            lookback=self.lookback,
        )
        return TimeSeriesTensorDataset(features, targets)

    def build_datasets(self) -> dict[str, TimeSeriesTensorDataset]:
        artifacts = self.load_frames()
        return {
            "train": self._to_dataset(artifacts.train_frame, artifacts.feature_scaler, artifacts.target_scaler),
            "val": self._to_dataset(artifacts.val_frame, artifacts.feature_scaler, artifacts.target_scaler),
            "test": self._to_dataset(artifacts.test_frame, artifacts.feature_scaler, artifacts.target_scaler),
        }
