from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from anytimehydrotwin.data.scalers import StandardScaler
from anytimehydrotwin.features.sequence_builders import build_sequences


@dataclass
class MultiStationArtifacts:
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame
    feature_scaler: StandardScaler
    target_scaler: StandardScaler


class MultiStationTensorDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, metadata: pd.DataFrame) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).view(-1, 1)
        self.metadata = metadata.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index], self.targets[index]


class USGSExpansionDataModule:
    def __init__(
        self,
        dataset_path: str | Path,
        station_files: list[str],
        feature_columns: list[str],
        target_column: str,
        lookback: int,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.station_files = station_files
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.lookback = lookback

    def _load_station_frame(self, file_name: str, station_index: int) -> pd.DataFrame:
        frame = pd.read_csv(self.dataset_path / file_name)
        frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True)
        frame = frame.sort_values("datetime").reset_index(drop=True)
        # Drop rows missing required features or target (dynamic based on config)
        raw_cols = [c for c in self.feature_columns
                    if c in frame.columns and not c.startswith("station_")
                    and not c.endswith("_sin") and not c.endswith("_cos")]
        required = list(set(raw_cols + [self.target_column]))
        available = [c for c in required if c in frame.columns]
        frame = frame.dropna(subset=available).copy()
        frame["hour_sin"] = np.sin(2 * np.pi * frame["datetime"].dt.hour / 24)
        frame["hour_cos"] = np.cos(2 * np.pi * frame["datetime"].dt.hour / 24)
        frame["doy_sin"] = np.sin(2 * np.pi * frame["datetime"].dt.dayofyear / 366)
        frame["doy_cos"] = np.cos(2 * np.pi * frame["datetime"].dt.dayofyear / 366)
        frame["station_index"] = float(station_index)
        frame["station_file"] = file_name
        for one_hot_index, _ in enumerate(self.station_files):
            frame[f"station_{one_hot_index}"] = 1.0 if one_hot_index == station_index else 0.0
        return frame

    def load_frames(self) -> MultiStationArtifacts:
        frames = []
        for station_index, file_name in enumerate(self.station_files):
            station_frame = self._load_station_frame(file_name, station_index)
            n = len(station_frame)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)
            station_frame["split"] = "train"
            station_frame.loc[train_end:val_end - 1, "split"] = "val"
            station_frame.loc[val_end:, "split"] = "test"
            frames.append(station_frame)
        full = pd.concat(frames, ignore_index=True)
        train_frame = full[full["split"] == "train"].reset_index(drop=True)
        val_frame = full[full["split"] == "val"].reset_index(drop=True)
        test_frame = full[full["split"] == "test"].reset_index(drop=True)
        feature_scaler = StandardScaler.fit(train_frame[self.feature_columns])
        target_scaler = StandardScaler.fit(train_frame[[self.target_column]])
        return MultiStationArtifacts(train_frame, val_frame, test_frame, feature_scaler, target_scaler)

    def _frame_to_dataset(
        self,
        frame: pd.DataFrame,
        feature_scaler: StandardScaler,
        target_scaler: StandardScaler,
    ) -> MultiStationTensorDataset:
        sequences_x = []
        sequences_y = []
        metadata_parts = []
        for _, station_frame in frame.groupby("station_index"):
            station_frame = station_frame.reset_index(drop=True)
            scaled_features = feature_scaler.transform(station_frame[self.feature_columns]).to_numpy(dtype=np.float32)
            scaled_targets = target_scaler.transform(station_frame[[self.target_column]])[self.target_column].to_numpy(dtype=np.float32)
            if len(station_frame) <= self.lookback:
                continue
            station_x, station_y = build_sequences(scaled_features, scaled_targets, lookback=self.lookback)
            sequences_x.append(station_x)
            sequences_y.append(station_y)
            metadata_parts.append(
                pd.DataFrame(
                    {
                        "datetime": station_frame.iloc[self.lookback:]["datetime"].to_numpy(),
                        "station_index": station_frame.iloc[self.lookback:]["station_index"].to_numpy(),
                        "station_file": station_frame.iloc[self.lookback:]["station_file"].to_numpy(),
                        "site_no": station_frame.iloc[self.lookback:]["site_no"].astype(str).to_numpy(),
                        "site_name": station_frame.iloc[self.lookback:]["site_name"].astype(str).to_numpy(),
                    }
                )
            )
        if not sequences_x:
            raise ValueError("No multi-station sequences could be built")
        metadata = pd.concat(metadata_parts, ignore_index=True)
        return MultiStationTensorDataset(np.concatenate(sequences_x), np.concatenate(sequences_y), metadata)

    def build_datasets(self) -> dict[str, MultiStationTensorDataset]:
        artifacts = self.load_frames()
        return {
            "train": self._frame_to_dataset(artifacts.train_frame, artifacts.feature_scaler, artifacts.target_scaler),
            "val": self._frame_to_dataset(artifacts.val_frame, artifacts.feature_scaler, artifacts.target_scaler),
            "test": self._frame_to_dataset(artifacts.test_frame, artifacts.feature_scaler, artifacts.target_scaler),
        }
