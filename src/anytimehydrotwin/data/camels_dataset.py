from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from anytimehydrotwin.features.sequence_builders import build_sequences


class CamelSequenceDataset(Dataset):
    def __init__(self, features, targets) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).view(-1, 1)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index], self.targets[index]


class CamelsDataModule:
    def __init__(self, dataset_root: str | Path, lookback_days: int, max_basins: int = 256) -> None:
        self.dataset_root = Path(dataset_root)
        self.lookback_days = lookback_days
        self.max_basins = max_basins

    def _read_topo(self) -> pd.DataFrame:
        topo = pd.read_csv(self.dataset_root / "camels_topo.txt", sep=";")
        return topo[["gauge_id", "elev_mean", "slope_mean", "area_gages2"]]

    def _streamflow_files(self) -> list[Path]:
        root = self.dataset_root / "usgs_streamflow"
        files = sorted(root.glob("*/*_streamflow_qc.txt"))
        return files[: self.max_basins]

    def _parse_streamflow(self, path: Path) -> pd.DataFrame:
        frame = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=["gauge_id", "year", "month", "day", "streamflow", "quality"],
        )
        frame["date"] = pd.to_datetime(frame[["year", "month", "day"]])
        frame = frame.sort_values("date").reset_index(drop=True)
        return frame[["gauge_id", "date", "streamflow"]]

    def build_training_frame(self) -> pd.DataFrame:
        topo = self._read_topo()
        parts = []
        for file_path in self._streamflow_files():
            basin = self._parse_streamflow(file_path)
            merged = basin.merge(topo, on="gauge_id", how="inner")
            if merged.empty:
                continue
            parts.append(merged)
        if not parts:
            raise ValueError("No CAMELS basins could be loaded")
        return pd.concat(parts, ignore_index=True)

    def build_dataset(self) -> CamelSequenceDataset:
        frame = self.build_training_frame()
        features = frame[["streamflow", "elev_mean", "slope_mean", "area_gages2"]].to_numpy(dtype="float32")
        targets = frame["streamflow"].shift(-1).ffill().to_numpy(dtype="float32")
        seq_x, seq_y = build_sequences(features, targets, self.lookback_days)
        return CamelSequenceDataset(seq_x, seq_y)
