from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from anytimehydrotwin.data.camels_dataset import CamelsDataModule
from anytimehydrotwin.models.low_fidelity import LowFidelityTemporalConvRegressor
from anytimehydrotwin.training.engine import run_epoch
from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir
from anytimehydrotwin.utils.seed import seed_everything


def main() -> None:
    experiment_cfg = load_yaml("d:/Water_research/configs/experiment/v1_baselines.yaml")
    data_cfg = load_yaml("d:/Water_research/configs/data/camels_daily.yaml")
    model_cfg = load_yaml("d:/Water_research/configs/model/low_fidelity_tcn.yaml")
    seed_everything(experiment_cfg["seed"])

    dataset = CamelsDataModule(
        dataset_root=data_cfg["dataset_root"],
        lookback_days=data_cfg["lookback_days"],
        max_basins=data_cfg["max_basins"],
    ).build_dataset()
    loader = DataLoader(dataset, batch_size=model_cfg["batch_size"], shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LowFidelityTemporalConvRegressor(
        input_channels=model_cfg["input_channels"],
        hidden_channels=model_cfg["hidden_channels"],
        kernel_size=model_cfg["kernel_size"],
        dropout=model_cfg["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=model_cfg["learning_rate"])

    for _ in range(model_cfg["epochs"]):
        run_epoch(model, loader, optimizer, device)

    output_dir = ensure_dir("d:/Water_research/outputs/experiments/low_fidelity")
    torch.save(model.state_dict(), output_dir / "model.pt")


if __name__ == "__main__":
    main()
