from __future__ import annotations

from pathlib import Path

import pandas as pd

from anytimehydrotwin.data.freeport_dataset import FreeportDataModule
from anytimehydrotwin.evaluation.metrics import dump_metrics, mae, nse, rmse
from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir


def main() -> None:
    data_cfg = load_yaml("d:/Water_research/configs/data/freeport_15min.yaml")
    data_module = FreeportDataModule(
        dataset_path=data_cfg["dataset_path"],
        feature_columns=data_cfg["feature_columns"],
        target_column=data_cfg["prediction_column"],
        lookback=data_cfg["lookback"],
    )
    artifacts = data_module.load_frames()
    test_frame = artifacts.test_frame.copy()
    y_true = test_frame[data_cfg["prediction_column"]].to_numpy()
    y_pred = test_frame["discharge_cfs"].to_numpy()
    metrics = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nse": nse(y_true, y_pred),
    }
    output_dir = ensure_dir("d:/Water_research/outputs/experiments/freeport_persistence")
    dump_metrics(Path(output_dir) / "metrics.json", metrics)
    pd.DataFrame({"target": y_true, "prediction": y_pred}).to_csv(Path(output_dir) / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
