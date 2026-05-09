"""AR(p) one-step-ahead baselines for every water-quality target.

Fits AR(p) with p in {1, 2, 4} per station on the training split (normal
equations via numpy.linalg.lstsq) and evaluates on the test split. Lag-1 is
reported alongside as a sanity-check persistence baseline. Also produces a
global-pool metric by concatenating per-station predictions.

Outputs: outputs/experiments/ar_baseline/ar_baseline.json
         outputs/experiments/ar_baseline/ar_baseline.tex  (LaTeX snippet)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from anytimehydrotwin.evaluation.metrics import kge, mae, nse, rmse
from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORDERS = [1, 2, 4]


def fit_ar(y: np.ndarray, p: int) -> np.ndarray:
    """Return (p+1,) coeffs [c, a_1, ..., a_p] fitting y_t = c + sum a_k y_{t-k}."""
    y = y.astype(float)
    n = len(y)
    if n <= p + 1:
        return np.concatenate(([float(y.mean() if n else 0.0)], np.zeros(p)))
    Y = y[p:]
    X = np.column_stack([np.ones(n - p)] + [y[p - k : n - k] for k in range(1, p + 1)])
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return coef


def predict_ar(y_hist: np.ndarray, coef: np.ndarray, p: int, n_pred: int) -> np.ndarray:
    """One-step-ahead predictions using TRUE lagged targets (teacher forcing).

    y_hist includes the last p training points followed by the test points in
    order. We produce n_pred predictions aligned to the last n_pred entries of
    y_hist.
    """
    preds = np.empty(n_pred, dtype=float)
    for i in range(n_pred):
        window = y_hist[len(y_hist) - n_pred - p + i : len(y_hist) - n_pred + i]
        preds[i] = coef[0] + float(np.dot(coef[1:], window[::-1]))
    return preds


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": float(rmse(y_true, y_pred)),
        "mae": float(mae(y_true, y_pred)),
        "nse": float(nse(y_true, y_pred)),
        "kge": float(kge(y_true, y_pred)),
    }


def _load_station_target(dataset_path: Path, file_name: str, target_col: str) -> np.ndarray:
    """Read only the datetime + target column from a station CSV."""
    path = dataset_path / file_name
    frame = pd.read_csv(path, usecols=["datetime", target_col])
    frame = frame.dropna(subset=[target_col])
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True)
    frame = frame.sort_values("datetime").reset_index(drop=True)
    return frame[target_col].to_numpy(dtype=float)


def run_target(label: str, data_cfg: dict) -> dict:
    print(f"\n### {label} ###")
    target = data_cfg["target_column"]
    dataset_path = Path(data_cfg["dataset_path"])

    results = {"per_order": {str(p): {"per_station": {}} for p in ORDERS}}
    pooled = {str(p): {"y": [], "p": []} for p in ORDERS}

    for sf in data_cfg["station_files"]:
        y = _load_station_target(dataset_path, sf, target)
        n = len(y)
        if n < 20:
            continue
        train_end = int(n * 0.7)
        test_start = int(n * 0.85)
        y_train = y[:train_end]
        y_test = y[test_start:]
        if len(y_test) < 2:
            continue

        for p in ORDERS:
            if len(y_train) <= p + 1:
                continue
            coef = fit_ar(y_train, p)
            y_hist = np.concatenate([y_train[-p:], y_test])
            preds = predict_ar(y_hist, coef, p, n_pred=len(y_test))
            m = metrics_dict(y_test, preds)
            results["per_order"][str(p)]["per_station"][sf] = {
                "count": int(len(y_test)),
                "coef": [float(c) for c in coef],
                **m,
            }
            pooled[str(p)]["y"].extend(y_test.tolist())
            pooled[str(p)]["p"].extend(preds.tolist())
            print(f"  [{sf[:40]:<40}] AR({p}) NSE={m['nse']:.4f} KGE={m['kge']:.4f}")

    for p in ORDERS:
        y_all = np.array(pooled[str(p)]["y"])
        p_all = np.array(pooled[str(p)]["p"])
        if len(y_all) == 0:
            results["per_order"][str(p)]["global"] = None
            continue
        results["per_order"][str(p)]["global"] = {"count": int(len(y_all)), **metrics_dict(y_all, p_all)}

    return results


def main() -> None:
    cfgs = Path("d:/Water_research/configs")
    targets = [
        ("ph", "data/usgs_expansion.yaml", "pH"),
        ("dissolved_oxygen", "data/usgs_expansion_do.yaml", "Dissolved oxygen"),
        ("turbidity", "data/usgs_expansion_turbidity.yaml", "Turbidity"),
    ]
    out = {}
    for tag, yaml_name, label in targets:
        cfg = load_yaml(str(cfgs / yaml_name))
        out[tag] = run_target(label, cfg)

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/ar_baseline")))
    (out_dir / "ar_baseline.json").write_text(json.dumps(out, indent=2))

    print("\n===== AR(p) GLOBAL-POOL TEST METRICS =====")
    print(f"{'target':<18} {'AR(p)':<6} {'NSE':>10} {'KGE':>10} {'RMSE':>10}")
    print("-" * 60)
    for tag, r in out.items():
        for p in ORDERS:
            g = r["per_order"][str(p)]["global"]
            if g is None:
                continue
            print(f"  {tag:<15} AR({p})  {g['nse']:>10.4f} {g['kge']:>10.4f} {g['rmse']:>10.4f}")

    # LaTeX snippet
    pretty = {"ph": "pH", "dissolved_oxygen": "DO", "turbidity": "Turb."}
    lines = [
        "% AR(p) one-step-ahead baselines (global-pool test metrics)",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Target & Order & Test NSE & Test KGE & Test RMSE \\\\",
        "\\midrule",
    ]
    first_keys = list(out.keys())
    for tag in first_keys:
        for i, p in enumerate(ORDERS):
            g = out[tag]["per_order"][str(p)]["global"]
            if g is None:
                continue
            first_col = pretty.get(tag, tag) if i == 0 else ""
            lines.append(
                f"{first_col} & AR({p}) & {g['nse']:.4f} & {g['kge']:.4f} & {g['rmse']:.4f} \\\\"
            )
        if tag != first_keys[-1]:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex = "\n".join(lines)
    (out_dir / "ar_baseline.tex").write_text(tex)
    print("\n--- LaTeX snippet ---")
    print(tex)
    print(f"\nSaved {out_dir / 'ar_baseline.json'}")


if __name__ == "__main__":
    main()
