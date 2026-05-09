"""Extend the pre-HF causal router to all three Sacramento targets (pH, DO, turbidity).

This generalises scripts/run_causal_router_turbidity.py to run the deployment-valid
causal-gate routing on pH and DO in addition to turbidity, so the limiting-case
story (pH/DO persistence-dominated) can be cleanly paired with the deployment-valid
turbidity result rather than the leaky-gate multi-target numbers.

We report results under two threshold-selection rules per target:
  - argmax (original): tau that maximises validation NSE
  - 1-SE: largest tau within delta=0.001 of best val NSE (robust to flat landscape)

Output: outputs/experiments/causal_router/causal_router_all_targets.json
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from anytimehydrotwin.data.usgs_expansion_dataset import USGSExpansionDataModule
from anytimehydrotwin.evaluation.metrics import kge, mae, nse, rmse
from anytimehydrotwin.models.high_fidelity import TemporalConvRegressor
from anytimehydrotwin.models.switch_policy import SwitchMLP
from anytimehydrotwin.training.engine import run_epoch
from anytimehydrotwin.training.losses import hybrid_loss
from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir
from anytimehydrotwin.utils.seed import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 123, 456, 789, 1024]

CAUSAL_FEATS = [
    "low_pred",
    "lag_diff_1", "lag_diff_2", "lag_diff_3",
    "ewma_0p2",
    "rolling_std_4",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]


def metrics(y_true, y_pred):
    return {
        "rmse": float(rmse(y_true, y_pred)),
        "mae": float(mae(y_true, y_pred)),
        "nse": float(nse(y_true, y_pred)),
        "kge": float(kge(y_true, y_pred)),
    }


def weighted_bce(p, t, pw):
    base = torch.nn.functional.binary_cross_entropy(p, t, reduction="none")
    w = torch.where(t > 0.5, torch.full_like(t, pw), torch.ones_like(t))
    return torch.mean(base * w)


def build_causal_features(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f.sort_values(["station_file", "datetime"], inplace=True)
    f.reset_index(drop=True, inplace=True)
    grp = f.groupby("station_file")["target"]
    f["low_pred"] = grp.shift(1)
    for k in [1, 2, 3]:
        f[f"lag_diff_{k}"] = (grp.shift(k) - grp.shift(k + 1)).abs()
    f["ewma_0p2"] = grp.transform(lambda s: s.shift(1).ewm(alpha=0.2, adjust=False).mean())
    f["rolling_std_4"] = grp.transform(lambda s: s.shift(1).rolling(window=4, min_periods=2).std())
    f["hour_sin"] = np.sin(2 * np.pi * f["datetime"].dt.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * f["datetime"].dt.hour / 24)
    f["doy_sin"] = np.sin(2 * np.pi * f["datetime"].dt.dayofyear / 366)
    f["doy_cos"] = np.cos(2 * np.pi * f["datetime"].dt.dayofyear / 366)
    f.dropna(subset=CAUSAL_FEATS, inplace=True)
    f.reset_index(drop=True, inplace=True)
    return f


def train_hf_and_get_preds(seed: int, cfg: dict, model_cfg: dict, device: torch.device):
    seed_everything(seed)
    n_features = len(cfg["feature_columns"])
    col = cfg["target_column"]
    dm = USGSExpansionDataModule(
        dataset_path=cfg["dataset_path"],
        station_files=cfg["station_files"],
        feature_columns=cfg["feature_columns"],
        target_column=col,
        lookback=cfg["lookback"],
    )
    artifacts = dm.load_frames()
    datasets = dm.build_datasets()
    tl = DataLoader(datasets["train"], batch_size=model_cfg["batch_size"], shuffle=True)
    vl = DataLoader(datasets["val"], batch_size=model_cfg["batch_size"], shuffle=False)
    tel = DataLoader(datasets["test"], batch_size=model_cfg["batch_size"], shuffle=False)

    model = TemporalConvRegressor(
        input_channels=n_features, hidden_channels=model_cfg["hidden_channels"],
        kernel_size=model_cfg["kernel_size"], dropout=model_cfg["dropout"],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=model_cfg["learning_rate"])
    lf = lambda p, t: hybrid_loss(p, t, alpha=model_cfg.get("physics_alpha", 0.0))
    best_state, best = None, float("inf")
    for _ in range(model_cfg["epochs"]):
        run_epoch(model, tl, opt, device, loss_fn=lf)
        r = run_epoch(model, vl, None, device, loss_fn=lf)
        if r.loss < best:
            best = r.loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    scaler = artifacts.target_scaler
    def predict(loader):
        ps, ts = [], []
        with torch.no_grad():
            for feats, batch_tgts in loader:
                ps.extend(model(feats.to(device)).cpu().numpy().reshape(-1).tolist())
                ts.extend(batch_tgts.numpy().reshape(-1).tolist())
        return ps, ts

    def attach(meta, ps, ts):
        f = meta.copy()
        f["target"] = scaler.inverse_transform(pd.DataFrame({col: ts}))[col].to_numpy(dtype=float)
        f["hf_pred"] = scaler.inverse_transform(pd.DataFrame({col: ps}))[col].to_numpy(dtype=float)
        return f

    vp, vt = predict(vl); tp, tt = predict(tel)
    val_frame = attach(datasets["val"].metadata, vp, vt)
    test_frame = attach(datasets["test"].metadata, tp, tt)
    return model, val_frame, test_frame, len(cfg["feature_columns"]), cfg["lookback"]


def measure_timing(model, n_features, lookback, device, n_rep=200):
    model.eval()
    x = torch.randn(1, lookback, n_features, device=device)
    with torch.no_grad():
        for _ in range(20):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_rep):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    hf_us = (time.perf_counter() - t0) * 1e6 / n_rep
    y_buf = np.float32(0.0)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _ = y_buf  # noqa: B018
    lf_us = (time.perf_counter() - t0) * 1e6 / n_rep
    return {"hf_us_per_step": hf_us, "lf_us_per_step": lf_us}


def _free_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


def run_target(name: str, cfg: dict, model_cfg: dict, device: torch.device) -> dict:
    print(f"\n### {name} ###")
    hf_rows = []; lf_rows = []; seed_rows = []

    _free_cuda(device)
    for seed in SEEDS:
        print(f"  seed {seed}")
        model, val_frame, test_frame, n_feat, lookback = train_hf_and_get_preds(seed, cfg, model_cfg, device)
        val_c = build_causal_features(val_frame)
        test_c = build_causal_features(test_frame)
        for f in [val_c, test_c]:
            f["hf_error"] = (f["target"] - f["hf_pred"]).abs()
            f["lf_error"] = (f["target"] - f["low_pred"]).abs()
            f["choose_high"] = (f["hf_error"] < f["lf_error"]).astype(float)

        seed_everything(seed)
        xt = val_c[CAUSAL_FEATS].copy()
        xv = test_c[CAUSAL_FEATS].copy()
        fm, fs = xt.mean(), xt.std().replace(0.0, 1.0)
        xt_t = torch.tensor(((xt - fm) / fs).to_numpy(dtype="float32"))
        xv_t = torch.tensor(((xv - fm) / fs).to_numpy(dtype="float32"))
        yt = torch.tensor(val_c[["choose_high"]].to_numpy(dtype="float32"))
        loader = DataLoader(TensorDataset(xt_t, yt), batch_size=256, shuffle=True)
        sw = SwitchMLP(input_dim=len(CAUSAL_FEATS), hidden_dim=32).to(device)
        so = torch.optim.Adam(sw.parameters(), lr=5e-4)
        pr = float(val_c["choose_high"].mean())
        pw = max((1.0 - pr) / max(pr, 1e-6), 1.0)
        for _ in range(10):
            run_epoch(sw, loader, so, device, loss_fn=lambda p, t: weighted_bce(p, t, pw))
        sw.eval()
        with torch.no_grad():
            scores_val = sw(xt_t.to(device)).cpu().numpy().reshape(-1)
            scores_test = sw(xv_t.to(device)).cpu().numpy().reshape(-1)

        y_val = val_c["target"].to_numpy(float)
        hf_val = val_c["hf_pred"].to_numpy(float)
        lf_val = val_c["low_pred"].to_numpy(float)
        y_te = test_c["target"].to_numpy(float)
        hf_te = test_c["hf_pred"].to_numpy(float)
        lf_te = test_c["low_pred"].to_numpy(float)

        hf_rows.append(metrics(y_te, hf_te))
        lf_rows.append(metrics(y_te, lf_te))

        # Sweep
        sweep = []
        for tau in np.linspace(0.1, 0.9, 17):
            ch_v = (scores_val >= tau).astype(float)
            routed_v = ch_v * hf_val + (1.0 - ch_v) * lf_val
            vn = float(nse(y_val, routed_v))
            ch_t = (scores_test >= tau).astype(float)
            routed_t = ch_t * hf_te + (1.0 - ch_t) * lf_te
            sweep.append({
                "tau": float(tau),
                "val_nse": vn,
                "test_nse": float(nse(y_te, routed_t)),
                "test_kge": float(kge(y_te, routed_t)),
                "hf_usage": float(ch_t.mean()),
            })

        timing = measure_timing(model, n_feat, lookback, device)
        seed_rows.append({"seed": seed, "sweep": sweep, "timing": timing})

        del model, sw, loader, xt_t, xv_t, yt
        _free_cuda(device)

    # Apply both threshold rules
    def argmax_rule(sw): return max(sw, key=lambda r: r["val_nse"])
    def one_se_rule(sw, delta=0.001):
        best = max(r["val_nse"] for r in sw)
        eligible = [r for r in sw if r["val_nse"] >= best - delta]
        return max(eligible, key=lambda r: r["tau"])

    rule_outputs = {}
    for rule_name, rule_fn in [("argmax", argmax_rule), ("one_se_0p001", lambda s: one_se_rule(s, 0.001))]:
        picks = [rule_fn(s["sweep"]) for s in seed_rows]
        agg = {}
        for k in ["tau", "val_nse", "test_nse", "test_kge", "hf_usage"]:
            vs = np.array([p[k] for p in picks])
            agg[f"{k}_mean"] = float(vs.mean())
            agg[f"{k}_std"] = float(vs.std(ddof=1))
            agg[f"{k}_median"] = float(np.median(vs))
        rule_outputs[rule_name] = {"per_seed": picks, "aggregate": agg}

    hf_agg = {k: {"mean": float(np.mean([r[k] for r in hf_rows])),
                   "std": float(np.std([r[k] for r in hf_rows], ddof=1))}
              for k in ["nse", "kge", "rmse"]}
    lf_agg = {k: {"mean": float(np.mean([r[k] for r in lf_rows])),
                   "std": float(np.std([r[k] for r in lf_rows], ddof=1))}
              for k in ["nse", "kge", "rmse"]}
    timing_agg = {
        "hf_us": float(np.mean([s["timing"]["hf_us_per_step"] for s in seed_rows])),
        "lf_us": float(np.mean([s["timing"]["lf_us_per_step"] for s in seed_rows])),
    }

    return {
        "target": name,
        "hf_only": hf_agg,
        "lag1": lf_agg,
        "timing": timing_agg,
        "rules": rule_outputs,
        "per_seed": seed_rows,
    }


def main() -> None:
    cfgs = Path("d:/Water_research/configs")
    model_cfg = load_yaml(str(cfgs / "model/high_fidelity_tcn.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out = {}
    for tag, yaml_name, label in [
        ("ph", "data/usgs_expansion.yaml", "pH"),
        ("dissolved_oxygen", "data/usgs_expansion_do.yaml", "Dissolved oxygen (mg/L)"),
        ("turbidity", "data/usgs_expansion_turbidity.yaml", "Turbidity (FNU)"),
    ]:
        cfg = load_yaml(str(cfgs / yaml_name))
        out[tag] = run_target(label, cfg, model_cfg, device)

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/causal_router")))
    with open(out_dir / "causal_router_all_targets.json", "w") as f:
        json.dump(out, f, indent=2, default=str)

    print("\n===== CAUSAL ROUTER — ALL TARGETS =====")
    fmt = "{:<18} {:<8} {:<22} {:<22} {:<28}"
    print(fmt.format("target", "rule", "NSE (mean±std)", "KGE (mean±std)", "HF% (mean±std / median)"))
    print("-" * 110)
    for t, r in out.items():
        hf = r["hf_only"]["nse"]
        print(f"  {t:<15} HF-only  NSE={hf['mean']:.4f}±{hf['std']:.4f}   KGE={r['hf_only']['kge']['mean']:.3f}")
        lag = r["lag1"]["nse"]
        print(f"  {t:<15} lag-1    NSE={lag['mean']:.4f}")
        for rule, d in r["rules"].items():
            a = d["aggregate"]
            print(f"  {t:<15} {rule:<10} NSE={a['test_nse_mean']:.4f}±{a['test_nse_std']:.4f}  "
                  f"KGE={a['test_kge_mean']:.3f}±{a['test_kge_std']:.3f}  "
                  f"HF%={a['hf_usage_mean']*100:5.2f}%±{a['hf_usage_std']*100:5.2f}% "
                  f"(med {a['hf_usage_median']*100:.2f}%)")


if __name__ == "__main__":
    main()
