"""LSTM-HF replication of the causal router on Delaware Trenton 1h pH (Round-9 fix).

Replaces the per-station 2-layer TCN HF used in `run_causal_router_delaware.py`
with the same 2-layer LSTM HF used in `run_router_diagnostics_lstm.py`, but
applies it to the only off-Sacramento substantively-routed regime: Delaware
River at Trenton NJ, hourly cadence, pH target. Closes the Round-8 reviewer
MAJOR (LSTM cross-system replication mismatch).

Mirrors `run_target` from `run_causal_router_all_targets.py` and
`train_hf_lstm` from `run_router_diagnostics_lstm.py`. Uses the same
δ-tolerance threshold rule (δ = 0.001) and the same five seeds.

Output:
  outputs/experiments/causal_router/delaware_lstm_trenton_ph_1h.json
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from anytimehydrotwin.data.usgs_expansion_dataset import USGSExpansionDataModule
from anytimehydrotwin.evaluation.metrics import kge, mae, nse, rmse
from anytimehydrotwin.models.regional_lstm import RegionalLSTM
from anytimehydrotwin.models.switch_policy import SwitchMLP
from anytimehydrotwin.training.engine import run_epoch
from anytimehydrotwin.training.losses import hybrid_loss
from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir
from anytimehydrotwin.utils.seed import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_causal_router_all_targets import (  # type: ignore
    CAUSAL_FEATS,
    build_causal_features,
    metrics,
    weighted_bce,
)

SEEDS = [42, 123, 456, 789, 1024]


class LSTMHF(nn.Module):
    """LSTM drop-in for TemporalConvRegressor (same forward signature)."""

    def __init__(self, input_channels: int, hidden_channels: int = 64,
                 num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = RegionalLSTM(
            dynamic_input_dim=input_channels,
            static_input_dim=0,
            hidden_dim=hidden_channels,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs, static=None)


def train_lstm_hf(seed: int, cfg: dict, model_cfg: dict, device: torch.device):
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

    model = LSTMHF(
        input_channels=n_features,
        hidden_channels=model_cfg["hidden_channels"],
        num_layers=2,
        dropout=model_cfg["dropout"],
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

    vp, vt = predict(vl)
    tp, tt = predict(tel)
    val_frame = attach(datasets["val"].metadata, vp, vt)
    test_frame = attach(datasets["test"].metadata, tp, tt)
    return model, val_frame, test_frame, n_features, cfg["lookback"]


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
    return {"hf_us_per_step": hf_us}


def _free_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def run_target_lstm(name: str, cfg: dict, model_cfg: dict, device: torch.device) -> dict:
    print(f"\n### {name} (LSTM HF) ###")
    hf_rows = []
    lf_rows = []
    seed_rows = []

    _free_cuda(device)
    for seed in SEEDS:
        print(f"  seed {seed}")
        model, val_frame, test_frame, n_feat, lookback = train_lstm_hf(seed, cfg, model_cfg, device)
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

    def argmax_rule(sw):
        return max(sw, key=lambda r: r["val_nse"])

    def one_se_rule(sw, delta=0.001):
        best = max(r["val_nse"] for r in sw)
        eligible = [r for r in sw if r["val_nse"] >= best - delta]
        return max(eligible, key=lambda r: r["tau"])

    rule_outputs = {}
    for rule_name, rule_fn in [
        ("argmax", argmax_rule),
        ("one_se_0p001", lambda s: one_se_rule(s, 0.001)),
    ]:
        picks = [rule_fn(s["sweep"]) for s in seed_rows]
        agg = {}
        for k in ["tau", "val_nse", "test_nse", "test_kge", "hf_usage"]:
            vs = np.array([p[k] for p in picks])
            agg[f"{k}_mean"] = float(vs.mean())
            agg[f"{k}_std"] = float(vs.std(ddof=1))
            agg[f"{k}_median"] = float(np.median(vs))
        rule_outputs[rule_name] = {"per_seed": picks, "aggregate": agg}

    hf_agg = {
        k: {
            "mean": float(np.mean([r[k] for r in hf_rows])),
            "std": float(np.std([r[k] for r in hf_rows], ddof=1)),
        }
        for k in ["nse", "kge", "rmse"]
    }
    lf_agg = {
        k: {
            "mean": float(np.mean([r[k] for r in lf_rows])),
            "std": float(np.std([r[k] for r in lf_rows], ddof=1)),
        }
        for k in ["nse", "kge", "rmse"]
    }
    timing_agg = {
        "hf_us": float(np.mean([s["timing"]["hf_us_per_step"] for s in seed_rows])),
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
    cfg = load_yaml("d:/Water_research/configs/data/delaware_ph_1h.yaml")
    model_cfg = load_yaml("d:/Water_research/configs/model/high_fidelity_tcn.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/causal_router")))
    result = run_target_lstm("Delaware Trenton 1h pH (LSTM HF)", cfg, model_cfg, device)

    payload = {
        "target": "ph",
        "cadence": "1h",
        "system": "delaware_trenton",
        "hf_backbone": "lstm",
        "result": result,
    }
    out_path = out_dir / "delaware_lstm_trenton_ph_1h.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\n[saved] {out_path}")

    print("\n===== LSTM HF — DELAWARE TRENTON 1H pH =====")
    hf = result["hf_only"]
    lag = result["lag1"]
    print(f"  HF-only  NSE={hf['nse']['mean']:.4f}±{hf['nse']['std']:.4f}   "
          f"KGE={hf['kge']['mean']:.3f}±{hf['kge']['std']:.3f}")
    print(f"  lag-1    NSE={lag['nse']['mean']:.4f}   KGE={lag['kge']['mean']:.3f}")
    for rule, d in result["rules"].items():
        a = d["aggregate"]
        print(f"  {rule:<12} NSE={a['test_nse_mean']:.4f}±{a['test_nse_std']:.4f}  "
              f"KGE={a['test_kge_mean']:.3f}±{a['test_kge_std']:.3f}  "
              f"HF%={a['hf_usage_mean']*100:5.2f}%±{a['hf_usage_std']*100:5.2f}% "
              f"(med {a['hf_usage_median']*100:.2f}%)")


if __name__ == "__main__":
    main()
