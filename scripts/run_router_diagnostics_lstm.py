"""Stronger-HF replication of the Sacramento-turbidity causal router (MR1).

Replaces the per-station 2-layer TCN HF with a multi-station LSTM HF trained
on pooled sequences (with station one-hots as dynamic features, matching the
TCN's input set). Runs the same causal (pre-HF) router with the 1-SE rule
(delta=0.001) for 5 seeds and emits the same diagnostic table as
run_router_diagnostics.py — so the reader can compare per-seed HF invocation,
oracle at matched budget, and volatility-threshold baseline under a stronger
HF.

Output:
  outputs/experiments/router_diagnostics_lstm/
    - seed_<i>.npz          (y_true, hf_pred, lf_pred, score, volatility)
    - diagnostics_summary.json  (per-seed + oracle + vol-threshold table)
    - diagnostics_table.tex     (LaTeX for the manuscript)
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
from run_causal_router_all_targets import CAUSAL_FEATS, build_causal_features, weighted_bce  # type: ignore

SEEDS = [42, 123, 456, 789, 1024]


class LSTMHF(nn.Module):
    """LSTM drop-in replacement for TemporalConvRegressor (same forward signature)."""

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
        # inputs: (B, T, F)
        return self.net(inputs, static=None)


def metrics_dict(y_true, y_pred):
    return {
        "rmse": float(rmse(y_true, y_pred)),
        "mae": float(mae(y_true, y_pred)),
        "nse": float(nse(y_true, y_pred)),
        "kge": float(kge(y_true, y_pred)),
    }


def one_se_pick(sweep, delta=0.001):
    best = max(r["val_nse"] for r in sweep)
    eligible = [r for r in sweep if r["val_nse"] >= best - delta]
    return max(eligible, key=lambda r: r["tau"])


def train_hf_lstm(seed, cfg, model_cfg, device):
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

    vp, vt = predict(vl); tp, tt = predict(tel)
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


def run_seed(seed, cfg, model_cfg, device):
    print(f"  seed {seed}")
    model, val_frame, test_frame, n_feat, lookback = train_hf_lstm(seed, cfg, model_cfg, device)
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

    sweep = []
    for tau in np.linspace(0.1, 0.9, 17):
        ch_v = (scores_val >= tau).astype(float)
        rv = ch_v * hf_val + (1.0 - ch_v) * lf_val
        vn = float(nse(y_val, rv))
        ch_t = (scores_test >= tau).astype(float)
        rt = ch_t * hf_te + (1.0 - ch_t) * lf_te
        sweep.append({
            "tau": float(tau), "val_nse": vn,
            "test_nse": float(nse(y_te, rt)),
            "test_kge": float(kge(y_te, rt)),
            "hf_usage": float(ch_t.mean()),
        })

    pick = one_se_pick(sweep, delta=0.001)
    timing = measure_timing(model, n_feat, lookback, device)

    hf_global = metrics_dict(y_te, hf_te)
    lf_global = metrics_dict(y_te, lf_te)

    volatility_test = test_c["rolling_std_4"].to_numpy(float)
    datetime_strings = test_c["datetime"].astype(str).to_numpy()
    station_arr = test_c["station_file"].to_numpy()

    del model, sw, loader, xt_t, xv_t, yt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "tau_final": pick["tau"],
        "pick": pick,
        "sweep": sweep,
        "hf_only": hf_global,
        "lf_only": lf_global,
        "timing": timing,
    }, {
        "y_true": y_te,
        "hf_pred": hf_te,
        "lf_pred": lf_te,
        "score": scores_test,
        "volatility": volatility_test,
        "datetime": datetime_strings,
        "station": station_arr,
    }


def compute_oracle(arrays, hf_frac):
    y = arrays["y_true"]; hf = arrays["hf_pred"]; lf = arrays["lf_pred"]
    gain = np.abs(y - lf) - np.abs(y - hf)
    n = len(y); k = int(round(hf_frac * n))
    if k <= 0: return metrics_dict(y, lf)
    if k >= n: return metrics_dict(y, hf)
    idx_hf = np.argpartition(-gain, k - 1)[:k]
    chose_hf = np.zeros(n, dtype=bool); chose_hf[idx_hf] = True
    pred = np.where(chose_hf, hf, lf)
    return metrics_dict(y, pred)


def hf_wins_fraction(arrays):
    y = arrays["y_true"]
    return float(np.mean(np.abs(y - arrays["hf_pred"]) < np.abs(y - arrays["lf_pred"])))


def volatility_threshold_sweep(arrays):
    vol = arrays["volatility"]; y = arrays["y_true"]; hf = arrays["hf_pred"]; lf = arrays["lf_pred"]
    results = []
    for q in np.linspace(0.5, 0.995, 21):
        tau_vol = float(np.quantile(vol, q))
        choose_hf = (vol > tau_vol).astype(float)
        pred = choose_hf * hf + (1.0 - choose_hf) * lf
        results.append({
            "quantile": float(q), "tau_vol": tau_vol,
            "hf_usage": float(choose_hf.mean()),
            **metrics_dict(y, pred),
        })
    return results


def main():
    cfg = load_yaml("d:/Water_research/configs/data/usgs_expansion_turbidity.yaml")
    model_cfg = load_yaml("d:/Water_research/configs/model/high_fidelity_tcn.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/router_diagnostics_lstm")))

    summary = []
    for s in SEEDS:
        rec, arrays = run_seed(s, cfg, model_cfg, device)
        np.savez_compressed(
            out_dir / f"seed_{s}.npz",
            y_true=arrays["y_true"].astype(np.float32),
            hf_pred=arrays["hf_pred"].astype(np.float32),
            lf_pred=arrays["lf_pred"].astype(np.float32),
            score=arrays["score"].astype(np.float32),
            volatility=arrays["volatility"].astype(np.float32),
            datetime=arrays["datetime"].astype(str),
            station=arrays["station"].astype(str),
        )
        rec["hf_wins_fraction"] = hf_wins_fraction(arrays)
        tau = rec["tau_final"]
        ch = (arrays["score"] >= tau).astype(float)
        hf_usage_router = float(ch.mean())
        routed = ch * arrays["hf_pred"] + (1.0 - ch) * arrays["lf_pred"]
        rec["router_1se"] = {
            "tau": float(tau),
            "hf_usage": hf_usage_router,
            **metrics_dict(arrays["y_true"], routed),
        }
        rec["oracle_at_router_budget"] = compute_oracle(arrays, hf_usage_router)
        rec["oracle_budget_sweep"] = {
            f"{int(f * 100)}pct": compute_oracle(arrays, f)
            for f in [0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0]
        }
        rec["vol_threshold_sweep"] = volatility_threshold_sweep(arrays)
        summary.append(rec)

    quantiles = [r["quantile"] for r in summary[0]["vol_threshold_sweep"]]
    mean_nse_by_q = {q: float(np.mean([s["vol_threshold_sweep"][qi]["nse"] for s in summary]))
                     for qi, q in enumerate(quantiles)}
    best_q = max(mean_nse_by_q, key=mean_nse_by_q.get)
    best_qi = quantiles.index(best_q)

    seed_tbl = []
    for rec in summary:
        v = rec["vol_threshold_sweep"][best_qi]
        seed_tbl.append({
            "seed": rec["seed"],
            "hf_only_nse": rec["hf_only"]["nse"],
            "hf_only_kge": rec["hf_only"]["kge"],
            "router_hf_usage": rec["router_1se"]["hf_usage"],
            "router_nse": rec["router_1se"]["nse"],
            "router_kge": rec["router_1se"]["kge"],
            "oracle_nse_at_router_budget": rec["oracle_at_router_budget"]["nse"],
            "oracle_kge_at_router_budget": rec["oracle_at_router_budget"]["kge"],
            "vol_threshold_nse": v["nse"],
            "vol_threshold_kge": v["kge"],
            "vol_threshold_hf_usage": v["hf_usage"],
            "hf_wins_fraction": rec["hf_wins_fraction"],
            "hf_us_per_step": rec["timing"]["hf_us_per_step"],
        })

    out = {
        "seeds": summary,
        "best_vol_quantile": best_q,
        "per_seed_table": seed_tbl,
    }
    (out_dir / "diagnostics_summary.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n===== LSTM-HF PER-SEED DIAGNOSTIC TABLE (turbidity) =====")
    print(f"{'seed':<6} {'HF NSE':<8} {'HF KGE':<8} {'Router HF%':<11} "
          f"{'Router NSE':<11} {'Router KGE':<11} {'Oracle NSE':<11} "
          f"{'Oracle KGE':<11} {'HF-wins %':<10} {'VolThr NSE':<11} "
          f"{'VolThr KGE':<11} {'HF us/step':<10}")
    for row in seed_tbl:
        print(f"{row['seed']:<6} {row['hf_only_nse']:<8.4f} {row['hf_only_kge']:<8.4f} "
              f"{row['router_hf_usage']*100:<11.3f} {row['router_nse']:<11.4f} "
              f"{row['router_kge']:<11.4f} {row['oracle_nse_at_router_budget']:<11.4f} "
              f"{row['oracle_kge_at_router_budget']:<11.4f} {row['hf_wins_fraction']*100:<10.2f} "
              f"{row['vol_threshold_nse']:<11.4f} {row['vol_threshold_kge']:<11.4f} "
              f"{row['hf_us_per_step']:<10.1f}")
    print(f"\nBest volatility quantile (by mean NSE across seeds): q={best_q:.3f}")


if __name__ == "__main__":
    main()
