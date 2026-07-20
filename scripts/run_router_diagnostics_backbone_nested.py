"""Nested-split causal-router re-evaluation, parameterised by HF backbone and regime.

Added for Reviewer 1 comment R1.3 (JoH HYDROL81933): "include stronger HF backbones, such
as Transformer-based, attention-based, or hydrology-informed sequence models; or explicitly
state that the operating envelope is valid only for the evaluated TCN/LSTM-class HFs."

This script answers the first horn. It reproduces EXACTLY the nested protocol of
run_router_diagnostics_lstm_nested.py (Sacramento) and
run_router_diagnostics_lstm_nested_trenton.py (Trenton) --
  * HF trained on TRAIN only,
  * causal gate (SwitchMLP) fit on the TRAIN frame,
  * threshold tau selected by the delta-tolerance rule on VAL,
  * TEST untouched until final evaluation,
-- and changes exactly one thing: the HF backbone class.

Everything downstream of the HF forward pass (causal features, gate, tau sweep, metrics)
is byte-for-byte the same code path, so a difference in the result is attributable to the
backbone and not to the harness.

Validation contract: running `--backbone lstm --regime sacramento_turbidity` must reproduce
the audited numbers in outputs/experiments/router_diagnostics_lstm_nested/ (router NSE
0.6679, KGE 0.7473, HF 3.15%). If it does not, the harness is wrong and no Transformer
number it produces may be trusted.

Usage:
    python scripts/run_router_diagnostics_backbone_nested.py --backbone transformer \
        --regime sacramento_turbidity
"""
from __future__ import annotations

import argparse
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
from anytimehydrotwin.models.high_fidelity import TemporalConvRegressor
from anytimehydrotwin.models.regional_lstm import RegionalLSTM
from anytimehydrotwin.models.switch_policy import SwitchMLP
from anytimehydrotwin.models.transformer_hf import TransformerHF
from anytimehydrotwin.training.engine import run_epoch
from anytimehydrotwin.training.losses import hybrid_loss
from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir
from anytimehydrotwin.utils.seed import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_causal_router_all_targets import (  # type: ignore  # noqa: E402
    CAUSAL_FEATS, build_causal_features, weighted_bce,
)

SEEDS = [42, 123, 456, 789, 1024]
DELTA = 0.001

REGIMES = {
    "sacramento_turbidity": {
        "cfg": "d:/Water_research/configs/data/usgs_expansion_turbidity.yaml",
        "system": "sacramento_delta", "cadence": "15min", "target": "turbidity",
    },
    "trenton_ph_1h": {
        "cfg": "d:/Water_research/configs/data/delaware_ph_1h.yaml",
        "system": "delaware_trenton", "cadence": "1h", "target": "ph",
    },
}


class LSTMHF(nn.Module):
    """LSTM drop-in (identical to the audited nested-split scripts)."""

    def __init__(self, input_channels, hidden_channels=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.net = RegionalLSTM(dynamic_input_dim=input_channels, static_input_dim=0,
                                hidden_dim=hidden_channels, num_layers=num_layers,
                                dropout=dropout)

    def forward(self, inputs):
        return self.net(inputs, static=None)


def build_backbone(name: str, n_features: int, model_cfg: dict) -> nn.Module:
    hidden = model_cfg.get("hidden_channels", 64)
    dropout = model_cfg.get("dropout", 0.1)
    if name == "lstm":
        return LSTMHF(n_features, hidden, num_layers=2, dropout=dropout)
    if name == "transformer":
        return TransformerHF(input_channels=n_features, hidden_channels=hidden,
                             num_layers=2, dropout=dropout, n_heads=4)
    if name == "tcn":
        return TemporalConvRegressor(input_channels=n_features, hidden_channels=hidden,
                                     kernel_size=model_cfg["kernel_size"], dropout=dropout)
    raise ValueError(f"unknown backbone: {name}")


def one_se_pick(sweep, delta):
    best = max(r["val_nse"] for r in sweep)
    eligible = [r for r in sweep if r["val_nse"] >= best - delta]
    return max(eligible, key=lambda r: r["tau"])


def metrics_dict(y, p):
    return {"nse": float(nse(y, p)), "kge": float(kge(y, p)),
            "rmse": float(rmse(y, p)), "mae": float(mae(y, p))}


def train_hf(backbone, seed, cfg, model_cfg, device):
    seed_everything(seed)
    n_features = len(cfg["feature_columns"])
    col = cfg["target_column"]
    dm = USGSExpansionDataModule(
        dataset_path=cfg["dataset_path"], station_files=cfg["station_files"],
        feature_columns=cfg["feature_columns"], target_column=col,
        lookback=cfg["lookback"],
    )
    artifacts = dm.load_frames()
    datasets = dm.build_datasets()
    tl_shuf = DataLoader(datasets["train"], batch_size=model_cfg["batch_size"], shuffle=True)
    tl_order = DataLoader(datasets["train"], batch_size=model_cfg["batch_size"], shuffle=False)
    vl = DataLoader(datasets["val"], batch_size=model_cfg["batch_size"], shuffle=False)
    tel = DataLoader(datasets["test"], batch_size=model_cfg["batch_size"], shuffle=False)

    model = build_backbone(backbone, n_features, model_cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=model_cfg["learning_rate"])
    lf = lambda p, t: hybrid_loss(p, t, alpha=model_cfg.get("physics_alpha", 0.0))
    best_state, best = None, float("inf")
    for _ in range(model_cfg["epochs"]):
        run_epoch(model, tl_shuf, opt, device, loss_fn=lf)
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

    trp, trt = predict(tl_order)
    vp, vt = predict(vl)
    tp, tt = predict(tel)
    return (model,
            attach(datasets["train"].metadata, trp, trt),
            attach(datasets["val"].metadata, vp, vt),
            attach(datasets["test"].metadata, tp, tt))


def run_seed(backbone, seed, cfg, model_cfg, device):
    print(f"  seed {seed} [{backbone}] nested: gate on train, tau on val, test untouched")
    model, train_frame, val_frame, test_frame = train_hf(backbone, seed, cfg, model_cfg, device)

    train_c = build_causal_features(train_frame)
    val_c = build_causal_features(val_frame)
    test_c = build_causal_features(test_frame)
    for f in (train_c, val_c, test_c):
        f["hf_error"] = (f["target"] - f["hf_pred"]).abs()
        f["lf_error"] = (f["target"] - f["low_pred"]).abs()
        f["choose_high"] = (f["hf_error"] < f["lf_error"]).astype(float)

    seed_everything(seed)
    xtr, xv, xte = (train_c[CAUSAL_FEATS].copy(), val_c[CAUSAL_FEATS].copy(),
                    test_c[CAUSAL_FEATS].copy())
    fm, fs = xtr.mean(), xtr.std().replace(0.0, 1.0)
    xtr_t = torch.tensor(((xtr - fm) / fs).to_numpy(dtype="float32"))
    xv_t = torch.tensor(((xv - fm) / fs).to_numpy(dtype="float32"))
    xte_t = torch.tensor(((xte - fm) / fs).to_numpy(dtype="float32"))
    ytr = torch.tensor(train_c[["choose_high"]].to_numpy(dtype="float32"))

    loader = DataLoader(TensorDataset(xtr_t, ytr), batch_size=256, shuffle=True)
    sw = SwitchMLP(input_dim=len(CAUSAL_FEATS), hidden_dim=32).to(device)
    so = torch.optim.Adam(sw.parameters(), lr=5e-4)
    pr = float(train_c["choose_high"].mean())
    pw = max((1.0 - pr) / max(pr, 1e-6), 1.0)
    for _ in range(10):
        run_epoch(sw, loader, so, device, loss_fn=lambda p, t: weighted_bce(p, t, pw))
    sw.eval()
    with torch.no_grad():
        scores_val = sw(xv_t.to(device)).cpu().numpy().reshape(-1)
        scores_test = sw(xte_t.to(device)).cpu().numpy().reshape(-1)

    y_val, hf_val, lf_val = (val_c["target"].to_numpy(float),
                             val_c["hf_pred"].to_numpy(float),
                             val_c["low_pred"].to_numpy(float))
    y_te, hf_te, lf_te = (test_c["target"].to_numpy(float),
                          test_c["hf_pred"].to_numpy(float),
                          test_c["low_pred"].to_numpy(float))

    sweep = []
    for tau in np.linspace(0.1, 0.9, 17):
        ch_v = (scores_val >= tau).astype(float)
        ch_t = (scores_test >= tau).astype(float)
        rt = ch_t * hf_te + (1.0 - ch_t) * lf_te
        sweep.append({
            "tau": float(tau),
            "val_nse": float(nse(y_val, ch_v * hf_val + (1.0 - ch_v) * lf_val)),
            "test_nse": float(nse(y_te, rt)), "test_kge": float(kge(y_te, rt)),
            "hf_usage": float(ch_t.mean()),
        })

    pick = one_se_pick(sweep, delta=DELTA)
    rec = {
        "seed": seed, "backbone": backbone,
        "protocol": "nested_split_gate_on_train",
        "tau_final": pick["tau"], "pick": pick, "sweep": sweep,
        "hf_only": metrics_dict(y_te, hf_te), "lf_only": metrics_dict(y_te, lf_te),
    }
    arrays = {
        "y_true": y_te, "hf_pred": hf_te, "lf_pred": lf_te, "score": scores_test,
        "volatility": test_c["rolling_std_4"].to_numpy(float),
        "datetime": test_c["datetime"].astype(str).to_numpy(),
        "station": test_c["station_file"].to_numpy(),
    }

    del model, sw, loader, xtr_t, xv_t, xte_t, ytr
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["lstm", "transformer", "tcn"])
    ap.add_argument("--regime", required=True, choices=sorted(REGIMES))
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()

    spec = REGIMES[args.regime]
    cfg = load_yaml(spec["cfg"])
    model_cfg = load_yaml("d:/Water_research/configs/model/high_fidelity_tcn.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tag = f"{args.backbone}_{args.regime}{args.out_suffix}"
    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments"
                                  / f"router_diagnostics_nested_{tag}")))
    print(f"Nested-split [{args.backbone}] HF on {spec['system']}/{spec['cadence']}/"
          f"{spec['target']}, device={device}")

    summary = {
        "protocol": "nested_split: HF and gate fit on train, tau on val, test untouched",
        "backbone": args.backbone, "regime": args.regime, "delta": DELTA,
        "system": spec["system"], "cadence": spec["cadence"], "target": spec["target"],
        "seeds": [],
    }
    t0 = time.time()
    for s in SEEDS:
        rec, arrays = run_seed(args.backbone, s, cfg, model_cfg, device)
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
        summary["seeds"].append(rec)
        (out_dir / "diagnostics_summary.json").write_text(
            json.dumps(summary, indent=2, default=str))
        print(f"    seed {s}: router NSE={rec['pick']['test_nse']:.4f} "
              f"KGE={rec['pick']['test_kge']:.4f} HF%={rec['pick']['hf_usage']*100:.2f} "
              f"| HF-only NSE={rec['hf_only']['nse']:.4f} KGE={rec['hf_only']['kge']:.4f} "
              f"| LF-only NSE={rec['lf_only']['nse']:.4f}  ({(time.time()-t0)/60:.1f} min)")

    g = lambda k: [s["pick"][k] for s in summary["seeds"]]
    ho = lambda k: [s["hf_only"][k] for s in summary["seeds"]]
    lo = lambda k: [s["lf_only"][k] for s in summary["seeds"]]
    print(f"\n=== [{args.backbone} / {args.regime}] done in {(time.time()-t0)/60:.1f} min ===")
    print(f"Router  NSE {np.mean(g('test_nse')):.4f} +/- {np.std(g('test_nse')):.4f}   "
          f"KGE {np.mean(g('test_kge')):.4f} +/- {np.std(g('test_kge')):.4f}   "
          f"HF% {100*np.mean(g('hf_usage')):.2f} +/- {100*np.std(g('hf_usage')):.2f}")
    print(f"HF-only NSE {np.mean(ho('nse')):.4f} +/- {np.std(ho('nse')):.4f}   "
          f"KGE {np.mean(ho('kge')):.4f} +/- {np.std(ho('kge')):.4f}")
    print(f"LF-only NSE {np.mean(lo('nse')):.4f}   KGE {np.mean(lo('kge')):.4f}")
    print(f"dNSE(HF-LF) = {np.mean(ho('nse')) - np.mean(lo('nse')):+.4f}   "
          f"dKGE(router-HF) = {np.mean(g('test_kge')) - np.mean(ho('kge')):+.4f}")
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
