"""Nested-split LSTM HF causal-router re-evaluation on Delaware Trenton 1h pH.

Companion to run_router_diagnostics_lstm_nested.py (Sacramento turbidity).
Closes the same gate-fitting leakage gap for the second substantively-routed
regime (Delaware Trenton, hourly cadence, pH target):
  - HF LSTM trained on TRAIN split only (unchanged).
  - Causal gate (SwitchMLP) fit on TRAIN frame (NOT val, as in the
    in-sample headline of run_causal_router_delaware_lstm.py).
  - Threshold tau selected via the delta-tolerance rule on the VAL split.
  - Test split is untouched until final evaluation.

Output: outputs/experiments/router_diagnostics_lstm_nested_trenton/{seed_*.npz,
                                                       diagnostics_summary.json}
"""
from __future__ import annotations
import gc, json, sys, time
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
    """LSTM drop-in wrapper (matches run_router_diagnostics_lstm.py)."""
    def __init__(self, input_channels, hidden_channels=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.net = RegionalLSTM(
            dynamic_input_dim=input_channels, static_input_dim=0,
            hidden_dim=hidden_channels, num_layers=num_layers, dropout=dropout,
        )
    def forward(self, inputs):
        return self.net(inputs, static=None)


def one_se_pick(sweep, delta):
    best = max(r["val_nse"] for r in sweep)
    eligible = [r for r in sweep if r["val_nse"] >= best - delta]
    return max(eligible, key=lambda r: r["tau"])


def metrics_dict(y, p):
    return {"nse": float(nse(y, p)), "kge": float(kge(y, p)),
            "rmse": float(rmse(y, p)), "mae": float(mae(y, p))}


def train_hf_lstm(seed, cfg, model_cfg, device):
    """Train LSTM HF; return predictions on train/val/test frames."""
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
    tl_shuf = DataLoader(datasets["train"], batch_size=model_cfg["batch_size"], shuffle=True)
    tl_order = DataLoader(datasets["train"], batch_size=model_cfg["batch_size"], shuffle=False)
    vl = DataLoader(datasets["val"], batch_size=model_cfg["batch_size"], shuffle=False)
    tel = DataLoader(datasets["test"], batch_size=model_cfg["batch_size"], shuffle=False)

    model = LSTMHF(
        input_channels=n_features,
        hidden_channels=model_cfg.get("hidden_channels", 64),
        num_layers=2,
        dropout=model_cfg.get("dropout", 0.1),
    ).to(device)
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
    train_frame = attach(datasets["train"].metadata, trp, trt)
    val_frame = attach(datasets["val"].metadata, vp, vt)
    test_frame = attach(datasets["test"].metadata, tp, tt)
    return model, train_frame, val_frame, test_frame, n_features, cfg["lookback"]


def run_seed(seed, cfg, model_cfg, device):
    print(f"  seed {seed} (nested split: gate on train, tau on val, test untouched)")
    model, train_frame, val_frame, test_frame, n_feat, lookback = train_hf_lstm(seed, cfg, model_cfg, device)

    train_c = build_causal_features(train_frame)
    val_c   = build_causal_features(val_frame)
    test_c  = build_causal_features(test_frame)
    for f in (train_c, val_c, test_c):
        f["hf_error"] = (f["target"] - f["hf_pred"]).abs()
        f["lf_error"] = (f["target"] - f["low_pred"]).abs()
        f["choose_high"] = (f["hf_error"] < f["lf_error"]).astype(float)

    # Gate trained on TRAIN; threshold selected on VAL; test untouched.
    seed_everything(seed)
    xtr = train_c[CAUSAL_FEATS].copy()
    xv  = val_c[CAUSAL_FEATS].copy()
    xte = test_c[CAUSAL_FEATS].copy()
    fm, fs = xtr.mean(), xtr.std().replace(0.0, 1.0)
    xtr_t = torch.tensor(((xtr - fm) / fs).to_numpy(dtype="float32"))
    xv_t  = torch.tensor(((xv  - fm) / fs).to_numpy(dtype="float32"))
    xte_t = torch.tensor(((xte - fm) / fs).to_numpy(dtype="float32"))
    ytr   = torch.tensor(train_c[["choose_high"]].to_numpy(dtype="float32"))

    loader = DataLoader(TensorDataset(xtr_t, ytr), batch_size=256, shuffle=True)
    sw = SwitchMLP(input_dim=len(CAUSAL_FEATS), hidden_dim=32).to(device)
    so = torch.optim.Adam(sw.parameters(), lr=5e-4)
    pr = float(train_c["choose_high"].mean())
    pw = max((1.0 - pr) / max(pr, 1e-6), 1.0)
    for _ in range(10):
        run_epoch(sw, loader, so, device, loss_fn=lambda p, t: weighted_bce(p, t, pw))
    sw.eval()
    with torch.no_grad():
        scores_val  = sw(xv_t.to(device)).cpu().numpy().reshape(-1)
        scores_test = sw(xte_t.to(device)).cpu().numpy().reshape(-1)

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
    hf_global = metrics_dict(y_te, hf_te)
    lf_global = metrics_dict(y_te, lf_te)
    volatility_test = test_c["rolling_std_4"].to_numpy(float)
    datetime_strings = test_c["datetime"].astype(str).to_numpy()
    station_arr = test_c["station_file"].to_numpy()

    del model, sw, loader, xtr_t, xv_t, xte_t, ytr
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seed": seed, "protocol": "nested_split_gate_on_train",
        "tau_final": pick["tau"], "pick": pick, "sweep": sweep,
        "hf_only": hf_global, "lf_only": lf_global,
    }, {
        "y_true": y_te, "hf_pred": hf_te, "lf_pred": lf_te,
        "score": scores_test, "volatility": volatility_test,
        "datetime": datetime_strings, "station": station_arr,
    }


def main():
    cfg = load_yaml("d:/Water_research/configs/data/delaware_ph_1h.yaml")
    # The Delaware LSTM HF in run_causal_router_delaware_lstm.py uses the
    # high_fidelity_tcn config (same hyperparams as Sacramento LSTM HF).
    model_cfg = load_yaml("d:/Water_research/configs/model/high_fidelity_tcn.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Nested-split LSTM HF re-evaluation (Delaware Trenton 1h pH), device={device}")

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/router_diagnostics_lstm_nested_trenton")))
    summary = {
        "protocol": "nested_split: HF and gate fit on train, tau on val, test untouched",
        "system": "delaware_trenton",
        "cadence": "1h",
        "target": "ph",
        "seeds": [],
    }
    t0 = time.time()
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
        summary["seeds"].append(rec)
        (out_dir / "diagnostics_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        elapsed = (time.time() - t0) / 60
        print(f"    seed {s}: router NSE={rec['pick']['test_nse']:.4f} "
              f"KGE={rec['pick']['test_kge']:.4f} "
              f"HF%={rec['pick']['hf_usage']*100:.2f}  "
              f"(cumulative {elapsed:.1f} min)")

    print(f"\n=== Done in {(time.time()-t0)/60:.1f} min ===")
    nses = [s["pick"]["test_nse"] for s in summary["seeds"]]
    kges = [s["pick"]["test_kge"] for s in summary["seeds"]]
    hfs = [s["pick"]["hf_usage"] for s in summary["seeds"]]
    hfo_nses = [s["hf_only"]["nse"] for s in summary["seeds"]]
    hfo_kges = [s["hf_only"]["kge"] for s in summary["seeds"]]
    print(f"Router NSE   : {np.mean(nses):.4f} +/- {np.std(nses):.4f}")
    print(f"Router KGE   : {np.mean(kges):.4f} +/- {np.std(kges):.4f}")
    print(f"HF invocation: {100*np.mean(hfs):.2f}% +/- {100*np.std(hfs):.2f}%")
    print(f"HF-only      : NSE {np.mean(hfo_nses):.4f}  KGE {np.mean(hfo_kges):.4f}")


if __name__ == "__main__":
    main()
