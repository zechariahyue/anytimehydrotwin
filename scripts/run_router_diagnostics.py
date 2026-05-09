"""Diagnostic run that saves per-seed per-step arrays for Sacramento turbidity.

Re-runs the causal router for 5 seeds on Sacramento turbidity and writes raw
arrays needed for the peer-review fix bundle:

  - oracle routing analysis (MR3 / Q2): per-step min |error| ceiling
  - volatility-threshold baseline (CF3 / Q5): rolling_std(target) > tau policy
  - seed-variance decomposition (AE2 / Q1): TCN NSE vs. router HF% correlation
  - storm-event analysis (AE3): stratify HF% by volatility quantile

Arrays dumped per seed to outputs/experiments/router_diagnostics/seed_<i>.npz:
    y_true, hf_pred, lf_pred, volatility, score, datetime (strings), station.

Also writes a summary JSON with oracle / volatility-threshold / seed-variance
results so downstream tables can read it without re-running the model.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from anytimehydrotwin.evaluation.metrics import kge, mae, nse, rmse
from anytimehydrotwin.models.switch_policy import SwitchMLP
from anytimehydrotwin.training.engine import run_epoch
from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir
from anytimehydrotwin.utils.seed import seed_everything

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_causal_router_all_targets import (  # type: ignore
    CAUSAL_FEATS, build_causal_features, train_hf_and_get_preds, weighted_bce,
)

SEEDS = [42, 123, 456, 789, 1024]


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


def run_seed(seed, cfg, model_cfg, device):
    print(f"  seed {seed}")
    model, val_frame, test_frame, n_feat, lookback = train_hf_and_get_preds(
        seed, cfg, model_cfg, device,
    )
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
    tau_final = pick["tau"]

    volatility_test = test_c["rolling_std_4"].to_numpy(float)
    datetime_strings = test_c["datetime"].astype(str).to_numpy()
    station_arr = test_c["station_file"].to_numpy()

    hf_global = metrics_dict(y_te, hf_te)
    lf_global = metrics_dict(y_te, lf_te)

    del model, sw, loader, xt_t, xv_t, yt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "tau_final": tau_final,
        "pick": pick,
        "sweep": sweep,
        "hf_only": hf_global,
        "lf_only": lf_global,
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
    """Oracle routing: top-hf_frac of steps (by HF advantage over LF) use HF."""
    y = arrays["y_true"]
    hf = arrays["hf_pred"]
    lf = arrays["lf_pred"]
    hf_err = np.abs(y - hf)
    lf_err = np.abs(y - lf)
    # per-step gain from using HF instead of LF (positive = HF is better)
    gain = lf_err - hf_err
    n = len(y)
    k = int(round(hf_frac * n))
    if k <= 0:
        return metrics_dict(y, lf)
    if k >= n:
        return metrics_dict(y, hf)
    # pick top-k gain steps for HF
    idx_hf = np.argpartition(-gain, k - 1)[:k]
    chose_hf = np.zeros(n, dtype=bool)
    chose_hf[idx_hf] = True
    pred = np.where(chose_hf, hf, lf)
    return metrics_dict(y, pred)


def hf_wins_fraction(arrays):
    """Fraction of steps where |HF err| < |LF err| (ties count as HF loss)."""
    y = arrays["y_true"]
    hf_err = np.abs(y - arrays["hf_pred"])
    lf_err = np.abs(y - arrays["lf_pred"])
    return float(np.mean(hf_err < lf_err))


def volatility_threshold_sweep(arrays):
    """Sweep tau_vol over quantiles of rolling_std_4, report routed metrics."""
    vol = arrays["volatility"]
    y = arrays["y_true"]
    hf = arrays["hf_pred"]
    lf = arrays["lf_pred"]
    results = []
    for q in np.linspace(0.5, 0.995, 21):
        tau_vol = float(np.quantile(vol, q))
        choose_hf = (vol > tau_vol).astype(float)
        pred = choose_hf * hf + (1.0 - choose_hf) * lf
        results.append({
            "quantile": float(q),
            "tau_vol": tau_vol,
            "hf_usage": float(choose_hf.mean()),
            **metrics_dict(y, pred),
        })
    return results


def main():
    cfg = load_yaml("d:/Water_research/configs/data/usgs_expansion_turbidity.yaml")
    model_cfg = load_yaml("d:/Water_research/configs/model/high_fidelity_tcn.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/router_diagnostics")))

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
        # Causal-router metrics at 1-SE tau
        tau = rec["tau_final"]
        ch = (arrays["score"] >= tau).astype(float)
        hf_usage_router = float(ch.mean())
        routed = ch * arrays["hf_pred"] + (1.0 - ch) * arrays["lf_pred"]
        rec["router_1se"] = {
            "tau": float(tau),
            "hf_usage": hf_usage_router,
            **metrics_dict(arrays["y_true"], routed),
        }
        # Oracle at matched HF budget
        rec["oracle_at_router_budget"] = compute_oracle(arrays, hf_usage_router)
        # Oracle at fixed budgets
        rec["oracle_budget_sweep"] = {
            f"{int(f * 100)}pct": compute_oracle(arrays, f)
            for f in [0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0]
        }
        # Volatility-threshold sweep (apply to arrays)
        rec["vol_threshold_sweep"] = volatility_threshold_sweep(arrays)
        summary.append(rec)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Pick best volatility quantile by validation — proxy here: use median seed
    # by picking quantile that maximises mean NSE across seeds.
    quantiles = [r["quantile"] for r in summary[0]["vol_threshold_sweep"]]
    mean_nse_by_q = {}
    for qi, q in enumerate(quantiles):
        vals = [s["vol_threshold_sweep"][qi]["nse"] for s in summary]
        mean_nse_by_q[q] = float(np.mean(vals))
    best_q = max(mean_nse_by_q, key=mean_nse_by_q.get)
    best_qi = quantiles.index(best_q)

    seed_tbl = []
    for rec in summary:
        v = rec["vol_threshold_sweep"][best_qi]
        seed_tbl.append({
            "seed": rec["seed"],
            "hf_only_nse": rec["hf_only"]["nse"],
            "router_hf_usage": rec["router_1se"]["hf_usage"],
            "router_nse": rec["router_1se"]["nse"],
            "router_kge": rec["router_1se"]["kge"],
            "oracle_nse_at_router_budget": rec["oracle_at_router_budget"]["nse"],
            "oracle_kge_at_router_budget": rec["oracle_at_router_budget"]["kge"],
            "vol_threshold_nse": v["nse"],
            "vol_threshold_kge": v["kge"],
            "vol_threshold_hf_usage": v["hf_usage"],
            "hf_wins_fraction": rec["hf_wins_fraction"],
        })

    out = {
        "seeds": summary,
        "best_vol_quantile": best_q,
        "per_seed_table": seed_tbl,
    }
    (out_dir / "diagnostics_summary.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n===== PER-SEED DIAGNOSTIC TABLE (turbidity) =====")
    print(f"{'seed':<6} {'HF-only NSE':<12} {'Router HF%':<12} {'Router NSE':<12} {'Router KGE':<12} "
          f"{'Oracle@budget NSE':<18} {'Oracle@budget KGE':<18} {'HF wins (%)':<12} "
          f"{'VolThr NSE':<12} {'VolThr KGE':<12} {'VolThr HF%':<12}")
    for row in seed_tbl:
        print(f"{row['seed']:<6} "
              f"{row['hf_only_nse']:<12.4f} "
              f"{row['router_hf_usage']*100:<12.2f} "
              f"{row['router_nse']:<12.4f} "
              f"{row['router_kge']:<12.4f} "
              f"{row['oracle_nse_at_router_budget']:<18.4f} "
              f"{row['oracle_kge_at_router_budget']:<18.4f} "
              f"{row['hf_wins_fraction']*100:<12.2f} "
              f"{row['vol_threshold_nse']:<12.4f} "
              f"{row['vol_threshold_kge']:<12.4f} "
              f"{row['vol_threshold_hf_usage']*100:<12.2f}")
    print(f"\nBest volatility quantile (by mean NSE across seeds): q={best_q:.3f}")


if __name__ == "__main__":
    main()
