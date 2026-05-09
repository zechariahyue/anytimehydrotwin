"""Quick bootstrap block-length sensitivity (B=1000 reps each, fast)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAG_DIR = PROJECT_ROOT / "outputs/experiments/router_diagnostics"
SEEDS = [42, 123, 456, 789, 1024]
N_BOOT = 1500
RNG = np.random.default_rng(2026)


def _nse(y, yhat):
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yhat) ** 2)) / sst


def _kge(y, yhat):
    r = float(np.corrcoef(y, yhat)[0, 1])
    a = float(yhat.std()) / float(y.std())
    b = float(yhat.mean()) / float(y.mean())
    return 1.0 - float(np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2))


def _pick_tau(sweep, delta):
    best = max(r["val_nse"] for r in sweep)
    elig = [r for r in sweep if r["val_nse"] >= best - delta]
    return max(elig, key=lambda r: r["tau"])["tau"]


def _route(hf, lf, score, tau):
    return np.where(score >= tau, hf, lf)


def _ci(y, ya, yb, n_boot, L, rng, metric):
    n = len(y); p = 1.0 / L
    diffs = np.empty(n_boot)
    fn = _nse if metric == "nse" else _kge
    for bi in range(n_boot):
        idx = np.empty(n, dtype=np.int64); i = 0
        while i < n:
            start = rng.integers(0, n); ll = rng.geometric(p); ll = min(ll, n - i)
            for j in range(ll):
                idx[i + j] = (start + j) % n
            i += ll
        diffs[bi] = fn(y[idx], ya[idx]) - fn(y[idx], yb[idx])
    diffs = diffs[np.isfinite(diffs)]
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(diffs.mean())


def main():
    summary = json.loads((DIAG_DIR / "diagnostics_summary.json").read_text())
    sweeps = {s["seed"]: s["sweep"] for s in summary["seeds"]}
    arrays = {s: np.load(DIAG_DIR / f"seed_{s}.npz") for s in SEEDS}
    y_true = arrays[SEEDS[0]]["y_true"]
    lf_pred = arrays[SEEDS[0]]["lf_pred"]

    delta = 0.005
    routed_seedwise = np.empty((len(SEEDS), len(y_true)), dtype=np.float32)
    hf_seedwise = np.empty_like(routed_seedwise)
    for i, s in enumerate(SEEDS):
        tau = _pick_tau(sweeps[s], delta)
        routed_seedwise[i] = _route(arrays[s]["hf_pred"], lf_pred, arrays[s]["score"], tau)
        hf_seedwise[i] = arrays[s]["hf_pred"]
    routed_avg = routed_seedwise.mean(axis=0)
    hf_avg = hf_seedwise.mean(axis=0)

    out = {"delta": delta, "n_boot": N_BOOT, "n_test": int(len(y_true)), "block_lengths": {}}
    for L in [48, 96, 192, 384]:
        rng = np.random.default_rng(2026 + L)
        nse_lo, nse_hi, nse_mu = _ci(y_true, routed_avg, hf_avg, N_BOOT, L, rng, "nse")
        kge_lo, kge_hi, kge_mu = _ci(y_true, routed_avg, hf_avg, N_BOOT, L, rng, "kge")
        out["block_lengths"][f"L_{L}"] = {
            "delta_NSE_routed_vs_HF": {"mean": nse_mu, "lo95": nse_lo, "hi95": nse_hi,
                "verdict": "improvement" if nse_lo > 0 else ("degradation" if nse_hi < 0 else "tie")},
            "delta_KGE_routed_vs_HF": {"mean": kge_mu, "lo95": kge_lo, "hi95": kge_hi,
                "verdict": "improvement" if kge_lo > 0 else ("degradation" if kge_hi < 0 else "tie")},
        }
        print(f"L = {L:>3}: dNSE CI [{nse_lo:+.4f}, {nse_hi:+.4f}] ({out['block_lengths'][f'L_{L}']['delta_NSE_routed_vs_HF']['verdict']})"
              f"  dKGE CI [{kge_lo:+.4f}, {kge_hi:+.4f}] ({out['block_lengths'][f'L_{L}']['delta_KGE_routed_vs_HF']['verdict']})")

    out_path = DIAG_DIR / "block_length_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
