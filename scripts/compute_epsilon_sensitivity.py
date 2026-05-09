"""Compute the validation-only delta* selection rule for a sweep of epsilon
tolerance values, demonstrating that delta* selection is stable across a wide
range of analyst-chosen epsilon. (Reviewer MAJOR-B fix.)

Rule: delta* = argmin_delta std_seeds(HF%_val(delta)) subject to
                NSE_val(delta) >= NSE_val(HF-only) - epsilon
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAG_PATH = PROJECT_ROOT / "outputs/experiments/router_diagnostics/diagnostics_summary.json"

DELTAS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
EPSILONS = [0.005, 0.01, 0.02, 0.05]


def one_se(sweep, delta):
    best = max(r["val_nse"] for r in sweep)
    eligible = [r for r in sweep if r["val_nse"] >= best - delta]
    return max(eligible, key=lambda r: r["tau"])


def main():
    diag = json.loads(DIAG_PATH.read_text())
    seed_sweeps = [s["sweep"] for s in diag["seeds"]]
    seeds = [s["seed"] for s in diag["seeds"]]

    # HF-only val NSE per seed (val_nse at tau=0.1, where 100% HF)
    # Actually HF-only is val NSE when always-HF. Find the row with hf_usage closest to 1.0 (smallest tau).
    hf_only_val = []
    for sw in seed_sweeps:
        sw_sorted = sorted(sw, key=lambda r: r["tau"])
        # smallest tau -> all HF
        hf_only_val.append(sw_sorted[0]["val_nse"])
    hf_only_val_mean = float(np.mean(hf_only_val))
    print(f"HF-only val NSE (mean across 5 seeds): {hf_only_val_mean:.4f}")
    print()

    # Per-delta: HF% mean/std, val NSE mean
    print(f"{'delta':<8} {'val NSE mean':<14} {'val HF% mean':<14} {'val HF% std':<14}")
    per_delta = {}
    for d in DELTAS:
        picks = [one_se(sw, d) for sw in seed_sweeps]
        val_nse = [p["val_nse"] for p in picks]
        val_hf = [p["hf_usage"] for p in picks]
        per_delta[d] = {
            "val_nse_mean": float(np.mean(val_nse)),
            "val_hf_mean": float(np.mean(val_hf)),
            "val_hf_std": float(np.std(val_hf, ddof=1)),
        }
        print(f"{d:<8.4f} {per_delta[d]['val_nse_mean']:<14.4f} {per_delta[d]['val_hf_mean']*100:<14.3f} {per_delta[d]['val_hf_std']*100:<14.3f}")

    print()
    print(f"{'epsilon':<10} {'delta*':<10} {'val NSE':<12} {'val HF% mean':<14} {'val HF% std':<14}")
    eps_picks = {}
    for eps in EPSILONS:
        # Select delta* = argmin_delta val_hf_std subject to val_nse_mean >= hf_only_val_mean - eps
        threshold = hf_only_val_mean - eps
        eligible_deltas = [d for d in DELTAS if per_delta[d]["val_nse_mean"] >= threshold]
        if not eligible_deltas:
            print(f"{eps:<10.3f} no eligible delta")
            continue
        delta_star = min(eligible_deltas, key=lambda d: per_delta[d]["val_hf_std"])
        eps_picks[eps] = delta_star
        e = per_delta[delta_star]
        print(f"{eps:<10.3f} {delta_star:<10.4f} {e['val_nse_mean']:<12.4f} {e['val_hf_mean']*100:<14.3f} {e['val_hf_std']*100:<14.3f}")

    print()
    print("=== Stability of delta* across epsilon ===")
    if len(set(eps_picks.values())) == 1:
        d_star = list(eps_picks.values())[0]
        print(f"delta* = {d_star} for ALL epsilon in {EPSILONS} -- stable.")
    else:
        print(f"delta* varies with epsilon: {eps_picks}")

    out_path = PROJECT_ROOT / "outputs/experiments/causal_router/epsilon_sensitivity.json"
    out_path.write_text(json.dumps({
        "hf_only_val_nse_mean": hf_only_val_mean,
        "per_delta": per_delta,
        "epsilon_picks": eps_picks,
    }, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
