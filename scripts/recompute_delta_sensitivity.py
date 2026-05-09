"""Recompute the delta-sensitivity table from the audited diagnostic-run sweeps
so that the delta=0.001 row matches tab:causal_router and tab:router_diagnostics.

Previously the delta-sensitivity table used the original causal_router_all_targets
sweep (mean 14.68% at delta=0.001), which is inconsistent with the diagnostic
re-run (mean 9.47%). We use the diagnostic sweeps now.

For pH and DO, we keep the original sweeps because no diagnostic re-run exists
for those targets; we note this in the table caption.
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAG_PATH = PROJECT_ROOT / "outputs/experiments/router_diagnostics/diagnostics_summary.json"
ORIG_PATH = PROJECT_ROOT / "outputs/experiments/causal_router/causal_router_all_targets.json"


def one_se(sweep, delta):
    best = max(r["val_nse"] for r in sweep)
    eligible = [r for r in sweep if r["val_nse"] >= best - delta]
    return max(eligible, key=lambda r: r["tau"])


def summarise_picks(picks):
    hf = np.array([p["hf_usage"] for p in picks])
    nse = np.array([p["test_nse"] for p in picks])
    kge = np.array([p["test_kge"] for p in picks])
    return {
        "hf_mean": float(hf.mean()),
        "hf_std": float(hf.std(ddof=1)),
        "hf_median": float(np.median(hf)),
        "nse_mean": float(nse.mean()),
        "nse_std": float(nse.std(ddof=1)),
        "kge_mean": float(kge.mean()),
        "kge_std": float(kge.std(ddof=1)),
    }


def main():
    deltas = [0.0005, 0.001, 0.002, 0.005]
    out = {}

    # Turbidity from diagnostic run
    diag = json.loads(DIAG_PATH.read_text())
    turb_sweeps = [s["sweep"] for s in diag["seeds"]]
    out["turbidity"] = {}
    for d in deltas:
        picks = [one_se(sw, d) for sw in turb_sweeps]
        out["turbidity"][f"delta_{d}"] = summarise_picks(picks)

    # pH and DO from original
    orig = json.loads(ORIG_PATH.read_text())
    for tag in ["ph", "dissolved_oxygen"]:
        sweeps = [s["sweep"] for s in orig[tag]["per_seed"]]
        out[tag] = {}
        for d in deltas:
            picks = [one_se(sw, d) for sw in sweeps]
            out[tag][f"delta_{d}"] = summarise_picks(picks)

    print(f"{'target':<20} {'delta':<10} {'HF% med':<10} {'HF% mean':<14} {'NSE mean':<14} {'KGE mean':<14}")
    print("-" * 90)
    for target, entries in out.items():
        for d in deltas:
            e = entries[f"delta_{d}"]
            print(f"  {target:<17} {d:<10.4f} {e['hf_median']*100:<10.3f} "
                  f"{e['hf_mean']*100:5.2f}±{e['hf_std']*100:5.2f}% "
                  f"{e['nse_mean']:.4f}±{e['nse_std']:.4f}  "
                  f"{e['kge_mean']:.3f}±{e['kge_std']:.3f}")

    # Also compute principled delta-selection rule output:
    # Pick delta that minimises (validation HF invocation variance across seeds).
    # This is a simple validation-based rule that doesn't need test access.
    print("\n=== Principled delta selection (per target): pick delta minimising val-HF-invocation variance ===")
    for target, entries in out.items():
        var_by_d = {d: entries[f"delta_{d}"]["hf_std"] for d in deltas}
        d_star = min(var_by_d, key=var_by_d.get)
        print(f"  {target}: argmin delta = {d_star} (HF std {var_by_d[d_star]*100:.2f}%); other: {var_by_d}")

    out_path = PROJECT_ROOT / "outputs/experiments/causal_router/delta_sensitivity_audited.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
