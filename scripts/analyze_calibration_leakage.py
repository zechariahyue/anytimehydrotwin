"""Leakage-safe calibration sensitivity for the causal router.

Addresses Codex round 8 [MAJOR]: gate fitting and threshold selection both use
the validation split, raising overlap concerns. We construct two sensitivity
analyses purely from existing artifacts (no GPU re-run):

  (A) Cross-seed leave-one-seed-out (LOSO) calibration. For each held-out
      seed s, pick tau via the delta-tolerance rule using the median val_nse
      landscape over the OTHER 4 seeds. Apply to seed s's test arrays. Report
      mean +/- std over 5 LOSO folds.

  (B) Temporal test-half split. Each seed's test trajectory (165k 15-min steps,
      2023-03-29 -> 2025-10-01) is split chronologically into test-A (earlier
      half) and test-B (later half). Recompute "val_nse(tau)" on test-A from
      saved gate scores + HF/LF predictions, apply the delta-tolerance rule,
      evaluate on test-B. Test-A is data the gate's MLP never saw during
      training (it was held-out test), so this is a clean nested-calibration
      argument.

Reads: repo/outputs/experiments/causal_router/causal_router_turbidity.json (val
sweeps), repo/outputs/experiments/router_diagnostics/seed_*.npz (per-step test
arrays incl. gate scores).

Writes: repo/outputs/experiments/calibration_leakage/{summary.json, table.tex}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 123, 456, 789, 1024]
DELTA = 0.005  # validation-selected delta* (matches main paper)
DELTA_REF = 0.001  # conservative reference delta


def nse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum((y_true - y_true.mean()) ** 2)
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def kge(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.std() == 0 or y_pred.std() == 0:
        return float("nan")
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    alpha = float(y_pred.std() / y_true.std())
    beta = float(y_pred.mean() / y_true.mean()) if y_true.mean() != 0 else float("nan")
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def delta_tolerance_pick(sweep_pairs, delta):
    """sweep_pairs: list of (tau, val_nse). Return tau via 1-SE/delta-tolerance rule."""
    best = max(v for _, v in sweep_pairs)
    eligible = [(t, v) for t, v in sweep_pairs if v >= best - delta]
    return max(eligible, key=lambda r: r[0])[0]


def load_val_sweeps():
    p = PROJECT_ROOT / "outputs/experiments/causal_router/causal_router_turbidity.json"
    obj = json.load(open(p))
    out = {}
    for s in obj["seeds"]:
        seed = int(s["seed"])
        sweep = [(float(r["tau"]), float(r["val_nse"]), float(r["test_nse"]),
                  float(r["test_kge"]), float(r["hf_usage_actual"]))
                 for r in s["router_threshold_sweep"]]
        out[seed] = sweep
    return out


def load_test_arrays():
    out = {}
    for seed in SEEDS:
        p = PROJECT_ROOT / f"outputs/experiments/router_diagnostics/seed_{seed}.npz"
        d = np.load(p, allow_pickle=True)
        # Ensure datetime ordering
        dt = d["datetime"]
        # already in chronological order from script, but sort defensively
        order = np.argsort(dt)
        out[seed] = {
            "y": d["y_true"][order].astype(float),
            "hf": d["hf_pred"][order].astype(float),
            "lf": d["lf_pred"][order].astype(float),
            "score": d["score"][order].astype(float),
            "datetime": dt[order],
        }
    return out


def loso_calibration(val_sweeps):
    """For each held-out seed s, pick tau from median val_nse landscape over the
    other 4 seeds, then read off test metrics from seed s's own sweep at the
    closest tabulated tau."""
    taus = sorted({t for sw in val_sweeps.values() for (t, *_) in sw})
    rows = []
    for hold in SEEDS:
        donors = [s for s in SEEDS if s != hold]
        median_val = []
        for tau in taus:
            vs = []
            for s in donors:
                # find row with matching tau
                for (t, vn, *_) in val_sweeps[s]:
                    if abs(t - tau) < 1e-6:
                        vs.append(vn)
                        break
            median_val.append((tau, float(np.median(vs))))
        for delta_label, delta in [("delta_star_0.005", DELTA), ("delta_ref_0.001", DELTA_REF)]:
            tau_sel = delta_tolerance_pick(median_val, delta)
            # read test metrics at this tau on held-out seed
            for (t, vn, tn, tk, hu) in val_sweeps[hold]:
                if abs(t - tau_sel) < 1e-6:
                    rows.append({
                        "held_out_seed": hold,
                        "delta": delta_label,
                        "tau_selected": tau_sel,
                        "test_nse": tn,
                        "test_kge": tk,
                        "hf_usage": hu,
                    })
                    break
    return rows


def temporal_split_calibration(test_arrays):
    """For each seed: split its test trajectory into chronological halves.
    Sweep tau on test-A (compute routed NSE), pick tau via delta-tolerance,
    evaluate on test-B. This is leakage-safe because test-A is data the
    MLP gate never saw during training (training used the validation split,
    which is chronologically earlier than test).
    """
    rows = []
    taus = np.linspace(0.1, 0.9, 17)
    for seed in SEEDS:
        a = test_arrays[seed]
        n = len(a["y"])
        cut = n // 2
        y_a, hf_a, lf_a, sc_a = (a["y"][:cut], a["hf"][:cut],
                                 a["lf"][:cut], a["score"][:cut])
        y_b, hf_b, lf_b, sc_b = (a["y"][cut:], a["hf"][cut:],
                                 a["lf"][cut:], a["score"][cut:])
        sweep_a = []
        for tau in taus:
            choose = (sc_a >= tau).astype(float)
            routed = choose * hf_a + (1.0 - choose) * lf_a
            sweep_a.append((float(tau), nse(y_a, routed)))
        for delta_label, delta in [("delta_star_0.005", DELTA), ("delta_ref_0.001", DELTA_REF)]:
            tau_sel = delta_tolerance_pick(sweep_a, delta)
            choose_b = (sc_b >= tau_sel).astype(float)
            routed_b = choose_b * hf_b + (1.0 - choose_b) * lf_b
            rows.append({
                "seed": seed,
                "delta": delta_label,
                "tau_selected": float(tau_sel),
                "test_b_nse": nse(y_b, routed_b),
                "test_b_kge": kge(y_b, routed_b),
                "test_b_hf_usage": float(choose_b.mean()),
                # also report test-A for cross-checking
                "test_a_nse": nse(y_a, (sc_a >= tau_sel).astype(float) * hf_a +
                                  (1.0 - (sc_a >= tau_sel).astype(float)) * lf_a),
                "n_test_a": int(cut),
                "n_test_b": int(n - cut),
                # baselines on test-B
                "hf_only_b_nse": nse(y_b, hf_b),
                "hf_only_b_kge": kge(y_b, hf_b),
                "lf_only_b_nse": nse(y_b, lf_b),
                "lf_only_b_kge": kge(y_b, lf_b),
            })
    return rows


def aggregate(rows, by_delta):
    """Compute per-delta mean and std of test metrics."""
    out = {}
    for delta_key in {r["delta"] for r in rows}:
        sub = [r for r in rows if r["delta"] == delta_key]
        nses = [r.get("test_nse", r.get("test_b_nse")) for r in sub]
        kges = [r.get("test_kge", r.get("test_b_kge")) for r in sub]
        hfs = [r.get("hf_usage", r.get("test_b_hf_usage")) for r in sub]
        out[delta_key] = {
            "n_folds": len(sub),
            "test_nse_mean": float(np.mean(nses)),
            "test_nse_std": float(np.std(nses, ddof=1)) if len(nses) > 1 else 0.0,
            "test_kge_mean": float(np.mean(kges)),
            "test_kge_std": float(np.std(kges, ddof=1)) if len(kges) > 1 else 0.0,
            "hf_usage_mean": float(np.mean(hfs)),
            "hf_usage_std": float(np.std(hfs, ddof=1)) if len(hfs) > 1 else 0.0,
            "hf_usage_median": float(np.median(hfs)),
        }
    return out


def write_tex(loso_agg, ts_agg, in_sample, out_path):
    """Emit a LaTeX subtable for the leakage-safe sensitivity row."""
    lines = []
    lines.append("% Auto-generated by analyze_calibration_leakage.py")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("Calibration mode & \\(\\delta\\) & Test NSE & Test KGE & HF\\% (mean) & HF\\% (median) \\\\")
    lines.append("\\midrule")
    for delta_key in ["delta_star_0.005", "delta_ref_0.001"]:
        d_disp = "$\\delta^\\star = 0.005$" if delta_key == "delta_star_0.005" else "$\\delta = 0.001$"
        i = in_sample[delta_key]
        l = loso_agg[delta_key]
        t = ts_agg[delta_key]
        lines.append(
            f"In-sample (paper) & {d_disp} & "
            f"${i['test_nse_mean']:.4f} \\pm {i['test_nse_std']:.4f}$ & "
            f"${i['test_kge_mean']:.3f} \\pm {i['test_kge_std']:.3f}$ & "
            f"${i['hf_usage_mean']*100:.2f}\\%$ & ${i['hf_usage_median']*100:.2f}\\%$ \\\\")
        lines.append(
            f"LOSO (cross-seed donor) & {d_disp} & "
            f"${l['test_nse_mean']:.4f} \\pm {l['test_nse_std']:.4f}$ & "
            f"${l['test_kge_mean']:.3f} \\pm {l['test_kge_std']:.3f}$ & "
            f"${l['hf_usage_mean']*100:.2f}\\%$ & ${l['hf_usage_median']*100:.2f}\\%$ \\\\")
        lines.append(
            f"Temporal split (test-A $\\to$ test-B) & {d_disp} & "
            f"${t['test_nse_mean']:.4f} \\pm {t['test_nse_std']:.4f}$ & "
            f"${t['test_kge_mean']:.3f} \\pm {t['test_kge_std']:.3f}$ & "
            f"${t['hf_usage_mean']*100:.2f}\\%$ & ${t['hf_usage_median']*100:.2f}\\%$ \\\\")
        if delta_key == "delta_star_0.005":
            lines.append("\\midrule")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    val_sweeps = load_val_sweeps()
    test_arrays = load_test_arrays()

    loso_rows = loso_calibration(val_sweeps)
    ts_rows = temporal_split_calibration(test_arrays)
    loso_agg = aggregate(loso_rows, "delta")
    ts_agg = aggregate(ts_rows, "delta")

    # In-sample reference: tau picked from each seed's own val landscape
    in_sample_rows = []
    for seed, sweep in val_sweeps.items():
        for delta_label, delta in [("delta_star_0.005", DELTA), ("delta_ref_0.001", DELTA_REF)]:
            tau_sel = delta_tolerance_pick([(t, vn) for (t, vn, *_) in sweep], delta)
            for (t, vn, tn, tk, hu) in sweep:
                if abs(t - tau_sel) < 1e-6:
                    in_sample_rows.append({
                        "seed": seed, "delta": delta_label,
                        "tau_selected": tau_sel,
                        "test_nse": tn, "test_kge": tk, "hf_usage": hu,
                    })
                    break
    in_sample_agg = aggregate(in_sample_rows, "delta")

    out_dir = PROJECT_ROOT / "outputs/experiments/calibration_leakage"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({
        "in_sample": in_sample_agg, "loso": loso_agg, "temporal_split": ts_agg,
        "in_sample_rows": in_sample_rows, "loso_rows": loso_rows, "temporal_rows": ts_rows,
    }, open(out_dir / "summary.json", "w"), indent=2)
    write_tex(loso_agg, ts_agg, in_sample_agg, out_dir / "table.tex")

    print("=== Leakage-safe calibration sensitivity (Sacramento turbidity, TCN HF) ===")
    for delta_key in ["delta_star_0.005", "delta_ref_0.001"]:
        d_disp = "delta* = 0.005" if delta_key == "delta_star_0.005" else "delta = 0.001"
        i = in_sample_agg[delta_key]
        l = loso_agg[delta_key]
        t = ts_agg[delta_key]
        print(f"\n--- {d_disp} ---")
        print(f"  In-sample : NSE {i['test_nse_mean']:.4f} ± {i['test_nse_std']:.4f}, "
              f"KGE {i['test_kge_mean']:.3f} ± {i['test_kge_std']:.3f}, "
              f"HF% mean {i['hf_usage_mean']*100:.2f} (med {i['hf_usage_median']*100:.2f})")
        print(f"  LOSO      : NSE {l['test_nse_mean']:.4f} ± {l['test_nse_std']:.4f}, "
              f"KGE {l['test_kge_mean']:.3f} ± {l['test_kge_std']:.3f}, "
              f"HF% mean {l['hf_usage_mean']*100:.2f} (med {l['hf_usage_median']*100:.2f})")
        print(f"  Temporal  : NSE {t['test_nse_mean']:.4f} ± {t['test_nse_std']:.4f}, "
              f"KGE {t['test_kge_mean']:.3f} ± {t['test_kge_std']:.3f}, "
              f"HF% mean {t['hf_usage_mean']*100:.2f} (med {t['hf_usage_median']*100:.2f})")

    print(f"\nWrote {out_dir / 'summary.json'} and {out_dir / 'table.tex'}")


if __name__ == "__main__":
    main()
