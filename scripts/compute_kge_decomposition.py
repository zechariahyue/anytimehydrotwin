"""KGE decomposition (r, alpha, beta) for HF-only / lag-1 / causal router on
Sacramento turbidity, per seed and pooled across seeds (reviewer MAJOR fix
Q1). Uses the per-seed npz arrays from router_diagnostics/.

KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
  r     = Pearson correlation(y, y_hat)
  alpha = std(y_hat) / std(y)       (variability ratio)
  beta  = mean(y_hat) / mean(y)     (mean bias ratio)

Writes outputs/experiments/router_diagnostics/kge_decomposition.json and .tex.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAG_DIR = PROJECT_ROOT / "outputs/experiments/router_diagnostics"
DIAG_LSTM_DIR = PROJECT_ROOT / "outputs/experiments/router_diagnostics_lstm"
SEEDS = [42, 123, 456, 789, 1024]


def kge_decomp(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    alpha = float(np.std(y_pred) / np.std(y_true))
    beta = float(np.mean(y_pred) / np.mean(y_true))
    kge = 1.0 - float(np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))
    return {"r": r, "alpha": alpha, "beta": beta, "kge": kge}


def load_seed(diag_dir: Path, seed: int, tau: float) -> dict:
    arr = np.load(diag_dir / f"seed_{seed}.npz", allow_pickle=True)
    y = arr["y_true"].astype(float)
    hf = arr["hf_pred"].astype(float)
    lf = arr["lf_pred"].astype(float)
    score = arr["score"].astype(float)
    ch = (score >= tau).astype(float)
    routed = ch * hf + (1.0 - ch) * lf
    return {
        "hf": kge_decomp(y, hf),
        "lag1": kge_decomp(y, lf),
        "router": kge_decomp(y, routed),
        "hf_usage": float(ch.mean()),
    }


def aggregate(per_seed: list[dict], key: str) -> dict:
    parts = {k: [r[key][k] for r in per_seed] for k in ["r", "alpha", "beta", "kge"]}
    return {f"{k}_mean": float(np.mean(v)) for k, v in parts.items()} | \
           {f"{k}_std": float(np.std(v, ddof=1)) for k, v in parts.items()}


def build_diag(label: str, diag_dir: Path) -> dict:
    summary = json.loads((diag_dir / "diagnostics_summary.json").read_text())
    tau_by_seed = {r["seed"]: r["router_1se"]["tau"] for r in summary["seeds"]}
    per_seed = [load_seed(diag_dir, s, tau_by_seed[s]) for s in SEEDS]
    return {
        "label": label,
        "per_seed": per_seed,
        "hf": aggregate(per_seed, "hf"),
        "lag1": aggregate(per_seed, "lag1"),
        "router": aggregate(per_seed, "router"),
    }


def main() -> None:
    out = {
        "tcn": build_diag("TCN HF", DIAG_DIR),
        "lstm": build_diag("LSTM HF", DIAG_LSTM_DIR),
    }
    (DIAG_DIR / "kge_decomposition.json").write_text(json.dumps(out, indent=2))

    # Pretty print
    print(f"{'HF type':<8} {'method':<8} {'r':>8} {'alpha':>8} {'beta':>8} {'kge':>8}")
    for tag, data in out.items():
        for m in ["hf", "lag1", "router"]:
            d = data[m]
            print(f"{tag:<8} {m:<8} {d['r_mean']:>8.4f} {d['alpha_mean']:>8.4f} "
                  f"{d['beta_mean']:>8.4f} {d['kge_mean']:>8.4f}")
        print()

    # LaTeX snippet
    lines = [
        "% KGE decomposition on Sacramento turbidity",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "HF backbone & Method & $r$ & $\\alpha$ (var.\\ bias) & $\\beta$ (mean bias) & KGE \\\\",
        "\\midrule",
    ]
    for tag, data in out.items():
        label = {"tcn": "TCN", "lstm": "LSTM"}[tag]
        for m, pretty in [("hf", "HF-only"), ("lag1", "Lag-1"), ("router", "Causal router (1-SE)")]:
            d = data[m]
            lines.append(
                f"{label if m == 'hf' else ''} & {pretty} & "
                f"{d['r_mean']:.3f} & {d['alpha_mean']:.3f} & "
                f"{d['beta_mean']:.3f} & {d['kge_mean']:.3f} \\\\"
            )
        lines.append("\\midrule" if tag == "tcn" else "")
    if lines[-1] == "":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}"]
    (DIAG_DIR / "kge_decomposition.tex").write_text("\n".join(lines))
    print("\n--- LaTeX snippet ---")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
