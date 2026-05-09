"""AE1: Causal router on Pamunkey River at Hanover VA — third tidal system.

USGS 01673000 is a tidal tributary of the York River / Chesapeake Bay
watershed. 15-min pH, DO, turbidity, conductance, and temperature, full
2019-2026 coverage.

Uses the same pipeline and threshold rule as Sacramento; no per-system
hyperparameter tuning.

Output: outputs/experiments/causal_router/causal_router_pamunkey.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_causal_router_all_targets import run_target  # type: ignore

from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir


def main() -> None:
    cfgs = Path("d:/Water_research/configs")
    model_cfg = load_yaml(str(cfgs / "model/high_fidelity_tcn.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    combos = [
        ("turbidity",        "data/pamunkey_turbidity.yaml", "Turbidity (FNU) - Pamunkey/Hanover"),
        ("dissolved_oxygen", "data/pamunkey_do.yaml",        "DO (mg/L) - Pamunkey/Hanover"),
        ("ph",               "data/pamunkey_ph.yaml",        "pH - Pamunkey/Hanover"),
    ]

    out = {}
    for tkey, yaml_name, label in combos:
        cfg = load_yaml(str(cfgs / yaml_name))
        out[tkey] = run_target(label, cfg, model_cfg, device)

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/causal_router")))
    (out_dir / "causal_router_pamunkey.json").write_text(
        json.dumps(out, indent=2, default=str)
    )

    print("\n===== CAUSAL ROUTER - PAMUNKEY / HANOVER (CHESAPEAKE) =====")
    for t, r in out.items():
        hf = r["hf_only"]["nse"]
        lag = r["lag1"]["nse"]
        rule = r["rules"]["one_se_0p001"]["aggregate"]
        print(f"  {t:<18} HF_NSE={hf['mean']:.4f} lag1_NSE={lag['mean']:.4f} "
              f"router_NSE={rule['test_nse_mean']:.4f} KGE={rule['test_kge_mean']:.3f} "
              f"HF%={rule['hf_usage_mean']*100:5.2f}% (med {rule['hf_usage_median']*100:.2f}%)")


if __name__ == "__main__":
    main()
