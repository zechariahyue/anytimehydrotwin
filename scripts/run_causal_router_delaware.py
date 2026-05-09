"""Pre-HF causal router on the Delaware basin benchmark (by cadence).

Mirrors scripts/run_causal_router_all_targets.py but runs the five Delaware
(cadence, target) combinations instead of the three Sacramento targets.
Uses the same causal feature set and the same one-standard-error (delta=0.001)
threshold-selection rule on validation.

Runs one combo per invocation (pass ``--combo <index>``) or all of them
sequentially if no index is given. Each combo is written to its own JSON file
so a host-memory error in the 15-min combos doesn't wipe the 1-h results.

Final JSON ``causal_router_delaware.json`` is produced by re-reading all
per-combo files if they exist.

Output:
  outputs/experiments/causal_router/delaware_combo_<cadence>_<target>.json
  outputs/experiments/causal_router/causal_router_delaware.json
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_causal_router_all_targets import run_target  # type: ignore

from anytimehydrotwin.utils.config import load_yaml
from anytimehydrotwin.utils.io import ensure_dir

import torch


COMBOS = [
    # (cadence, target_key, yaml_name, display)
    ("1h",  "turbidity",        "data/delaware_turbidity.yaml", "Turbidity (FNU) - Trenton 1h"),
    ("1h",  "dissolved_oxygen", "data/delaware_do_1h.yaml",     "DO (mg/L) - Trenton 1h"),
    ("1h",  "ph",               "data/delaware_ph_1h.yaml",     "pH - Trenton 1h"),
    ("15min","dissolved_oxygen","data/delaware_do_15min.yaml",  "DO (mg/L) - Chester+Reedy 15min"),
    ("15min","ph",              "data/delaware_ph_15min.yaml",  "pH - Chester+Reedy 15min"),
]


def _combo_path(out_dir: Path, cadence: str, tkey: str) -> Path:
    return out_dir / f"delaware_combo_{cadence}_{tkey}.json"


def run_one(index: int, out_dir: Path, device: torch.device, model_cfg: dict) -> None:
    cadence, tkey, yaml_name, label = COMBOS[index]
    combo_file = _combo_path(out_dir, cadence, tkey)
    if combo_file.exists():
        print(f"[skip] {label} — {combo_file.name} already present")
        return
    cfg = load_yaml(str(Path("d:/Water_research/configs") / yaml_name))
    result = run_target(label, cfg, model_cfg, device)
    combo_file.write_text(json.dumps({"cadence": cadence, "target": tkey, "label": label, "result": result}, indent=2, default=str))
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[saved] {combo_file.name}")


def consolidate(out_dir: Path) -> None:
    out = {"by_cadence": {"1h": {}, "15min": {}}}
    for cadence, tkey, _, _ in COMBOS:
        cf = _combo_path(out_dir, cadence, tkey)
        if not cf.exists():
            continue
        payload = json.loads(cf.read_text())
        out["by_cadence"][cadence][tkey] = payload["result"]
    (out_dir / "causal_router_delaware.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n===== CAUSAL ROUTER - DELAWARE BY CADENCE =====")
    for cad in ["1h", "15min"]:
        for tkey, r in out["by_cadence"][cad].items():
            hf = r["hf_only"]["nse"]; lag = r["lag1"]["nse"]
            one_se = r["rules"]["one_se_0p001"]["aggregate"]
            print(f"  [{cad}] {tkey:<18} HF_NSE={hf['mean']:.4f}  lag1_NSE={lag['mean']:.4f}  "
                  f"router_NSE={one_se['test_nse_mean']:.4f} KGE={one_se['test_kge_mean']:.3f}  "
                  f"HF%={one_se['hf_usage_mean']*100:5.2f}%  (med {one_se['hf_usage_median']*100:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--combo", type=int, default=None, help="0..4 to run a single combo")
    parser.add_argument("--consolidate-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(ensure_dir(str(PROJECT_ROOT / "outputs/experiments/causal_router")))

    if args.consolidate_only:
        consolidate(out_dir)
        return

    model_cfg = load_yaml("d:/Water_research/configs/model/high_fidelity_tcn.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.combo is not None:
        run_one(args.combo, out_dir, device, model_cfg)
    else:
        for i in range(len(COMBOS)):
            run_one(i, out_dir, device, model_cfg)

    consolidate(out_dir)


if __name__ == "__main__":
    main()
