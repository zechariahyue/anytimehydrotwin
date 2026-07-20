"""Quantify the row-index windowing behaviour (finding F6).

`features/sequence_builders.py::build_sequences` slides a lookback window over ROW INDEX,
after `USGSExpansionDataModule._load_station_frame` has dropped rows with missing values in
the required feature set. Consecutive rows are therefore not guaranteed to be consecutive in
wall-clock time, so a window can span a data gap and be presented to the model as if it were
contiguous.

Two things this is NOT (both verified in code):
  * It is not cross-station contamination -- sequences are built per station
    (`_frame_to_dataset` groups by station_index).
  * It is not train/test leakage -- splits are assigned per station BEFORE sequences are
    built, so a test window is composed only of test rows. Ordering is preserved and the
    window still ends strictly before the prediction target.

What it IS: some fraction of windows are not physically contiguous in time. This script
measures (a) how large that fraction is, and (b) whether it actually changes the reported
skill, by re-scoring the committed nested-split LSTM predictions on contiguous windows only.

Output: outputs/experiments/window_contiguity/window_contiguity.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from anytimehydrotwin.data.usgs_expansion_dataset import USGSExpansionDataModule
from anytimehydrotwin.evaluation.metrics import kge, nse
from anytimehydrotwin.utils.config import load_yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "window_contiguity"
NESTED = PROJECT_ROOT / "outputs" / "experiments" / "router_diagnostics_lstm_nested"
SEEDS = [42, 123, 456, 789, 1024]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml("d:/Water_research/configs/data/usgs_expansion_turbidity.yaml")
    lookback = cfg["lookback"]

    dm = USGSExpansionDataModule(
        dataset_path=cfg["dataset_path"], station_files=cfg["station_files"],
        feature_columns=cfg["feature_columns"], target_column=cfg["target_column"],
        lookback=lookback,
    )
    test_frame = dm.load_frames().test_frame

    # Per station, flag each window (identified by its prediction timestamp) as contiguous
    # or not, and record the largest internal step.
    rows = []
    per_station = {}
    for station, g in test_frame.groupby("station_file"):
        g = g.sort_values("datetime").reset_index(drop=True)
        t = g["datetime"].to_numpy()
        steps = np.diff(t).astype("timedelta64[s]").astype(float)  # seconds between rows
        cadence = float(np.median(steps)) if len(steps) else np.nan
        n_win = 0
        n_clean = 0
        for end in range(lookback, len(g)):
            win_steps = steps[end - lookback:end - 1]  # steps strictly inside the window
            max_step = float(win_steps.max()) if len(win_steps) else 0.0
            clean = max_step <= cadence * 1.5
            rows.append({"station_file": station, "datetime": t[end],
                         "max_step_s": max_step, "contiguous": clean})
            n_win += 1
            n_clean += int(clean)
        per_station[station] = {
            "median_cadence_s": cadence, "n_windows": n_win,
            "n_contiguous": n_clean,
            "pct_contiguous": 100.0 * n_clean / n_win if n_win else float("nan"),
        }

    flags = pd.DataFrame(rows)
    flags["datetime"] = pd.to_datetime(flags["datetime"], utc=True)

    overall_pct = 100.0 * flags["contiguous"].mean()
    gaps = flags.loc[~flags["contiguous"], "max_step_s"] / 3600.0  # hours
    gap_summary = {
        "n_windows_total": int(len(flags)),
        "n_windows_with_a_gap": int((~flags["contiguous"]).sum()),
        "pct_windows_contiguous": overall_pct,
        "gap_hours_median": float(gaps.median()) if len(gaps) else None,
        "gap_hours_p90": float(gaps.quantile(0.90)) if len(gaps) else None,
        "gap_hours_max": float(gaps.max()) if len(gaps) else None,
    }

    # Does it change the answer? Re-score the committed nested-split LSTM predictions,
    # restricted to windows that ARE contiguous, and compare to the published figures.
    per_seed = []
    for s in SEEDS:
        z = np.load(NESTED / f"seed_{s}.npz", allow_pickle=True)
        d = pd.DataFrame({
            "datetime": pd.to_datetime(z["datetime"].astype(str), utc=True),
            "station_file": z["station"].astype(str),
            "y": z["y_true"].astype(float), "hf": z["hf_pred"].astype(float),
            "lf": z["lf_pred"].astype(float), "score": z["score"].astype(float),
        })
        m = d.merge(flags, on=["station_file", "datetime"], how="inner")
        # Reconstruct the deployed routing decision at the seed's selected tau.
        summary = json.loads((NESTED / "diagnostics_summary.json").read_text())
        tau = next(r["pick"]["tau"] for r in summary["seeds"] if r["seed"] == s)
        for label, sub in (("all_windows", m), ("contiguous_only", m[m["contiguous"]])):
            ch = (sub["score"].to_numpy() >= tau).astype(float)
            routed = ch * sub["hf"].to_numpy() + (1 - ch) * sub["lf"].to_numpy()
            y = sub["y"].to_numpy()
            per_seed.append({
                "seed": s, "subset": label, "n": int(len(sub)),
                "router_nse": float(nse(y, routed)), "router_kge": float(kge(y, routed)),
                "hf_only_nse": float(nse(y, sub["hf"].to_numpy())),
                "hf_only_kge": float(kge(y, sub["hf"].to_numpy())),
                "hf_usage": float(ch.mean()),
            })

    df = pd.DataFrame(per_seed)
    agg = df.groupby("subset").agg(["mean", "std"]).round(6)

    doc = {
        "purpose": "Finding F6: quantify row-index windowing across data gaps (Sacramento turbidity).",
        "verified_non_issues": [
            "Sequences are built per station; windows never bridge two stations.",
            "Splits are assigned per station before sequence building; a test window "
            "contains only test rows. No train/test leakage.",
            "Window still ends strictly before the prediction target; causality holds.",
        ],
        "lookback": lookback,
        "nominal_window_span_hours": None,
        "per_station": per_station,
        "gap_summary": gap_summary,
        "rescoring_nested_lstm": df.to_dict(orient="records"),
    }
    cad = np.median([v["median_cadence_s"] for v in per_station.values()])
    doc["nominal_window_span_hours"] = float(cad * (lookback - 1) / 3600.0)
    (OUT_DIR / "window_contiguity.json").write_text(json.dumps(doc, indent=2, default=str))

    print(f"lookback = {lookback} rows; nominal contiguous span = "
          f"{doc['nominal_window_span_hours']:.1f} h\n")
    print("Per station (TEST split):")
    for st, v in per_station.items():
        print(f"  {st[:44]:44s} cadence={v['median_cadence_s']/60:5.1f} min  "
              f"windows={v['n_windows']:6d}  contiguous={v['pct_contiguous']:5.1f}%")
    print(f"\nOverall: {gap_summary['pct_windows_contiguous']:.2f}% of test windows are "
          f"fully contiguous")
    print(f"  windows containing >=1 gap: {gap_summary['n_windows_with_a_gap']} / "
          f"{gap_summary['n_windows_total']}")
    if gap_summary["gap_hours_median"] is not None:
        print(f"  gap size among those: median {gap_summary['gap_hours_median']:.2f} h, "
              f"p90 {gap_summary['gap_hours_p90']:.2f} h, max {gap_summary['gap_hours_max']:.1f} h")

    print("\nDoes it change the reported skill? (nested-split LSTM, 5 seeds)")
    print(agg[[("router_nse", "mean"), ("router_kge", "mean"),
               ("hf_only_nse", "mean"), ("hf_only_kge", "mean"),
               ("hf_usage", "mean"), ("n", "mean")]].to_string())
    print(f"\nwrote {OUT_DIR / 'window_contiguity.json'}")


if __name__ == "__main__":
    main()
