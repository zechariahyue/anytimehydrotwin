"""Freeport date-range truncation sensitivity.

Closes Reviewer 2 comment R2.5 (JoH HYDROL81933):

  "The Freeport mainstem series is noted as extending through 2026-03-30 while other
   stations end 2025-10-01. Please clarify the reason for this discrepancy and confirm
   it does not introduce a station-specific non-stationarity effect into the
   multi-station comparisons."

Two facts settle this, and this script establishes the second.

1. WHY the ranges differ. All six stations were requested with the SAME NWIS window
   (2019-01-01 -> 2026-03-29; see dataset/usgs_expansion/download_summary_82.json).
   Freeport mainstem (11447650) is a long-running primary streamgage whose provisional
   feed remained live to the pull date; the newer Deep Water Ship Channel / Cache Slough
   water-quality sensor stations lagged ~6 months at pull time. The difference is in what
   NWIS RETURNED, not in what we asked for.

2. WHETHER IT MATTERS. Metrics are computed PER STATION and never pooled across stations,
   so a longer Freeport record cannot contaminate another station's score. The remaining
   question is whether Freeport's own score is distorted by its extra tail. We test that
   directly here by re-scoring Freeport on the common window and on the extension alone.

No retraining: this re-scores the committed test predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from anytimehydrotwin.evaluation.metrics import kge, mae, nse, rmse

PRED = Path(r"D:\Water_research\outputs\experiments\usgs_multistation\test_predictions.csv")
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "experiments" / "freeport_truncation"
COMMON_END = pd.Timestamp("2025-10-01 06:45:00+00:00")  # last timestamp shared by the other stations
FREEPORT = "11447650_Sacramento_River_at_Freeport_CA_extended.csv"


def score(df: pd.DataFrame) -> dict:
    y, p = df["target"].to_numpy(float), df["prediction"].to_numpy(float)
    return {"n": int(len(df)), "nse": float(nse(y, p)), "kge": float(kge(y, p)),
            "rmse": float(rmse(y, p)), "mae": float(mae(y, p)),
            "start": str(df["datetime"].min()), "end": str(df["datetime"].max())}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PRED)
    df["datetime"] = pd.to_datetime(df["datetime"])

    out = {
        "purpose": "R2.5 Freeport date-range truncation sensitivity (JoH HYDROL81933)",
        "method": ("Re-score committed multi-station test predictions. No retraining. "
                   "Metrics are per-station and never pooled, so the only live question is "
                   "whether Freeport's OWN score is distorted by its 6-month extension."),
        "common_end": str(COMMON_END),
        "per_station_as_published": {},
        "freeport_windows": {},
    }

    for st, g in df.groupby("station_file"):
        out["per_station_as_published"][st] = score(g)

    fp = df[df["station_file"] == FREEPORT]
    full = fp
    trunc = fp[fp["datetime"] <= COMMON_END]
    ext = fp[fp["datetime"] > COMMON_END]

    out["freeport_windows"] = {
        "full_as_published": score(full),
        "truncated_to_common_end": score(trunc),
        "extension_only": score(ext),
    }
    d_nse = out["freeport_windows"]["truncated_to_common_end"]["nse"] - \
        out["freeport_windows"]["full_as_published"]["nse"]
    d_kge = out["freeport_windows"]["truncated_to_common_end"]["kge"] - \
        out["freeport_windows"]["full_as_published"]["kge"]
    out["delta_truncated_minus_full"] = {"nse": d_nse, "kge": d_kge}
    out["extension_share_of_freeport_test"] = len(ext) / len(full)

    (OUT_DIR / "freeport_truncation.json").write_text(json.dumps(out, indent=2))

    print("Per-station test windows (as published):")
    for st, s in out["per_station_as_published"].items():
        print(f"  {st[:46]:46s} n={s['n']:6d}  NSE={s['nse']:.4f}  KGE={s['kge']:.4f}")
    print(f"\nFreeport ({FREEPORT[:8]}) window sensitivity:")
    for k, s in out["freeport_windows"].items():
        print(f"  {k:26s} n={s['n']:6d}  NSE={s['nse']:.4f}  KGE={s['kge']:.4f}  "
              f"RMSE={s['rmse']:.4f}   [{s['start'][:10]} .. {s['end'][:10]}]")
    print(f"\n  extension is {100*out['extension_share_of_freeport_test']:.1f}% of Freeport's test rows")
    print(f"  truncating Freeport to the common window changes its "
          f"NSE by {d_nse:+.4f} and KGE by {d_kge:+.4f}")
    print(f"\nwrote {OUT_DIR / 'freeport_truncation.json'}")


if __name__ == "__main__":
    main()
