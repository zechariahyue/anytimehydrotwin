"""Predictability structure of the eleven (system, cadence, target) regimes.

The operating envelope of this paper is usually read as a benchmarking outcome -- "the
router helps in 2 of 11 regimes". It is better read as a statement about the water: which
water-quality variables, at which sampling cadence, carry enough non-persistent dynamical
information that a nonlinear model can improve on persistence at all.

This script measures the two signal properties that decide that question, directly from the
raw NWIS series, for every regime in the envelope:

  * lag-1 autocorrelation at the regime's native cadence -- how much of the next value is
    already contained in the present one. This is exactly the information the lag-1 (LF)
    baseline exploits, so it is the right quantity: it is computed in row order on the
    dropna'd series, the same ordering from which the LF baseline is formed.
  * coefficient of variation (sd / mean) -- how much dynamic range there is to predict.

Together these explain the envelope physically rather than empirically: buffered, diurnally
smooth variables (pH, DO) are persistence-dominated; episodic, event-driven suspended
sediment (turbidity) is not.

Output: outputs/experiments/predictability_map/predictability_map.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "experiments" / "predictability_map"

PARAM = {"ph": "00400", "dissolved_oxygen": "00300", "turbidity": "63680"}

# The eleven regimes of the operating envelope.
REGIMES = [
    # (system, cadence, target, [csv paths])
    ("Sacramento Delta", "15-min", "ph", [
        "d:/Water_research/dataset/usgs_expansion/11455095_Sacramento_R_DW_Ship_Channel_nr_Freeport_CA.csv",
        "d:/Water_research/dataset/usgs_expansion/11455136_Sacramento_R_DW_Ship_Channel_nr_Clarksburg_CA.csv",
        "d:/Water_research/dataset/usgs_expansion/11455385_Cache_Slough_ab_Ryer_Island_nr_Rio_Vista_CA.csv",
    ]),
    ("Sacramento Delta", "15-min", "dissolved_oxygen", [
        "d:/Water_research/dataset/usgs_expansion/11455095_Sacramento_R_DW_Ship_Channel_nr_Freeport_CA.csv",
        "d:/Water_research/dataset/usgs_expansion/11455136_Sacramento_R_DW_Ship_Channel_nr_Clarksburg_CA.csv",
        "d:/Water_research/dataset/usgs_expansion/11455385_Cache_Slough_ab_Ryer_Island_nr_Rio_Vista_CA.csv",
    ]),
    ("Sacramento Delta", "15-min", "turbidity", [
        "d:/Water_research/dataset/usgs_expansion/11455095_Sacramento_R_DW_Ship_Channel_nr_Freeport_CA.csv",
        "d:/Water_research/dataset/usgs_expansion/11455136_Sacramento_R_DW_Ship_Channel_nr_Clarksburg_CA.csv",
        "d:/Water_research/dataset/usgs_expansion/11455385_Cache_Slough_ab_Ryer_Island_nr_Rio_Vista_CA.csv",
    ]),
    ("Delaware (Trenton)", "1-h", "ph",
     ["d:/dataset/delaware/01463500_Delaware_R_at_Trenton_NJ.csv"]),
    ("Delaware (Trenton)", "1-h", "dissolved_oxygen",
     ["d:/dataset/delaware/01463500_Delaware_R_at_Trenton_NJ.csv"]),
    ("Delaware (Trenton)", "1-h", "turbidity",
     ["d:/dataset/delaware/01463500_Delaware_R_at_Trenton_NJ.csv"]),
    ("Delaware (Chester+Reedy)", "15-min", "ph", [
        "d:/dataset/delaware/01477050_Delaware_R_at_Chester_PA.csv",
        "d:/dataset/delaware/01482800_Delaware_R_at_Reedy_Point_DE.csv",
    ]),
    ("Delaware (Chester+Reedy)", "15-min", "dissolved_oxygen", [
        "d:/dataset/delaware/01477050_Delaware_R_at_Chester_PA.csv",
        "d:/dataset/delaware/01482800_Delaware_R_at_Reedy_Point_DE.csv",
    ]),
    ("Pamunkey (Hanover)", "15-min", "ph",
     ["d:/dataset/pamunkey_tidal/01673000_Pamunkey_R_Hanover_VA.csv"]),
    ("Pamunkey (Hanover)", "15-min", "dissolved_oxygen",
     ["d:/dataset/pamunkey_tidal/01673000_Pamunkey_R_Hanover_VA.csv"]),
    ("Pamunkey (Hanover)", "15-min", "turbidity",
     ["d:/dataset/pamunkey_tidal/01673000_Pamunkey_R_Hanover_VA.csv"]),
]


def stats_for(paths: list[str], target: str) -> dict | None:
    code = PARAM[target]
    acs, cvs, ns = [], [], 0
    for p in paths:
        f = Path(p)
        if not f.exists():
            continue
        df = pd.read_csv(f, usecols=lambda c: c in ("datetime", code))
        if code not in df.columns:
            continue
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        s = df.sort_values("datetime")[code].dropna().to_numpy(dtype=float)
        if len(s) < 100:
            continue
        # lag-1 autocorrelation in row order -- the same ordering the LF baseline uses.
        ac = float(np.corrcoef(s[1:], s[:-1])[0, 1])
        cv = float(np.std(s) / abs(np.mean(s))) if np.mean(s) != 0 else float("nan")
        acs.append(ac)
        cvs.append(cv)
        ns += len(s)
    if not acs:
        return None
    return {"lag1_autocorr": float(np.mean(acs)), "cv": float(np.mean(cvs)), "n": ns,
            "n_stations": len(acs)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for system, cadence, target, paths in REGIMES:
        st = stats_for(paths, target)
        if st is None:
            print(f"  !! no data: {system} / {cadence} / {target}")
            continue
        rows.append({"system": system, "cadence": cadence, "target": target, **st})

    df = pd.DataFrame(rows)
    doc = {
        "purpose": ("Physical explanation of the operating envelope: which water-quality "
                    "variables carry non-persistent dynamical information at nowcast cadence."),
        "definitions": {
            "lag1_autocorr": ("Pearson corr(y_t, y_{t-1}) in row order on the dropna'd series "
                              "-- exactly the information the lag-1 baseline exploits."),
            "cv": "sd/|mean| of the target series (dynamic range available to predict).",
        },
        "regimes": rows,
    }
    (OUT_DIR / "predictability_map.json").write_text(json.dumps(doc, indent=2))

    print(f"{'System':26s} {'Cadence':8s} {'Target':18s} {'lag-1 AC':>9s} {'CV':>7s} {'n':>9s}")
    print("-" * 84)
    for r in rows:
        print(f"{r['system']:26s} {r['cadence']:8s} {r['target']:18s} "
              f"{r['lag1_autocorr']:9.4f} {r['cv']:7.3f} {r['n']:9d}")
    print()
    print("Grouped by target (mean across systems):")
    print(df.groupby("target")[["lag1_autocorr", "cv"]].mean().round(4).to_string())
    print(f"\nwrote {OUT_DIR / 'predictability_map.json'}")


if __name__ == "__main__":
    main()
