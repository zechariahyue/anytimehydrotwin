"""Reproduce EVERY USGS/NWIS dataset used in the paper, from public NWIS alone.

Closes Reviewer 2 comment R2.8 (JoH HYDROL81933), which asks whether a third party can
reconstruct the benchmark data directly from NWIS using the documented site numbers,
parameter codes and date ranges, "without further processing steps that are not
documented".

Before this script, the answer was honestly "no": the pull code for the Sacramento Delta
CSVs and the Pamunkey CSV was not distributed with the reproducibility package (only the
run logs and the resulting CSVs survived). This script closes that gap for all four
systems, and is the single documented entry point.

WHAT IS AND IS NOT DONE TO THE DATA
-----------------------------------
Done here (all of it):
  * Fetch NWIS instantaneous-values (`iv`) service, in 180-day chunks (service limit).
  * Drop sentinel/empty values ("", None, "-999999"); everything else NWIS returns is kept.
  * Outer-join the per-parameter series on the native timestamp and sort.
  * Attach site metadata (site_no, site_name, latitude, longitude).

NOT done here, and NOT done anywhere in the pipeline -- stated so replicators do not go
looking for a hidden cleaning step:
  * No resampling onto a regular grid, no interpolation, no gap filling.
  * No outlier removal beyond the USGS QA flags already applied upstream by NWIS.
  * No per-station renormalisation at pull time (scaling happens inside the data module,
    fit on TRAIN only).

Rows with missing values in the feature set required by a given target are dropped at
train time by `USGSExpansionDataModule` (`frame.dropna(subset=...)`), not here. Note the
consequence, which the manuscript now states explicitly: sequence windows are built over
row index after that dropna, so a window can span a wall-clock gap. The gap-length
distribution is characterised in `scripts/analyze_turbidity_missingness.py`.

Usage:
    python scripts/pull_nwis_all.py                 # all systems
    python scripts/pull_nwis_all.py --system delaware
    python scripts/pull_nwis_all.py --system sacramento --dry-run
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# Water-quality parameter codes used for every water-quality station in the paper.
WQ_PARAMS = ["00010", "00095", "00300", "00400", "63680"]
#   00010 water temperature (degC)     00095 specific conductance (uS/cm)
#   00300 dissolved oxygen (mg/L)      00400 pH (standard units)
#   63680 turbidity (FNU)
STAGE_PARAM = ["00065"]  # gage height (ft) -- tide-stage diagnostic only

WINDOW_DAYS = 180  # NWIS iv service is unhappy with much longer spans

SYSTEMS: dict[str, dict] = {
    "sacramento": {
        "out_dir": "d:/dataset/usgs_expansion",
        "params": WQ_PARAMS,
        "start": "2019-01-01", "end": "2026-03-29",
        "sites": {
            "11447650": "Sacramento_River_at_Freeport_CA_extended",
            "11455095": "Sacramento_R_DW_Ship_Channel_nr_Freeport_CA",
            "11455136": "Sacramento_R_DW_Ship_Channel_nr_Clarksburg_CA",
            "11455385": "Cache_Slough_ab_Ryer_Island_nr_Rio_Vista_CA",
        },
        "note": ("All sites requested with the SAME window. Freeport mainstem (11447650) "
                 "is a long-running primary gage whose provisional feed remained live to "
                 "the pull date and therefore returns data through 2026-03-30; the newer "
                 "DWSC/Cache Slough water-quality sensors lagged ~6 months and end "
                 "2025-10-01. The difference is in what NWIS RETURNED, not what was asked. "
                 "See scripts/run_freeport_truncation_sensitivity.py for the check that "
                 "this does not distort the multi-station comparison."),
    },
    "delaware": {
        "out_dir": "d:/dataset/delaware",
        "params": WQ_PARAMS,
        "start": "2019-01-01", "end": "2025-10-01",
        "sites": {
            "01463500": "Delaware_R_at_Trenton_NJ",
            "01477050": "Delaware_R_at_Chester_PA",
            "01482800": "Delaware_R_at_Reedy_Point_DE",
        },
        "note": "Trenton (01463500) is the 1-h pH regime that replicates the headline pattern.",
    },
    "pamunkey": {
        "out_dir": "d:/dataset/pamunkey_tidal",
        "params": WQ_PARAMS,
        "start": "2019-01-01", "end": "2026-01-01",
        "sites": {"01673000": "Pamunkey_R_Hanover_VA"},
        "note": "Chesapeake tributary; a safety-deferral system (router defers to lag-1).",
    },
    "tide_stage": {
        "out_dir": "d:/dataset/usgs_expansion",
        "params": STAGE_PARAM,
        "start": "2019-01-01", "end": "2026-03-30",
        "sites": {
            "11455095": "Sacramento_R_DW_Ship_Channel_nr_Freeport_CA_stage",
            "11455385": "Cache_Slough_ab_Ryer_Island_nr_Rio_Vista_CA_stage",
        },
        "note": ("Clarksburg (11455136) is deliberately absent: NWIS carries NO continuous "
                 "gage-height series for it at any time (its only 00065 record is a single "
                 "discrete field measurement on 2018-07-11, predating the study period). "
                 "That is why the tide-stage proxy is validated indirectly. Verified against "
                 "the NWIS site-series catalog -- see "
                 "outputs/experiments/nwis_inventory/clarksburg_gage_height_check.json."),
    },
}


def fetch_window(site: str, params: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    url = ("https://waterservices.usgs.gov/nwis/iv/"
           f"?format=json&sites={site}&parameterCd={','.join(params)}"
           f"&startDT={start}&endDT={end}&siteStatus=all")
    req = urllib.request.Request(url, headers={"User-Agent": "anytime-hydrotwin/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        js = json.loads(r.read().decode())
    series: dict[str, list[pd.DataFrame]] = {}
    meta: dict = {}
    for ts in js.get("value", {}).get("timeSeries", []):
        code = ts["variable"]["variableCode"][0]["value"]
        if code not in params:
            continue
        si = ts["sourceInfo"]
        gl = si.get("geoLocation", {}).get("geogLocation", {})
        meta = {"site_name_nwis": si.get("siteName"),
                "latitude": gl.get("latitude"), "longitude": gl.get("longitude")}
        rows = [{"datetime": v["dateTime"], code: float(v["value"])}
                for v in ts["values"][0]["value"]
                if v["value"] not in ("", None, "-999999")]
        if rows:
            series.setdefault(code, []).append(pd.DataFrame(rows))
    out = {c: pd.concat(f, ignore_index=True) for c, f in series.items()}
    if meta:
        out["__meta__"] = meta  # type: ignore[assignment]
    return out


def pull_site(site: str, name: str, spec: dict, dry_run: bool) -> pd.DataFrame | None:
    print(f"\n=== {site}  {name} ===")
    params, out_dir = spec["params"], Path(spec["out_dir"])
    cur, end = datetime.fromisoformat(spec["start"]), datetime.fromisoformat(spec["end"])
    by_code: dict[str, list[pd.DataFrame]] = {}
    meta: dict = {}

    while cur < end:
        ce = min(cur + timedelta(days=WINDOW_DAYS), end)
        s, e = cur.strftime("%Y-%m-%d"), ce.strftime("%Y-%m-%d")
        if dry_run:
            print(f"  [dry-run] would fetch {s}..{e}")
            cur = ce
            continue
        try:
            data = fetch_window(site, params, s, e)
            meta = data.pop("__meta__", meta) or meta  # type: ignore[arg-type]
            for code, df in data.items():
                by_code.setdefault(code, []).append(df)
            n = sum(len(d) for d in data.values())
            print(f"  {s}..{e}: {n:7d} rows  params={sorted(data)}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {s}..{e}: ERROR {exc}")
        cur = ce

    if dry_run:
        return None
    if not by_code:
        print("  NO DATA RETURNED")
        return None

    merged = None
    for code, frames in by_code.items():
        df = pd.concat(frames, ignore_index=True)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime")
        merged = df if merged is None else merged.merge(df, on="datetime", how="outer")

    merged["site_no"] = int(site)
    merged["site_name"] = meta.get("site_name_nwis", name)
    merged["latitude"] = meta.get("latitude")
    merged["longitude"] = meta.get("longitude")
    merged = merged.sort_values("datetime")

    cols = ["datetime"]
    for p in params:
        if p not in merged.columns:
            merged[p] = None   # keep the schema stable even if a param is absent at a site
        cols.append(p)
    merged = merged[cols + ["site_no", "site_name", "latitude", "longitude"]]

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{site}_{name}.csv"
    merged.to_csv(out, index=False)
    span = f"{merged['datetime'].min()} .. {merged['datetime'].max()}"
    print(f"  saved {out}  ({len(merged)} rows; {span})")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=sorted(SYSTEMS), default=None,
                    help="default: all systems")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the request plan without hitting NWIS")
    args = ap.parse_args()

    targets = [args.system] if args.system else list(SYSTEMS)
    for key in targets:
        spec = SYSTEMS[key]
        print(f"\n{'='*72}\nSYSTEM: {key}   params={spec['params']}   "
              f"window={spec['start']}..{spec['end']}\n  {spec['note']}\n{'='*72}")
        for site, name in spec["sites"].items():
            pull_site(site, name, spec, args.dry_run)
    print("\nDone.")


if __name__ == "__main__":
    main()
