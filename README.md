# AnytimeHydroTwin — Reproducibility Repository

Reference implementation and reproduction scripts for:

> **AnytimeHydroTwin: A Deployment-Valid Inference-Orchestration Layer for AI-Driven Hydrological Digital Twins**
> Yue Zhu (Georgia Tech) and Qingyang Liu (Northeastern). *Journal of Hydrology* SI "AI-driven digital twins for hydrological systems," HYDROL81933, 2026.

This repo contains the experiment code, configs, a small data sample, and the audited per-seed output JSONs that underlie the paper's headline numbers. It does **not** contain the full USGS NWIS dataset (publicly downloadable; see "Data" below) or the manuscript itself.

## Revision artifacts (HYDROL81933, major-revision round)

Scripts and committed artifacts added for the revision, keyed to the reviewer comment each addresses:

| Reviewer point | Script | Artifact |
|---|---|---|
| R1.2 end-to-end compute accounting | `scripts/run_compute_accounting.py` | `outputs/experiments/compute_accounting/compute_accounting.json` |
| R1.3 Transformer HF backbone (nested split, 5 seeds x 2 regimes) | `scripts/run_router_diagnostics_backbone_nested.py`, `src/anytimehydrotwin/models/transformer_hf.py` | `outputs/experiments/backbone_robustness_summary.json`, `outputs/experiments/router_diagnostics_nested_transformer_*/` |
| R2.5 Freeport truncation sensitivity | `scripts/run_freeport_truncation_sensitivity.py` | `outputs/experiments/freeport_truncation/freeport_truncation.json` |
| R2.4 Clarksburg gage-height check | (NWIS site-catalog query) | `outputs/experiments/nwis_inventory/` (JSON + raw `.rdb`) |
| R2.8 NWIS pull reproducibility (all systems) | `scripts/pull_nwis_all.py` | (verified: re-pull reproduces the committed CSVs exactly) |
| Predictability map (Table 6) | `scripts/analyze_predictability_map.py` | `outputs/experiments/predictability_map/predictability_map.json` |
| Window-contiguity disclosure | `scripts/analyze_window_contiguity.py` | `outputs/experiments/window_contiguity/window_contiguity.json` |
| CAMELS 53-basin subset (R2.8b) | `scripts/run_camels_expanded.py` | `outputs/experiments/camels_expanded/camels_53_basin_manifest.json` |

The per-seed `.npz` prediction arrays for the nested-split LSTM and Transformer runs are committed alongside their `diagnostics_summary.json` under `outputs/experiments/router_diagnostics_nested_*` and `router_diagnostics_lstm_nested*`.

## What is AnytimeHydroTwin?

A **deployment-valid pre-HF causal gate** for compute-adaptive water-quality nowcasting. At each timestep, a small decision rule (a learned MLP, a 1-parameter rolling-std rule, or a hand-tuned threshold) decides whether to invoke a high-fidelity (HF) neural model based **only on features observable at $t-1$**, so a "skip HF" decision is a real compute saving rather than a post-hoc blend ratio. Headline result: on Sacramento turbidity under a 2-layer LSTM HF the procedure delivers practical NSE parity with HF-only and a $\Delta\mathrm{KGE} = +0.025$ improvement at $1.40\%$ HF invocation across 5 seeds.

## Layout

```
anytimehydrotwin-repro/
├── README.md                     this file
├── LICENSE                       MIT
├── CITATION.cff                  GitHub citation widget
├── pyproject.toml                Python package metadata
├── requirements.txt              pinned runtime deps
├── .gitignore
├── src/anytimehydrotwin/         core package (data loaders, models, training, evaluation)
├── scripts/                      experiment scripts that produce paper results
│   ├── run_causal_router_all_targets.py     Sacramento pH/DO/turbidity headline
│   ├── run_causal_router_delaware.py        Delaware basin replication (5 combos)
│   ├── run_causal_router_delaware_lstm.py   LSTM cross-system on Trenton 1h pH
│   ├── run_causal_router_pamunkey.py        Chesapeake-tributary replication
│   ├── run_router_diagnostics.py            TCN audited diagnostic run
│   ├── run_router_diagnostics_lstm.py       LSTM audited diagnostic run
│   ├── run_ar_baseline.py                   AR(1)/AR(2)/AR(4) classical baselines
│   ├── compute_kge_decomposition.py         KGE r/α/β decomposition
│   ├── recompute_delta_sensitivity.py       δ-tolerance rule sensitivity
│   ├── compute_epsilon_sensitivity.py       ε-invariance check for δ★ rule
│   ├── analyze_calibration_leakage.py       LOSO + temporal-split leakage check
│   ├── _quick_block_sensitivity.py          Block-bootstrap L sensitivity
│   └── measure_gate_timing.py               Wall-clock gate-vs-HF timing
├── configs/
│   ├── data/                                YAML data configs (Sacramento, Delaware)
│   └── model/                               YAML model configs (TCN HF)
├── data/sample/
│   └── cache_slough_2024-01_sample.csv      ~3000 rows (one month) of one Sacramento station
└── outputs/sample/
    ├── router_diagnostics_tcn.json          audited per-seed table (TCN HF)
    ├── router_diagnostics_lstm.json         audited per-seed table (LSTM HF)
    ├── causal_router_sacramento.json        Sacramento pH/DO/turbidity results
    └── delaware_lstm_trenton_ph_1h.json     LSTM Trenton 1h pH replication
```

## Install

```bash
# clone, then:
pip install -e .
# or pin to the lockfile:
pip install -r requirements.txt
```

GPU is recommended (RTX 5090 was used for the paper's wall-clock numbers; any CUDA-capable GPU with ≥4 GB will work).

## Data

The full datasets are not redistributed here. Public sources:

- **Sacramento Delta** (4 USGS stations, 15-min): pull via `scripts/pull_*.py` or directly from USGS NWIS (parameter codes 00010, 00095, 00300, 00400, 63680). Site IDs: 11447650, 11455095, 11455136, 11455385.
- **Delaware basin** (3 USGS stations, hourly + 15-min): site IDs 01463500 (Trenton, hourly), 01477050 (Chester, 15-min), 01482800 (Reedy Point, 15-min).
- **Pamunkey River**: USGS site 01673000.
- **CAMELS** (53 basins, ancillary): standard CAMELS-US data layout.

The `data/sample/` folder contains a 1-month snippet from Cache Slough (USGS 11455385) so you can smoke-test the pipeline without downloading the full dataset.

## Reproducing the headline

After installing dependencies and pulling the full Sacramento Delta data:

```bash
# Sacramento turbidity headline — TCN HF, audited diagnostic run, 5 seeds
python scripts/run_router_diagnostics.py
# Recommended deployment configuration — LSTM HF, same target
python scripts/run_router_diagnostics_lstm.py
# Multi-target across pH/DO/turbidity
python scripts/run_causal_router_all_targets.py
# Cross-system Delaware basin
python scripts/run_causal_router_delaware.py
# LSTM cross-system Trenton 1h pH (closes the LSTM-cross-system reviewer item)
python scripts/run_causal_router_delaware_lstm.py
```

Outputs land in `outputs/experiments/<run_name>/seed_*.npz` and `<run_name>/diagnostics_summary.json`. Compare against the bundled samples in `outputs/sample/`.

## Reproducing the inferential protocol

```bash
# Block bootstrap on the saved per-timestep arrays (no re-training)
python scripts/_quick_block_sensitivity.py
# δ-sensitivity table from the audited sweep
python scripts/recompute_delta_sensitivity.py
# ε-invariance check for the validation-only δ★ rule
python scripts/compute_epsilon_sensitivity.py
# Leakage-safe calibration (LOSO + temporal test-half)
python scripts/analyze_calibration_leakage.py
```

## Citation

If this code or these results are useful to you, please cite the paper (BibTeX entry to be added once a venue assigns DOI).

## License

MIT (see `LICENSE`).
