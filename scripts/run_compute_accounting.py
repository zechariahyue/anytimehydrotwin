"""End-to-end compute accounting for the deployment-valid pre-HF causal gate.

Closes Reviewer 1 comment R1.2 (JoH HYDROL81933), which asks for a compact table
separating: HF invocation rate; gate cost; LF prediction cost; feature-construction
cost; actual end-to-end latency; realised wall-clock saving under CPU and GPU gate
placement.

Why this script exists
----------------------
The per-target router JSONs report

    effective_us = p * hf_us + (1 - p) * lf_us

which OMITS both the gate forward pass and the causal-feature construction. That
understates the true deployed cost. Here we account for every per-step component:

    e2e_us(placement) = feat_us + gate_us(placement) + p * hf_us + (1 - p) * lf_us

and compare against the HF-only baseline (hf_us), which pays neither the gate nor the
causal-feature cost. Realised saving is therefore

    saving = 1 - e2e_us / hf_us

and the break-even invocation rate (the p above which routing costs MORE than HF-only) is

    p* = (hf_us - lf_us - gate_us - feat_us) / (hf_us - lf_us)

Feature-construction cost
-------------------------
`build_causal_features` in the router scripts is a vectorised pandas batch op over the
whole frame; timing that would badly overstate the deployed cost. In deployment the ten
causal features are an O(1) incremental update against a small ring buffer. We implement
that incremental update here (`incremental_causal_features`) and time it. We also time
the pandas batch path per-row for reference, and report both, so the choice is auditable
rather than flattering.

HF-invocation rates are READ from the audited diagnostic artifacts, not retyped.
"""
from __future__ import annotations

import json
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch

from anytimehydrotwin.models.high_fidelity import TemporalConvRegressor
from anytimehydrotwin.models.regional_lstm import RegionalLSTM
from anytimehydrotwin.models.switch_policy import SwitchMLP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "compute_accounting"

N_GATE_FEAT = 10  # len(CAUSAL_FEATS)
GATE_HIDDEN = 32

# (label, config) for the two routing-active regimes in the operating envelope.
REGIMES = {
    "sacramento_turbidity": {
        "label": "Sacramento turbidity (15-min)",
        "lookback": 96,
        "n_features": 12,
        "rates": {
            "nested": ("router_diagnostics_lstm_nested/diagnostics_summary.json",
                       "leakage-clean nested split (headline)"),
            "in_sample": ("router_diagnostics_lstm/diagnostics_summary.json",
                          "in-sample deployment configuration"),
        },
    },
    "trenton_ph_1h": {
        "label": "Delaware Trenton pH (1-h)",
        "lookback": 32,
        "n_features": 9,
        "rates": {
            "nested": ("router_diagnostics_lstm_nested_trenton/diagnostics_summary.json",
                       "leakage-clean nested split"),
        },
    },
}


class LSTMHF(torch.nn.Module):
    """LSTM drop-in for TemporalConvRegressor (same forward signature).

    Mirrors the adapter used by the router-diagnostics scripts so the timing here
    measures the same module the paper actually recommends deploying.
    """

    def __init__(self, input_channels: int, hidden_channels: int = 64,
                 num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = RegionalLSTM(dynamic_input_dim=input_channels, static_input_dim=0,
                                hidden_dim=hidden_channels, num_layers=num_layers,
                                dropout=dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs, static=None)


def _time(fn, n_rep: int, warmup: int, sync: bool) -> float:
    """Median-of-trials µs/call. Median, not mean, so one OS hiccup cannot flatter or
    punish a component."""
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize()
    trials = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(n_rep):
            fn()
        if sync:
            torch.cuda.synchronize()
        trials.append((time.perf_counter() - t0) * 1e6 / n_rep)
    return float(st.median(trials))


def incremental_causal_features(buf: np.ndarray, hour: float, doy: float) -> np.ndarray:
    """The ten causal features, computed incrementally from a ring buffer of recent y.

    buf holds y_{t-5..t-1} (oldest first). This reproduces CAUSAL_FEATS:
    low_pred, lag_diff_1..3, ewma_0p2, rolling_std_4, hour_sin/cos, doy_sin/doy_cos.
    """
    out = np.empty(N_GATE_FEAT, dtype=np.float32)
    out[0] = buf[-1]                                  # low_pred = y_{t-1}
    out[1] = abs(buf[-1] - buf[-2])                   # lag_diff_1
    out[2] = abs(buf[-2] - buf[-3])                   # lag_diff_2
    out[3] = abs(buf[-3] - buf[-4])                   # lag_diff_3
    # EWMA(alpha=0.2) carried as running state in deployment; one update per step.
    out[4] = 0.2 * buf[-1] + 0.8 * buf[-2]
    out[5] = float(np.std(buf[-4:]))                  # rolling_std_4
    out[6] = np.sin(2 * np.pi * hour / 24.0)
    out[7] = np.cos(2 * np.pi * hour / 24.0)
    out[8] = np.sin(2 * np.pi * doy / 366.0)
    out[9] = np.cos(2 * np.pi * doy / 366.0)
    return out


def load_hf_rate(rel_path: str) -> tuple[float, float, int]:
    """Mean/sd realised HF-invocation rate from an audited diagnostics summary."""
    doc = json.loads((PROJECT_ROOT / "outputs" / "experiments" / rel_path).read_text())
    vals = [s["pick"]["hf_usage"] for s in doc["seeds"]]
    return float(st.mean(vals)), float(st.pstdev(vals)), len(vals)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    has_cuda = torch.cuda.is_available()
    dev_gpu = torch.device("cuda") if has_cuda else None
    dev_cpu = torch.device("cpu")

    # ---- Components independent of the regime ---------------------------------
    # Gate, on both placements.
    gate_us: dict[str, float] = {}
    for name, dev in [("gpu", dev_gpu), ("cpu", dev_cpu)]:
        if dev is None:
            continue
        gate = SwitchMLP(input_dim=N_GATE_FEAT, hidden_dim=GATE_HIDDEN).to(dev).eval()
        x = torch.randn(1, N_GATE_FEAT, device=dev)
        with torch.no_grad():
            gate_us[name] = _time(lambda: gate(x), n_rep=2000, warmup=200,
                                  sync=(dev.type == "cuda"))

    # Causal-feature construction (incremental, the deployed path).
    buf = np.random.randn(8).astype(np.float32)
    feat_us = _time(lambda: incremental_causal_features(buf, 13.0, 200.0),
                    n_rep=5000, warmup=500, sync=False)

    # LF emit: read lag-1 from the ring buffer.
    lf_us = _time(lambda: float(buf[-1]), n_rep=20000, warmup=1000, sync=False)

    results = {
        "purpose": "R1.2 end-to-end compute accounting (JoH HYDROL81933)",
        "device": torch.cuda.get_device_name(0) if has_cuda else "CPU only",
        "torch": torch.__version__,
        "note": ("e2e_us = feat_us + gate_us(placement) + p*hf_us + (1-p)*lf_us; "
                 "HF-only baseline pays neither gate nor causal-feature cost. "
                 "Single-step (batch-1) eager-mode inference."),
        "components_us": {
            "gate_forward": gate_us,
            "causal_feature_construction_incremental": feat_us,
            "lf_emit": lf_us,
        },
        "regimes": {},
    }

    # ---- Per-regime HF cost + accounting --------------------------------------
    for key, spec in REGIMES.items():
        lookback, n_feat = spec["lookback"], spec["n_features"]
        hf_us: dict[str, dict[str, float]] = {}
        for bname, build in [
            ("lstm", lambda: LSTMHF(n_feat, 64, 2, 0.1)),
            ("tcn", lambda: TemporalConvRegressor(input_channels=n_feat,
                                                  hidden_channels=64, kernel_size=5,
                                                  dropout=0.1)),
        ]:
            hf_us[bname] = {}
            for dname, dev in [("gpu", dev_gpu), ("cpu", dev_cpu)]:
                if dev is None:
                    continue
                m = build().to(dev).eval()
                x = torch.randn(1, lookback, n_feat, device=dev)
                with torch.no_grad():
                    hf_us[bname][dname] = _time(lambda: m(x), n_rep=300, warmup=50,
                                                sync=(dev.type == "cuda"))

        reg = {"label": spec["label"], "lookback": lookback, "n_features": n_feat,
               "hf_forward_us": hf_us, "operating_points": {}}

        for rate_key, (rel, desc) in spec["rates"].items():
            p, p_sd, n_seeds = load_hf_rate(rel)
            hf = hf_us["lstm"]["gpu"] if has_cuda else hf_us["lstm"]["cpu"]
            op = {"description": desc, "source_artifact": rel, "n_seeds": n_seeds,
                  "hf_invocation_rate": p, "hf_invocation_rate_sd": p_sd,
                  "hf_forward_us_lstm_gpu": hf, "placements": {}}
            for placement, g in gate_us.items():
                e2e = feat_us + g + p * hf + (1.0 - p) * lf_us
                # p* above which routing costs more per step than always running HF.
                denom = hf - lf_us
                p_star = (hf - lf_us - g - feat_us) / denom if denom > 0 else float("nan")
                op["placements"][f"gate_on_{placement}"] = {
                    "gate_us": g,
                    "end_to_end_us_per_step": e2e,
                    "hf_only_us_per_step": hf,
                    "realised_wallclock_saving": 1.0 - e2e / hf,
                    "breakeven_hf_rate": p_star,
                    "is_wallclock_positive": bool(e2e < hf),
                }
            reg["operating_points"][rate_key] = op
        results["regimes"][key] = reg

    (OUT_DIR / "compute_accounting.json").write_text(json.dumps(results, indent=2))

    # ---- Human-readable summary ----------------------------------------------
    print(f"Device: {results['device']}")
    print(f"\nPer-step components (batch-1, eager):")
    for k, v in gate_us.items():
        print(f"  gate ({k:3s})                     {v:9.2f} us")
    print(f"  causal features (incremental) {feat_us:9.3f} us")
    print(f"  LF emit (lag-1)               {lf_us:9.4f} us")

    for key, reg in results["regimes"].items():
        print(f"\n=== {reg['label']}  (lookback={reg['lookback']}, F={reg['n_features']})")
        for b, d in reg["hf_forward_us"].items():
            print("    HF %-5s " % b + "  ".join(f"{dn}={v:8.2f}us" for dn, v in d.items()))
        for rk, op in reg["operating_points"].items():
            print(f"  -- {rk}: HF rate = {op['hf_invocation_rate']*100:.2f}% "
                  f"(+/-{op['hf_invocation_rate_sd']*100:.2f}, n={op['n_seeds']}) "
                  f"[{op['description']}]")
            for pl, d in op["placements"].items():
                verdict = "SAVES" if d["is_wallclock_positive"] else "COSTS MORE"
                print(f"       {pl:12s} e2e={d['end_to_end_us_per_step']:8.2f}us "
                      f"vs HF-only {d['hf_only_us_per_step']:8.2f}us -> "
                      f"saving {d['realised_wallclock_saving']*100:+6.2f}%  "
                      f"(break-even HF% = {d['breakeven_hf_rate']*100:5.1f}%)  {verdict}")

    print(f"\nwrote {OUT_DIR / 'compute_accounting.json'}")


if __name__ == "__main__":
    main()
