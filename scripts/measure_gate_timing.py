"""Measure the SwitchMLP gate forward-pass wall-clock for the deployment
break-even analysis in the manuscript (reviewer Q4).

Reports µs/step for the 10-feature causal gate on GPU and CPU, and computes
the HF-budget break-even point below which the gate overhead exceeds the
HF compute saved.
"""
from __future__ import annotations

import time
import torch

from anytimehydrotwin.models.switch_policy import SwitchMLP

N_FEAT = 10  # CAUSAL_FEATS len
HF_US = 219.0  # HF µs/step measured on RTX 5090
LF_US = 0.02


def time_gate(device: torch.device, n_rep: int = 2000) -> float:
    gate = SwitchMLP(input_dim=N_FEAT, hidden_dim=32).to(device)
    gate.eval()
    x = torch.randn(1, N_FEAT, device=device)
    with torch.no_grad():
        for _ in range(50):
            _ = gate(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_rep):
            _ = gate(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / n_rep


def main() -> None:
    results = {}
    if torch.cuda.is_available():
        t_cu = time_gate(torch.device("cuda"))
        results["gate_gpu_us"] = t_cu
    t_cpu = time_gate(torch.device("cpu"))
    results["gate_cpu_us"] = t_cpu
    results["hf_us"] = HF_US
    results["lf_us"] = LF_US

    # Break-even: gate overhead > HF saving when (1-p)*HF_us < gate_us
    # Expected time = gate_us + p * HF_us + (1-p) * LF_us
    # vs HF-only = HF_us
    # break-even p* such that gate_us + p* * HF_us = HF_us  =>  p* = 1 - gate_us/HF_us
    for key in ["gate_gpu_us", "gate_cpu_us"]:
        if key not in results:
            continue
        p_star = 1.0 - results[key] / HF_US
        results[f"breakeven_{key}"] = p_star
        print(f"{key}: {results[key]:.2f} µs/step; break-even HF% = {p_star*100:.2f}% "
              f"(below this, gate overhead exceeds HF savings)")

    print()
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
