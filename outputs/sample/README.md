# Sample outputs

These are the audited diagnostic-run JSONs that underlie the paper's headline tables. They are the output of running `scripts/run_router_diagnostics*.py` and `scripts/run_causal_router_*.py` against the full Sacramento Delta and Delaware datasets.

| File | Section in paper | Content |
|------|------------------|---------|
| `router_diagnostics_tcn.json` | §4.3 (Table `tab:router_diagnostics`) | Per-seed TCN HF results on Sacramento turbidity (5 seeds), oracle bound, volatility-threshold baseline |
| `router_diagnostics_lstm.json` | §4.3 (Table `tab:lstm_hf_diagnostics`) | LSTM HF replication on Sacramento turbidity — recommended deployment configuration |
| `causal_router_sacramento.json` | §4.1 (Table `tab:multitarget_results`) | Sacramento pH/DO/turbidity headline under causal pre-HF router |
| `delaware_lstm_trenton_ph_1h.json` | §4.6 (Table `tab:delaware_lstm_trenton`) | LSTM cross-system replication on Delaware Trenton 1h pH |

Each file contains per-seed sweep results, the validation-only δ★ selection, and the final aggregated metrics. See the corresponding `scripts/*.py` for the data-flow that produces them.
