```text
Stage-2 Direct Delta-Alpha Estimation Script - Flags Guide
=========================================================
Required:
  --stage1_posterior PATH
  and one wet-data mode: --csv PATH  OR  --data_dir PATH

Key Differences from VWC-based Stage-2:
  - Estimates delta_alpha DIRECTLY from RSSI measurements
  - NO k, p parameters (no VWC->delta_alpha modeling)
  - Each measurement gets its own delta_alpha estimate

Data import:
  --csv PATH
  --data_dir PATH
  --csv_pattern PATTERN [default: *.csv]
  --csv_recursive
  --no_source_file_col

Output/docs:
  --out_dir PATH [default: artifacts_stage2_direct]
  --write_flags_md

Training:
  --steps INT [default: 6000]
  --lr FLOAT [default: 5e-3]
  --training_scheme {single,three_phase} [default: three_phase]
  --seed INT [default: 0]
  --quiet

MCMC Comparison:
  --skip_mcmc
  --mcmc_samples INT [default: 2000]
  --mcmc_warmup INT [default: 1000]
  --mcmc_chains INT [default: 2]
  --mcmc_tree_depth INT [default: 10]

Filters/schema:
  --force_monostatic
  --keep_only_ant INT
  --require_tx_eq_rx

Likelihood/noise:
  --rssi_resolution_db FLOAT [default: 1.0]
  --replica_M INT [default: 1]

Model:
  --learn_rssi_offset

Sampling/plots:
  --posterior_samples INT [default: 5000]
  --ppc_samples INT [default: 800]
  --skip_plots
  --ppc_color_by COLUMN

Example:
  python full_regression_new.py \
    --stage1_posterior ./artifacts_stage1/posterior_stage1_dry.pt \
    --data_dir ./data/wet_runs --csv_pattern "*wet*.csv" --csv_recursive \
    --out_dir ./artifacts_stage2_direct --steps 8000 --lr 5e-3 \
    --replica_M 16 --ppc_samples 1000 --mcmc_samples 3000
```
