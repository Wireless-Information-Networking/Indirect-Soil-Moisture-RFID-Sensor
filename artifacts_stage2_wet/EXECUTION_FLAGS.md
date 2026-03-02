```text\nStage-2 Wet Calibration Script (Sequential Bayes) - Flags Guide
============================================================
Required:
  --stage1_posterior PATH
  and one wet-data mode: --csv PATH  OR  --data_dir PATH

Wet labels:
  VWC label column auto-detected among: vwc, VWC, vwc_frac, vwc_gt, vwc_label, ...

Data import:
  --csv PATH
  --data_dir PATH
  --csv_pattern PATTERN [default: *.csv]
  --csv_recursive
  --no_source_file_col

Output/docs:
  --out_dir PATH [default: artifacts_stage2_wet]
  --write_flags_md

Physics:
  --phi FLOAT [default: 0.45]  (DeltaAlpha(VWC)=k*(VWC/phi)^p)

Training:
  --steps INT [default: 6000]
  --lr FLOAT [default: 5e-3]
  --training_scheme {single,three_phase} [default: three_phase]
  --seed INT [default: 0]
  --quiet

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
  python full_regression_stage2_wet_sequential.py \
    --stage1_posterior ./artifacts_stage1/posterior_stage1_dry.pt \
    --data_dir ./data/wet_runs --csv_pattern "*wet*.csv" --csv_recursive \
    --out_dir ./artifacts_stage2_wet --phi 0.45 --steps 8000 --lr 5e-3 \
    --replica_M 16 --ppc_samples 1000 --write_flags_md
```\n