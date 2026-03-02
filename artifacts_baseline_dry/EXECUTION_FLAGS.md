```text
============================================================
Stage-1 Dry Baseline Regression Script - Execution Flags Guide
============================================================

INPUT DATA (choose one mode)
----------------------------
--csv PATH
    Load a single CSV file (legacy / simple mode).

--data_dir PATH
    Load and concatenate all CSV files inside a directory (notebook-style workflow).

--csv_pattern PATTERN              [default: *.csv]
    Glob pattern used with --data_dir (examples: *.csv, *dry*.csv).

--csv_recursive
    Search subfolders recursively when using --data_dir.

--no_source_file_col
    Do NOT add the helper column `source_file` to track row provenance.

OUTPUT
------
--out_dir PATH                     [default: artifacts_stage1]
    Folder where posterior files, JSON summary, and plots are saved.

TRAINING
--------
--steps INT                        [default: 6000]
    Total SVI steps (interpreted by the training scheme).

--lr FLOAT                         [default: 5e-3]
    Base learning rate. In three_phase mode:
      warmup    ~ 2.0 * lr
      main_fit  ~ 1.0 * lr
      fine_tune ~ 0.4 * lr

--seed INT                         [default: 0]
    Random seed for reproducibility.

--training_scheme {single,three_phase}    [default: three_phase]
    SVI training schedule:
      * single      : one constant-lr phase
      * three_phase : warmup + main fit + fine-tuning

--quiet
    Reduce console logging.

DATA / SCHEMA FILTERS
---------------------
--force_monostatic
    Treat data as monostatic even if tx_ant/rx_ant columns exist.

--keep_only_ant INT
    Keep only one antenna ID (useful for per-antenna fits or debugging).

--require_tx_eq_rx
    In bistatic-formatted logs, keep only rows with tx_ant == rx_ant == keep_only_ant.

LIKELIHOOD (Eq. 7)
------------------
--rssi_resolution_db FLOAT         [default: 1.0]
    RSSI quantization step Δ [dB].

--replica_M INT                    [default: 1]
    Averaging factor M in sigma0 ≈ Δ/sqrt(12M).

MODEL OPTIONS
-------------
--learn_rssi_offset
    Learn per-RX additive RSSI offsets (disabled by default to stay close to Eq. (5)).

POSTERIOR / PPC SAMPLING
------------------------
--posterior_samples INT            [default: 5000]
    Number of posterior samples used for export and diagnostics.

--ppc_samples INT                  [default: 800]
    Number of posterior predictive samples used for PPC plots and metrics.

PLOTS
-----
--skip_plots
    Skip figure generation (export posterior + JSON only).

--ppc_color_by COLUMN_NAME
    Optional dataframe column used to color the observed RSSI-vs-D scatter.

DOCUMENTATION HELPER
--------------------
--write_flags_md
    Save a markdown file with this flag guide into the output directory.

EXAMPLE (single CSV)
--------------------
python baseline_regression_stage1_dry_full.py \
  --csv ./data/dry_dataset.csv \
  --out_dir ./artifacts_stage1 \
  --steps 6000 --lr 5e-3 --training_scheme three_phase \
  --replica_M 16 --ppc_samples 800

EXAMPLE (folder of CSVs, notebook-style)
----------------------------------------
python baseline_regression_stage1_dry_full.py \
  --data_dir ./data/dry_runs \
  --csv_pattern "*dry*.csv" --csv_recursive \
  --out_dir ./artifacts_stage1 \
  --steps 8000 --lr 4e-3 --training_scheme three_phase
```
