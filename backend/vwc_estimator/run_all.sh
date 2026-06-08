#!/usr/bin/env bash
# run_all.sh — Full VWC pipeline: main result + B2 sensitivity sweep
#
# Runs three sequential jobs:
#   1. Main  (prior_inflation=1.0, eval_mode=both: pooled + 4-fold LOVO, 4-chain MCMC)
#   2. B2 pi=2.0 (prior_inflation=2.0, eval_mode=pooled, reuses Stage-1 from main)
#   3. B2 pi=5.0 (prior_inflation=5.0, eval_mode=pooled, reuses Stage-1 from main)
#
# Usage (keep running after terminal closes):
#   chmod +x run_all.sh
#   nohup bash run_all.sh &
#   tail -f run_all_<timestamp>.log     # to watch progress
#
# Estimated total runtime: 5–8 h depending on hardware.
# All results are written under pipeline_results*, one directory per run.
# Final summary for each run: <out_dir>/pipeline_summary.json

set -uo pipefail

# ── working directory ──────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── output directories ─────────────────────────────────────────────────────────
MAIN_OUT="pipeline_results"
PI20_OUT="pipeline_results_pi20"
PI50_OUT="pipeline_results_pi50"
STAGE1_PT="$MAIN_OUT/regular_model/01_baseline/posterior_stage1_dry.pt"

# ── log file ───────────────────────────────────────────────────────────────────
LOG="run_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

# ── helpers ────────────────────────────────────────────────────────────────────
stamp()   { date '+%Y-%m-%d %H:%M:%S'; }
log()     { echo "[$(stamp)] $*"; }
section() {
    echo
    echo "══════════════════════════════════════════════════════════════════"
    echo "[$(stamp)] $*"
    echo "══════════════════════════════════════════════════════════════════"
}

# ── banner ─────────────────────────────────────────────────────────────────────
section "VWC pipeline — full run started"
log "Working dir : $SCRIPT_DIR"
log "Log file    : $LOG"
log "Outputs     : $MAIN_OUT  |  $PI20_OUT  |  $PI50_OUT"
log "Est. runtime: 5–8 h total  (main ≈4–6 h · B2×2 ≈1 h each)"
echo

# ── 0. clean previous results ──────────────────────────────────────────────────
section "Step 0 — removing previous results"
rm -rf "$MAIN_OUT" "$PI20_OUT" "$PI50_OUT"
log "Done."

# ── 1. main pipeline ───────────────────────────────────────────────────────────
section "Step 1 — main pipeline  (prior_inflation=1.0 · eval_mode=both · 4-chain MCMC)"
python main_pipeline.py \
    --out_dir         "$MAIN_OUT"  \
    --three_way_split              \
    --eval_mode       both         \
    --skip_differential            \
    --mcmc_chains     4            \
    --mcmc_samples    2000         \
    --mcmc_warmup     1000         \
    --prior_inflation 1.0          \
    --seed            42           \
|| { log "FATAL: main pipeline failed — aborting all runs."; exit 1; }

log "Step 1 complete."

# ── copy Stage-1 posterior for both B2 runs ────────────────────────────────────
section "Preparing B2 sensitivity runs"
if [[ ! -f "$STAGE1_PT" ]]; then
    log "FATAL: Stage-1 posterior not found at $STAGE1_PT — cannot run B2 sweep."
    exit 1
fi
mkdir -p "$PI20_OUT/regular_model/01_baseline"
mkdir -p "$PI50_OUT/regular_model/01_baseline"
cp "$STAGE1_PT" "$PI20_OUT/regular_model/01_baseline/"
cp "$STAGE1_PT" "$PI50_OUT/regular_model/01_baseline/"
log "Stage-1 posterior copied."

# ── 2. B2 — prior_inflation = 2.0 ─────────────────────────────────────────────
section "Step 2 — B2 sensitivity  (prior_inflation=2.0 · eval_mode=pooled)"
python main_pipeline.py \
    --out_dir         "$PI20_OUT"  \
    --three_way_split              \
    --eval_mode       pooled       \
    --skip_baseline                \
    --skip_differential            \
    --mcmc_chains     4            \
    --mcmc_samples    2000         \
    --mcmc_warmup     1000         \
    --prior_inflation 2.0          \
    --seed            42           \
&& log "Step 2 complete." \
|| log "WARNING: B2 pi=2.0 failed — continuing to pi=5.0."

# ── 3. B2 — prior_inflation = 5.0 ─────────────────────────────────────────────
section "Step 3 — B2 sensitivity  (prior_inflation=5.0 · eval_mode=pooled)"
python main_pipeline.py \
    --out_dir         "$PI50_OUT"  \
    --three_way_split              \
    --eval_mode       pooled       \
    --skip_baseline                \
    --skip_differential            \
    --mcmc_chains     4            \
    --mcmc_samples    2000         \
    --mcmc_warmup     1000         \
    --prior_inflation 5.0          \
    --seed            42           \
&& log "Step 3 complete." \
|| log "WARNING: B2 pi=5.0 failed."

# ── final summary ──────────────────────────────────────────────────────────────
section "ALL DONE"
log "Result directories:"
for entry in \
    "$MAIN_OUT|main (pi=1.0, LOVO+pooled)" \
    "$PI20_OUT|B2   (pi=2.0, pooled)" \
    "$PI50_OUT|B2   (pi=5.0, pooled)"
do
    d="${entry%%|*}"
    label="${entry##*|}"
    summary="$d/pipeline_summary.json"
    if [[ -f "$summary" ]]; then
        log "  ✓  $label  →  $summary"
    else
        log "  ✗  $label  →  $d  (summary not found — run may have failed)"
    fi
done
log
log "Full log saved to: $LOG"
log "To inspect B3 calibration:"
log "  python3 -c \"import json; d=json.load(open('$MAIN_OUT/pipeline_summary.json')); print(json.dumps(d['results'].get('b3_stage2_rssi',{}), indent=2))\""
log "To inspect LOVO:"
log "  python3 -c \"import json; d=json.load(open('$MAIN_OUT/pipeline_summary.json')); print(json.dumps(d['results'].get('lovo',{}), indent=2))\""
