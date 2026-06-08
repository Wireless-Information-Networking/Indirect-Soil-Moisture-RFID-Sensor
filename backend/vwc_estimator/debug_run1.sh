#!/usr/bin/env bash
# debug_run1.sh — Stage-3 + LOVO re-run with constrained quadratic (a2 < 0)
#
# Reuses existing Stage-1 and Stage-2 posteriors; only re-trains Stage-3
# (SVI + 4-chain MCMC) and the 4-fold LOVO sweep with the quadratic Stage-3.
# Prints fit diagnostics on completion so you can check whether the curve
# reaches the observed alpha range and whether s* is beyond s_max.
#
# Usage:
#   chmod +x debug_run1.sh
#   nohup bash debug_run1.sh &
#   tail -f debug_run1_<timestamp>.log

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUT_DIR="pipeline_results"
LOG="debug_run1_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG") 2>&1

stamp()   { date '+%Y-%m-%d %H:%M:%S'; }
log()     { echo "[$(stamp)] $*"; }
section() {
    echo
    echo "══════════════════════════════════════════════════════════════════"
    echo "[$(stamp)] $*"
    echo "══════════════════════════════════════════════════════════════════"
}

section "debug_run1 — Stage-3 + LOVO re-run (constrained quadratic a2<0)"
log "Working dir : $SCRIPT_DIR"
log "Output dir  : $OUT_DIR"
log "Log file    : $LOG"
log "Est. runtime: 40–65 min  (Stage-3 SVI+MCMC ≈15-25 min · 4-fold LOVO ≈25-40 min)"

# ── guard: Stage-2 posterior must exist ───────────────────────────────────────
STAGE2_PT="$OUT_DIR/regular_model/02_full_regression/posterior_stage2_direct_delta_alpha.pt"
ALPHA_CSV="$OUT_DIR/regular_model/03_vwc_estimator/alpha_wet_vwc_train.csv"

if [[ ! -f "$STAGE2_PT" ]]; then
    log "FATAL: Stage-2 posterior not found at $STAGE2_PT"
    log "       Run the full pipeline first (run_all.sh) before using this script."
    exit 1
fi
if [[ ! -f "$ALPHA_CSV" ]]; then
    log "FATAL: alpha_wet_vwc_train.csv not found at $ALPHA_CSV"
    log "       Stage-2 extract step has not run yet. Run the full pipeline first."
    exit 1
fi
log "Stage-1/Stage-2 posteriors and alpha_wet CSVs confirmed present."

# ── Stage-3 + LOVO ────────────────────────────────────────────────────────────
section "Stage-3 (pooled, both models, quadratic primary) + 4-fold LOVO"
python main_pipeline.py \
    --out_dir         "$OUT_DIR"    \
    --three_way_split               \
    --eval_mode       both          \
    --skip_preprocessing            \
    --skip_baseline                 \
    --skip_full_regression          \
    --skip_differential             \
    --mcmc_chains     4             \
    --mcmc_samples    1500          \
    --mcmc_warmup     800           \
    --prior_inflation 1.0           \
    --seed            42            \
|| { log "FATAL: pipeline run failed."; exit 1; }

log "Pipeline run complete."

# ── fit diagnostics ───────────────────────────────────────────────────────────
section "Fit diagnostics (quadratic, posterior means)"

SUMMARY_JSON="$OUT_DIR/regular_model/03_vwc_estimator/run_summary_comprehensive.json"
LOVO_JSON="$OUT_DIR/lovo_evaluation/lovo_summary.json"

python3 - <<'PYEOF'
import json, os, math

out_dir   = os.environ.get("OUT_DIR", "pipeline_results")
s3_path   = f"{out_dir}/regular_model/03_vwc_estimator/run_summary_comprehensive.json"
lovo_path = f"{out_dir}/lovo_evaluation/lovo_summary.json"

SEP = "═" * 60

def _fit_block(label, fd, model):
    print(SEP)
    print(f"{label} FIT DIAGNOSTICS  (SVI posterior means)")
    print(SEP)
    if model == "log":
        a_ok = "(a > 0 ✓)" if fd.get("a_pm", 0) > 0 else "*** a NOT positive ***"
        print(f"  a = {fd['a_pm']:.4f}  {a_ok}")
        print(f"  b = {fd['b_pm']:.4f}")
        print(f"  alpha @ max VWC  = {fd['alpha_at_max_vwc']:.4f} Np/m")
        print(f"  max observed     = {fd['max_obs_alpha']:.4f} Np/m")
        print(f"  monotonic        = {fd['monotonic']}")
        print(f"  reaches max obs  = {fd['curve_reaches_max_obs']}")
    else:
        a0_note = "(a0 < 0 ✓)" if fd.get("a0_pm", 0) < 0 else "(a0 > 0 — may not be converged)"
        a2_ok   = "(a2 < 0 ✓)" if fd.get("a2_pm", 0) < 0 else "*** a2 NOT negative ***"
        print(f"  a0 = {fd['a0_pm']:.4f}  {a0_note}")
        print(f"  a1 = {fd['a1_pm']:.4f}   a2 = {fd['a2_pm']:.4f}  {a2_ok}")
        print(f"  s_max={fd['s_max']:.4f}  s*={fd['s_star']:.4f}  monotonic={fd['s_star_monotonic']}")
        print(f"  alpha @ s_max       = {fd['alpha_at_s_max']:.4f} Np/m")
        print(f"  curve global max    = {fd['alpha_global_max_of_curve']:.4f} Np/m")
        print(f"  max observed alpha  = {fd['max_obs_alpha']:.4f} Np/m")
        print(f"  curve reaches max   = {fd['curve_reaches_max_obs']}")
    print()
    print(f"  {'VWC':>6}  {'alpha_obs':>10}  {'alpha_hat':>10}  {'residual':>10}")
    for k, v in fd["fit_table"].items():
        print(f"  {k:>6}  {v['alpha_obs']:>10.4f}  {v['alpha_hat']:>10.4f}  {v['residual']:>+10.4f}")

# ── Stage-3 all models ───────────────────────────────────────────────────────
try:
    d = json.load(open(s3_path))
    print(f"\nbest_model  : {d.get('best_model','?')}")
    print(f"models      : {d.get('models_trained','?')}")

    for model in ["power", "quadratic", "log"]:
        if model not in d.get("results", {}):
            continue
        svi = d["results"][model]["svi"]
        fd  = svi.get("fit_diagnostics", {})
        dof = svi.get("dof_diagnostics", {})
        print()
        _fit_block(model.upper(), fd, model)
        print(f"  alpha RMSE (train SVI) = {svi['metrics'].get('rmse_alpha', svi['metrics'].get('mae','?'))}")
        print(f"  VWC   RMSE (train SVI) = {svi['metrics'].get('rmse','?'):.3f} %VWC")
        print(f"  DOF: adj_R²={dof.get('adj_r2_levels','?')}  AIC={dof.get('aic_levels','?')}  "
              f"BIC={dof.get('bic_levels','?')}  (n={dof.get('n_levels','?')}, p_reg={dof.get('p_reg','?')})")

except Exception as e:
    print(f"  [ERROR reading Stage-3 summary: {e}]")

# ── LOVO aggregate ───────────────────────────────────────────────────────────
print()
try:
    lv  = json.load(open(lovo_path))
    agg = lv["aggregate_metrics"]
    print(SEP)
    print(f"LOVO AGGREGATE  stage3={lv.get('stage3_model','?')}  n_folds={lv.get('n_folds','?')}")
    print(SEP)
    print(f"  MAE  = {agg['vwc_mae_pct']:.3f} %VWC")
    print(f"  RMSE = {agg['vwc_rmse_pct']:.3f} %VWC")
    print(f"  R²   = {agg['vwc_r2']:.4f}")
    print(f"  NLPD = {agg['nlpd']:.3f}")
    print(f"  PICP 50/80/90/95 = "
          f"{agg.get('PICP_50',0):.2f} / {agg.get('PICP_80',0):.2f} / "
          f"{agg.get('PICP_90',0):.2f} / {agg.get('PICP_95',0):.2f}")
    print()
    print(f"  {'VWC_true':>9}  {'pred_mean':>10}  {'pred_std':>9}  {'abs_err':>8}")
    for row in lv.get("per_level_table", []):
        print(f"  {row['vwc_true_pct']:>9.1f}  {row['vwc_pred_mean_pct']:>10.3f}"
              f"  {row['vwc_pred_std_pct']:>9.3f}  {row['abs_error_pct']:>8.3f}")
except Exception as e:
    print(f"  [ERROR reading LOVO summary: {e}]")

print()
print(f"Stage-3 summary : {s3_path}")
print(f"LOVO summary    : {lovo_path}")
PYEOF

# ── done ──────────────────────────────────────────────────────────────────────
section "debug_run1 DONE"
log "Log saved to: $LOG"
