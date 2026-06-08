#!/usr/bin/env bash
# run_stage3_b3.sh — Re-run Stage-3 (all 3 models, log primary) + VWC B3 recalibration
#
# Reuses existing Stage-1 and Stage-2 posteriors + alpha_wet CSVs.
# Steps: extract cal CSV → train Stage-3 (SVI + 4-chain MCMC) → B3 VWC recalibration
# Estimated runtime: 40–65 min
#
# Usage:
#   chmod +x run_stage3_b3.sh
#   nohup bash run_stage3_b3.sh &
#   tail -f stage3_b3_*.log

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUT_DIR="pipeline_results"
LOG="stage3_b3_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG") 2>&1

stamp()   { date '+%Y-%m-%d %H:%M:%S'; }
log()     { echo "[$(stamp)] $*"; }
section() {
    echo
    echo "══════════════════════════════════════════════════════════════════"
    echo "[$(stamp)] $*"
    echo "══════════════════════════════════════════════════════════════════"
}

section "Stage-3 + VWC B3 recalibration"
log "Working dir : $SCRIPT_DIR"
log "Output dir  : $OUT_DIR"
log "Log file    : $LOG"
log "Est. runtime: 40–65 min  (Stage-3 SVI+4-chain MCMC ≈15-25 min)"

# ── guard: Stage-2 posterior must exist ───────────────────────────────────────
STAGE2_PT="$OUT_DIR/regular_model/02_full_regression/posterior_stage2_direct_delta_alpha.pt"
if [[ ! -f "$STAGE2_PT" ]]; then
    log "FATAL: Stage-2 posterior not found at $STAGE2_PT"
    log "       Run the full pipeline first before using this script."
    exit 1
fi
log "Stage-2 posterior confirmed present."

# ── run ───────────────────────────────────────────────────────────────────────
section "Running: alpha-extraction + Stage-3 + VWC B3"
python main_pipeline.py \
    --out_dir         "$OUT_DIR"  \
    --three_way_split              \
    --eval_mode       pooled       \
    --skip_preprocessing           \
    --skip_baseline                \
    --skip_full_regression         \
    --skip_differential            \
    --mcmc_chains     4            \
    --mcmc_samples    1500         \
    --mcmc_warmup     800          \
    --prior_inflation 1.0          \
    --seed            42           \
|| { log "FATAL: pipeline run failed."; exit 1; }

log "Run complete."

# ── diagnostics ───────────────────────────────────────────────────────────────
section "Results"

python3 - <<'PYEOF'
import json, os

out_dir = "pipeline_results"
s3      = f"{out_dir}/regular_model/03_vwc_estimator/run_summary_comprehensive.json"
b3_vwc  = f"{out_dir}/regular_model/03_vwc_estimator/b3_calibration_report_vwc.json"
ps      = f"{out_dir}/pipeline_summary.json"

SEP = "═" * 60

# ── Stage-3 best model ────────────────────────────────────────────────────────
try:
    d = json.load(open(s3))
    bm = d.get("best_model", "?")
    print(SEP); print(f"Stage-3  best_model={bm}  (models={d.get('models_trained',[])})")
    for model in ["power", "quadratic", "log"]:
        r = d["results"].get(model, {})
        svi_m = r.get("svi", {})
        fd  = svi_m.get("fit_diagnostics", {})
        dof = svi_m.get("dof_diagnostics", {})
        t   = r.get("test", {})
        svi_t = (t.get("svi") or {})
        print(f"\n  {model.upper()}")
        if fd:
            if model == "log":
                print(f"    a={fd.get('a_pm','?')}  b={fd.get('b_pm','?')}  "
                      f"reaches_max={fd.get('curve_reaches_max_obs','?')}")
                print("    Fit table:")
                for k, v in fd.get("fit_table", {}).items():
                    print(f"      {k}: obs={v['alpha_obs']:.4f}  hat={v['alpha_hat']:.4f}  "
                          f"res={v['residual']:+.4f}")
            else:
                print(f"    s*={fd.get('s_star','?')}  monotonic={fd.get('s_star_monotonic','?')}  "
                      f"reaches_max={fd.get('curve_reaches_max_obs','?')}")
        print(f"    DOF: adj_R²={dof.get('adj_r2_levels','?')}  AIC={dof.get('aic_levels','?')}  "
              f"BIC={dof.get('bic_levels','?')}")
        if svi_t:
            print(f"    Test SVI: RMSE={svi_t.get('vwc_rmse','?'):.3f}%  "
                  f"PICP90={svi_t.get('picp_90','?')}  "
                  f"ci90_w={svi_t.get('vwc_mean_ci90_width','?'):.1f}")
except Exception as e:
    print(f"[ERROR reading Stage-3 summary: {e}]")

# ── VWC B3 report ─────────────────────────────────────────────────────────────
print()
try:
    b3 = json.load(open(b3_vwc))
    hl = b3["headline"]
    raw = b3["raw"]["test_metrics"]
    var = b3["variance"]
    cnf = b3["conformal"]
    print(SEP)
    print(f"VWC B3 recalibration  n_cal={hl['n_cal']}  n_test={hl['n_test']}  target=95%")
    print(f"  Raw:      PICP={raw['picp']:.3f}  MAE={raw['mae']:.3f}  width={raw['mean_interval_width']:.2f} %VWC")
    print(f"  Variance: PICP={var['test_metrics']['picp']:.3f}  s_scale={var['s_scale']:.3f}  "
          f"width={var['test_metrics']['mean_interval_width']:.2f} %VWC")
    print(f"  Conformal:PICP={cnf['test_metrics']['picp']:.3f}  q={cnf['q']}")
except Exception as e:
    print(f"[ERROR reading B3 VWC report: {e}]")

# ── pipeline summary b3_vwc entry ─────────────────────────────────────────────
print()
try:
    psd = json.load(open(ps))
    entry = psd["results"].get("b3_vwc", {})
    print(f"pipeline_summary b3_vwc: completed={entry.get('completed')}  "
          f"raw_picp={entry.get('raw_picp_test')}  "
          f"s_scale={entry.get('variance_s_scale')}")
except Exception as e:
    print(f"[ERROR reading pipeline_summary: {e}]")

print()
print(f"Stage-3 summary : {s3}")
print(f"VWC B3 report   : {b3_vwc}")
print(f"Reliability PDF : {out_dir}/regular_model/03_vwc_estimator/figures/b3_vwc_reliability_log.pdf")
print(f"Pred vs obs PDF : {out_dir}/regular_model/03_vwc_estimator/figures/b3_vwc_pred_vs_obs_log.pdf")
PYEOF

section "DONE"
log "Log saved to: $LOG"
