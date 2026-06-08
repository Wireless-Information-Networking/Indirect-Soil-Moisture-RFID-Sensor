"""
Leave-One-VWC-Level-Out (LOVO) evaluation for the regular pipeline.

For each VWC level L in the dataset:
  1. Train Stage 2 on all other levels (label-aware, existing model).
  2. Infer a single pooled delta_alpha_held_out for level L from its RSSI,
     using HalfNormal(0.20) prior — no VWC label used.
  3. Train Stage 3 on (VWC, alpha_wet) from the training levels only.
  4. Propagate paired posterior samples through the closed-form VWC inversion.
  5. Record predicted vs true VWC for level L.

Headline: aggregate MAE / RMSE / R² pooled across folds.
Coverage: PICP 50/80/90/95 and NLPD (Gaussian convention, pre-recalibration).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import pyro

# Resolve sibling modules
_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from full_regression_new import (
    _build_stage2_model_closure_direct,
    _choose_vwc_column,
    fit_stage2_direct_delta_alpha,
    fit_stage2_held_out,
    sample_posterior_sites,
    EPS,
    DEFAULT_RSSI_RESOLUTION_DB,
)
from vwc_estimator import (
    DEFAULT_POROSITY,
    fit_svi_model as _fit_vwc_svi,
    svi_parameter_samples,
    predict_vwc_from_alpha_quadratic,
    predict_vwc_from_alpha_log,
)

HELD_OUT_PRIOR_SCALE = 0.20
_DEFAULT_N_SAMPLES = 2000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_vwc_info(df: pd.DataFrame):
    vwc_col = _choose_vwc_column(df)
    levels = sorted(df[vwc_col].unique())
    return levels, vwc_col


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Single fold
# ---------------------------------------------------------------------------

def run_lovo_fold(
    fold_level: float,
    wet_df: pd.DataFrame,
    stage1_payload: dict,
    *,
    vwc_col: str,
    porosity: float = DEFAULT_POROSITY,
    total_steps_s2: int = 6000,
    lr_s2: float = 5e-3,
    total_steps_s3: int = 4000,
    lr_s3: float = 4e-3,
    seed: int = 0,
    n_samples: int = _DEFAULT_N_SAMPLES,
    replica_M: int = 1,
    rssi_resolution_db: float = DEFAULT_RSSI_RESOLUTION_DB,
    model_name_s3: str = "quadratic",
    verbose: bool = True,
) -> Dict:
    """Run one LOVO fold: train on N-1 levels, infer and predict held-out level."""
    t0 = time.time()

    # Step 1 — Partition
    train_df = wet_df[wet_df[vwc_col] != fold_level].reset_index(drop=True)
    test_df  = wet_df[wet_df[vwc_col] == fold_level].reset_index(drop=True)

    if verbose:
        train_levels = sorted(train_df[vwc_col].unique())
        print(f"\n[LOVO] Fold held-out={fold_level:.0f}% | train levels={train_levels} | "
              f"N_train={len(train_df)} N_test={len(test_df)}")

    # Step 3 — Stage-2 training on N-1 levels
    guide_train, mapping, tensors_train, _ = fit_stage2_direct_delta_alpha(
        train_df,
        stage1_payload=stage1_payload,
        total_steps=total_steps_s2,
        lr=lr_s2,
        seed=seed,
        tie_rx_to_tx=True,
        rssi_resolution_db=rssi_resolution_db,
        replica_M=replica_M,
        training_scheme="three_phase",
        verbose=verbose,
        clear_params=True,
    )

    model_closure_train = _build_stage2_model_closure_direct(
        tensors_train,
        stage1_payload=stage1_payload,
        tie_rx_to_tx=True,
        rssi_resolution_db=rssi_resolution_db,
        replica_M=replica_M,
    )

    train_samples = sample_posterior_sites(
        guide_train,
        model_closure_train,
        num_samples=n_samples,
        site_names=["alpha_dry", "delta_alpha_per_vwc"],
    )
    # Pyro may return scalar sites as [N,1] when the prior scale is a 1-element tensor
    # from Stage-1; force all scalar samples to exactly [N].
    alpha_dry_s  = train_samples["alpha_dry"].reshape(-1)            # [N]
    da_per_vwc_s = train_samples["delta_alpha_per_vwc"]
    if da_per_vwc_s.ndim == 1:
        da_per_vwc_s = da_per_vwc_s.unsqueeze(1)                    # [N,1] edge case
    else:
        da_per_vwc_s = da_per_vwc_s.reshape(n_samples, -1)          # [N, K]

    # Recover VWC levels from training tensors (fraction, sorted by torch.unique)
    vwc_obs_train = tensors_train[5]
    vwc_frac = vwc_obs_train / 100.0 if float(vwc_obs_train.max()) > 1.0 else vwc_obs_train
    unique_vwc_frac = torch.unique(torch.round(vwc_frac * 1000) / 1000)  # ascending
    unique_vwc_pct  = (unique_vwc_frac * 100.0).tolist()

    # Per-training-level alpha_wet posterior: [N, K]
    alpha_wet_train_s    = alpha_dry_s.unsqueeze(1) + da_per_vwc_s
    alpha_wet_train_mean = alpha_wet_train_s.mean(0).reshape(-1).numpy()
    alpha_wet_train_std  = alpha_wet_train_s.std(0).clamp_min(0.01).reshape(-1).numpy()

    # Guard: lengths must match (should always hold, but be explicit)
    n_levels = len(alpha_wet_train_mean)
    if len(unique_vwc_pct) != n_levels:
        unique_vwc_pct = unique_vwc_pct[:n_levels]

    # Step 4 — Stage-3 training on N-1 (VWC, alpha_wet) pairs
    s3_df = pd.DataFrame({
        "vwc":           unique_vwc_pct,
        "alpha_wet":     alpha_wet_train_mean,
        "alpha_wet_std": alpha_wet_train_std,
    })

    guide_s3, _tensors_s3, _train_info_s3, model_closure_s3 = _fit_vwc_svi(
        s3_df,
        model_name=model_name_s3,
        total_steps=total_steps_s3,
        lr=lr_s3,
        seed=seed,
        porosity=porosity,
        training_scheme="three_phase",
        verbose=verbose,
    )

    # Step 5 — Stage-2 held-out inference (label-free)
    guide_held, model_closure_held, _tensors_held, _ = fit_stage2_held_out(
        test_df,
        mapping,
        stage1_payload=stage1_payload,
        total_steps=total_steps_s2,
        lr=lr_s2,
        seed=seed,
        rssi_resolution_db=rssi_resolution_db,
        replica_M=replica_M,
        verbose=verbose,
        held_out_prior_scale=HELD_OUT_PRIOR_SCALE,
    )

    held_samples = sample_posterior_sites(
        guide_held,
        model_closure_held,
        num_samples=n_samples,
        site_names=["alpha_dry", "delta_alpha_held_out"],
    )
    # Force all scalar posterior samples to [N]
    alpha_dry_held_s = held_samples["alpha_dry"].reshape(-1)
    da_held_s        = held_samples["delta_alpha_held_out"].reshape(-1)
    total_alpha_s    = alpha_dry_held_s + da_held_s  # [N]

    # Step 6 — Propagate through Stage-3 inversion with paired samples
    if model_name_s3 == "quadratic":
        s3_draws = svi_parameter_samples(
            guide_s3,
            model_closure_s3,
            num_samples=n_samples,
            return_sites=["a0", "a1", "a2_raw", "a2"],
        )
        a0_s = s3_draws["a0"].reshape(-1)
        a1_s = s3_draws["a1"].reshape(-1)
        a2_s = s3_draws.get("a2")
        if a2_s is None:
            a2_s = -torch.nn.functional.softplus(s3_draws["a2_raw"])
        a2_s = a2_s.reshape(-1)
        # predict_vwc_from_alpha_quadratic returns VWC as a fraction of porosity
        vwc_pred_s_pct = predict_vwc_from_alpha_quadratic(
            total_alpha_s, a0_s, a1_s, a2_s, porosity
        ) * 100.0  # [n_samples], in %

    elif model_name_s3 == "log":
        s3_draws = svi_parameter_samples(
            guide_s3,
            model_closure_s3,
            num_samples=n_samples,
            return_sites=["a", "b"],
        )
        a_s = s3_draws["a"].reshape(-1)
        b_s = s3_draws["b"].reshape(-1)
        # predict_vwc_from_alpha_log: VWC% = exp((alpha-b)/a), returns fraction
        vwc_pred_s_pct = predict_vwc_from_alpha_log(
            total_alpha_s, a_s, b_s
        ) * 100.0  # [n_samples], in %

    else:
        s3_draws = svi_parameter_samples(
            guide_s3,
            model_closure_s3,
            num_samples=n_samples,
            return_sites=["k", "p", "p_raw"],
        )
        k_s = s3_draws["k"].reshape(-1)
        p_s = s3_draws.get("p")
        if p_s is None:
            p_s = 1.0 + torch.nn.functional.softplus(s3_draws["p_raw"].reshape(-1))
        else:
            p_s = p_s.reshape(-1)

        # VWC = phi * (10^(alpha/(10*p)) / k)  (closed-form power-model inversion)
        p_cl  = p_s.clamp_min(EPS)
        k_cl  = k_s.clamp_min(EPS)
        s_hat = torch.pow(10.0, total_alpha_s / (10.0 * p_cl)) / k_cl
        s_hat = s_hat.clamp(0.0, 1.0)
        vwc_pred_s_pct = porosity * s_hat * 100.0  # [n_samples], in %

    return {
        "fold_level_pct":      float(fold_level),
        "vwc_pred_samples":    vwc_pred_s_pct.detach().cpu().numpy(),
        "vwc_pred_mean":       float(vwc_pred_s_pct.mean()),
        "vwc_pred_std":        float(vwc_pred_s_pct.std()),
        "total_alpha_mean":    float(total_alpha_s.mean()),
        "total_alpha_std":     float(total_alpha_s.std()),
        "train_levels_pct":    unique_vwc_pct,
        "fold_time_s":         time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

def aggregate_lovo_metrics(
    fold_results: List[Dict],
    confidence_levels=(0.50, 0.80, 0.90, 0.95),
) -> Dict:
    """Compute headline VWC point-accuracy and coverage from all fold results."""
    vwc_true = np.array([r["fold_level_pct"] for r in fold_results])
    vwc_pred = np.array([r["vwc_pred_mean"]  for r in fold_results])

    residuals = vwc_true - vwc_pred
    mae  = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_tot = np.sum((vwc_true - np.mean(vwc_true)) ** 2)
    r2   = float(1 - np.sum(residuals ** 2) / ss_tot) if ss_tot > 0 else float("nan")

    # PICP: fraction of folds where true VWC falls inside credible interval
    coverage = {}
    for conf in confidence_levels:
        alpha = 1.0 - conf
        hits = sum(
            np.quantile(r["vwc_pred_samples"], alpha / 2) <= r["fold_level_pct"] <=
            np.quantile(r["vwc_pred_samples"], 1 - alpha / 2)
            for r in fold_results
        )
        coverage[f"PICP_{int(conf * 100)}"] = float(hits) / len(fold_results)

    # NLPD: Gaussian approximation per fold
    nlpd_vals = []
    for r in fold_results:
        mu_f = r["vwc_pred_mean"]
        sd_f = r["vwc_pred_std"]
        if sd_f > 1e-8:
            nlpd_vals.append(
                0.5 * np.log(2 * np.pi * sd_f ** 2)
                + 0.5 * ((r["fold_level_pct"] - mu_f) / sd_f) ** 2
            )
    nlpd = float(np.mean(nlpd_vals)) if nlpd_vals else float("inf")

    return {
        "n_folds":      len(fold_results),
        "vwc_mae_pct":  mae,
        "vwc_rmse_pct": rmse,
        "vwc_r2":       r2,
        "nlpd":         nlpd,
        **coverage,
    }


# ---------------------------------------------------------------------------
# Full sweep
# ---------------------------------------------------------------------------

def run_lovo_sweep(
    wet_df: pd.DataFrame,
    stage1_payload: dict,
    *,
    porosity: float = DEFAULT_POROSITY,
    total_steps_s2: int = 6000,
    lr: float = 5e-3,
    total_steps_s3: int = 4000,
    seed: int = 0,
    n_samples: int = _DEFAULT_N_SAMPLES,
    replica_M: int = 1,
    rssi_resolution_db: float = DEFAULT_RSSI_RESOLUTION_DB,
    model_name_s3: str = "quadratic",
    out_dir,
    verbose: bool = True,
) -> Dict:
    """Run all LOVO folds and write lovo_summary.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vwc_levels, vwc_col = _get_vwc_info(wet_df)

    if verbose:
        print(f"\n[LOVO] {len(vwc_levels)} levels: {vwc_levels}")
        print(f"[LOVO] Stage-2 SVI steps={total_steps_s2}, Stage-3 SVI steps={total_steps_s3}")

    t_sweep = time.time()
    fold_results = []

    for level in vwc_levels:
        result = run_lovo_fold(
            level,
            wet_df,
            stage1_payload,
            vwc_col=vwc_col,
            porosity=porosity,
            total_steps_s2=total_steps_s2,
            lr_s2=lr,
            total_steps_s3=total_steps_s3,
            lr_s3=lr,
            seed=seed,
            n_samples=n_samples,
            replica_M=replica_M,
            rssi_resolution_db=rssi_resolution_db,
            model_name_s3=model_name_s3,
            verbose=verbose,
        )
        fold_results.append(result)
        if verbose:
            err = abs(result["vwc_pred_mean"] - level)
            print(f"[LOVO] Fold {level:.0f}%: "
                  f"pred={result['vwc_pred_mean']:.2f}±{result['vwc_pred_std']:.2f}% "
                  f"true={level:.0f}% err={err:.2f}% time={result['fold_time_s']:.0f}s")

    aggregate = aggregate_lovo_metrics(fold_results)

    # Serialisable fold records (drop large sample arrays)
    fold_records = [
        {k: v for k, v in r.items() if k != "vwc_pred_samples"}
        for r in fold_results
    ]

    # Per-level table: one row per fold with CI boundaries from samples
    per_level_table = []
    for r in fold_results:
        samps = r["vwc_pred_samples"]
        entry = {
            "vwc_true_pct":      r["fold_level_pct"],
            "vwc_pred_mean_pct": r["vwc_pred_mean"],
            "vwc_pred_std_pct":  r["vwc_pred_std"],
            "abs_error_pct":     abs(r["vwc_pred_mean"] - r["fold_level_pct"]),
            "vwc_units":         "pct_vwc",
        }
        for conf in [0.50, 0.80, 0.90, 0.95]:
            a2 = (1.0 - conf) / 2.0
            lo = float(np.quantile(samps, a2))
            hi = float(np.quantile(samps, 1.0 - a2))
            entry[f"ci_{int(conf*100)}"] = [lo, hi]
        per_level_table.append(entry)

    summary = {
        "eval_mode":             "lovo",
        "inference_method":      "SVI (AutoNormal mean-field)",
        "stage3_model":          model_name_s3,
        "coverage_note":         (
            "PICP values are pre-recalibration. AutoNormal mean-field underestimates "
            "posterior variance; reported coverage is a lower bound on true coverage."
        ),
        "held_out_prior":        f"HalfNormal({HELD_OUT_PRIOR_SCALE}) — fixed, no VWC label",
        "stage1_reused":         True,
        "interpolation_baseline_note": (
            "The pooled 90/10 results (run_summary_*.json) remain intact as the "
            "interpolation / seen-levels baseline. LOVO figures reflect estimation "
            "of unseen VWC levels."
        ),
        "n_folds":               len(vwc_levels),
        "vwc_levels_pct":        [float(v) for v in vwc_levels],
        "porosity":              porosity,
        "svi_steps_s2":          total_steps_s2,
        "svi_steps_s3":          total_steps_s3,
        "n_posterior_samples":   n_samples,
        "seed":                  seed,
        "aggregate_metrics":     aggregate,
        "per_level_table":       per_level_table,
        "fold_results":          fold_records,
        "total_sweep_time_s":    time.time() - t_sweep,
    }

    _save_json(out_dir / "lovo_summary.json", summary)

    if verbose:
        print(f"\n[LOVO] ======= RESULTS =======")
        print(f"[LOVO] MAE:  {aggregate['vwc_mae_pct']:.3f}%")
        print(f"[LOVO] RMSE: {aggregate['vwc_rmse_pct']:.3f}%")
        print(f"[LOVO] R²:   {aggregate['vwc_r2']:.3f}")
        for k, v in aggregate.items():
            if k.startswith("PICP"):
                n_hits = int(v * len(vwc_levels))
                print(f"[LOVO] {k}: {v:.2f}  ({n_hits}/{len(vwc_levels)} folds)")
        print(f"[LOVO] NLPD: {aggregate['nlpd']:.3f}")
        print(f"[LOVO] Summary: {out_dir / 'lovo_summary.json'}")

    return summary
