"""
Reusable metric helpers shared by main_pipeline.py, vwc_estimator.py, and lovo_evaluation.py.
"""
from __future__ import annotations
import numpy as np


def bootstrap_metric_cis(
    y_true,
    y_pred_mean,
    y_pred_samples=None,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """
    Compute point estimates and paired-bootstrap [alpha/2, 1-alpha/2] CIs for
    MAE, RMSE, R².  When y_pred_samples is provided (shape [n_samples, N]),
    also compute PICP at 50/80/90/95 and NLPD (Gaussian approximation).

    All inputs may be numpy arrays or torch tensors; output is plain Python floats.

    Parameters
    ----------
    y_true          : 1-D array, N observations (in whatever units the caller uses)
    y_pred_mean     : 1-D array, N posterior/predictive means
    y_pred_samples  : 2-D array [n_posterior_samples, N], optional
    n_boot          : number of bootstrap resamples
    seed            : RNG seed for reproducibility
    alpha           : tail probability (0.05 → 95 % CIs)

    Returns
    -------
    dict with keys: N_test, mae, mae_ci95, rmse, rmse_ci95, r2, r2_ci95,
    bootstrap_n_resamples, bootstrap_seed, and optionally picp_50/80/90/95
    with ci95 variants, and nlpd with nlpd_ci95.
    """
    # Coerce to numpy float64
    try:
        import torch
        if torch.is_tensor(y_true):       y_true       = y_true.detach().cpu().numpy()
        if torch.is_tensor(y_pred_mean):  y_pred_mean  = y_pred_mean.detach().cpu().numpy()
        if y_pred_samples is not None and torch.is_tensor(y_pred_samples):
            y_pred_samples = y_pred_samples.detach().cpu().numpy()
    except ImportError:
        pass
    y_true      = np.asarray(y_true,      dtype=np.float64).ravel()
    y_pred_mean = np.asarray(y_pred_mean, dtype=np.float64).ravel()
    if y_pred_samples is not None:
        y_pred_samples = np.asarray(y_pred_samples, dtype=np.float64)
    N = len(y_true)

    # ── point estimates ───────────────────────────────────────────────────────
    def _mae(yt, yp):  return float(np.mean(np.abs(yt - yp)))
    def _rmse(yt, yp): return float(np.sqrt(np.mean((yt - yp)**2)))
    def _r2(yt, yp):
        ss_res = np.sum((yt - yp)**2)
        ss_tot = np.sum((yt - np.mean(yt))**2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    mae_pt  = _mae(y_true, y_pred_mean)
    rmse_pt = _rmse(y_true, y_pred_mean)
    r2_pt   = _r2(y_true, y_pred_mean)

    # ── bootstrap ────────────────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0

    boot_mae  = np.empty(n_boot)
    boot_rmse = np.empty(n_boot)
    boot_r2   = np.empty(n_boot)

    has_samps = y_pred_samples is not None and y_pred_samples.ndim == 2
    if has_samps:
        conf_levels = [0.50, 0.80, 0.90, 0.95]
        boot_picp = {int(c * 100): np.empty(n_boot) for c in conf_levels}
        boot_nlpd = np.empty(n_boot)

    for i in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yt = y_true[idx];  yp = y_pred_mean[idx]
        boot_mae[i]  = _mae(yt, yp)
        boot_rmse[i] = _rmse(yt, yp)
        boot_r2[i]   = _r2(yt, yp)

        if has_samps:
            ys = y_pred_samples[:, idx]          # [n_samples, N]
            mu_i = ys.mean(axis=0)
            sd_i = ys.std(axis=0)
            for conf in conf_levels:
                a2 = (1.0 - conf) / 2.0
                lq = np.quantile(ys, a2,       axis=0)
                hq = np.quantile(ys, 1.0 - a2, axis=0)
                boot_picp[int(conf * 100)][i] = float(np.mean((yt >= lq) & (yt <= hq)))
            vals = [
                0.5 * np.log(2 * np.pi * sd_i[j]**2)
                + 0.5 * ((yt[j] - mu_i[j]) / sd_i[j])**2
                for j in range(N) if sd_i[j] > 1e-8
            ]
            boot_nlpd[i] = float(np.mean(vals)) if vals else float("inf")

    def _ci(arr):
        return [float(np.nanquantile(arr, lo_q)), float(np.nanquantile(arr, hi_q))]

    out = {
        "N_test":                 N,
        "mae":                    mae_pt,
        "mae_ci95":               _ci(boot_mae),
        "rmse":                   rmse_pt,
        "rmse_ci95":              _ci(boot_rmse),
        "r2":                     r2_pt,
        "r2_ci95":                _ci(boot_r2),
        "bootstrap_n_resamples":  n_boot,
        "bootstrap_seed":         seed,
    }

    if has_samps:
        # ── point estimates for coverage / NLPD ──────────────────────────────
        pred_mu = y_pred_samples.mean(axis=0)
        pred_sd = y_pred_samples.std(axis=0)
        for conf in conf_levels:
            a2  = (1.0 - conf) / 2.0
            lq  = np.quantile(y_pred_samples, a2,       axis=0)
            hq  = np.quantile(y_pred_samples, 1.0 - a2, axis=0)
            key = int(conf * 100)
            out[f"picp_{key}"] = float(np.mean((y_true >= lq) & (y_true <= hq)))
            out[f"picp_{key}_ci95"] = _ci(boot_picp[key])
        nlpd_vals = [
            0.5 * np.log(2 * np.pi * pred_sd[j]**2)
            + 0.5 * ((y_true[j] - pred_mu[j]) / pred_sd[j])**2
            for j in range(N) if pred_sd[j] > 1e-8
        ]
        out["nlpd"]      = float(np.mean(nlpd_vals)) if nlpd_vals else float("inf")
        out["nlpd_ci95"] = _ci(boot_nlpd)

    return out
