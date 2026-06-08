from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO, Predictive, MCMC, NUTS
from pyro.infer.autoguide import AutoNormal
from pyro.optim import ClippedAdam
import matplotlib.pyplot as plt

EPS = 1e-6
DEFAULT_POROSITY = 0.45
ALPHA_WET_STD_FLOOR = 0.05


# =============================================================================
# Utilities
# =============================================================================

def _maybe_use_style() -> None:
    try:
        import sys
        project_root = Path(__file__).parent.parent.parent
        sys.path.insert(0, str(project_root))
        from style import style  # type: ignore
        style.apply_style(notebook=False)
    except Exception:
        pass


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def _tensor(x, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(x, dtype=dtype)


def _fmt_float(x: Optional[float], ndigits: int = 4) -> str:
    if x is None:
        return "N/A"
    return f"{float(x):.{ndigits}f}"


def _compute_dof_diagnostics(
    df: pd.DataFrame,
    model_name: str,
    param_samples: Dict,
    porosity: float,
) -> Dict:
    """Adjusted R², AIC, BIC at n = number of distinct VWC levels (not raw rows).

    This is the honest degrees-of-freedom diagnostic for Point 3: with only 5 calibration
    levels the quadratic parameter penalty is real.  Uses the posterior-mean parameters and
    level-aggregated alpha_wet means as the 'data'.
    """
    level_df = df.groupby("vwc")["alpha_wet"].mean().reset_index()
    n = int(len(level_df))          # number of distinct VWC levels

    vwc_t = _tensor(level_df["vwc"].values)
    vwc_frac = vwc_t / 100.0 if float(vwc_t.max()) > 1.0 else vwc_t
    alpha_true = level_df["alpha_wet"].to_numpy(dtype=float)

    if model_name == "power":
        k_m = float(param_samples["k"].mean())
        p_samp = param_samples.get("p")
        if p_samp is None:
            p_samp = 1.0 + torch.nn.functional.softplus(param_samples["p_raw"])
        p_m = float(p_samp.mean())
        alpha_pred = delta_alpha_vwc_model_power(
            vwc_frac, _tensor(k_m), _tensor(p_m), porosity
        ).detach().numpy()
        p_reg = 2   # k, p
    elif model_name == "log":
        a_m = float(param_samples["a"].mean())
        b_m = float(param_samples["b"].mean())
        # Log model uses VWC% directly, not saturation ratio
        vwc_pct_vals = _tensor(level_df["vwc"].values)
        alpha_pred = delta_alpha_vwc_model_log(vwc_pct_vals, _tensor(a_m), _tensor(b_m)).detach().numpy()
        p_reg = 2   # a, b
    else:
        a0_m = float(param_samples["a0"].mean())
        a1_m = float(param_samples["a1"].mean())
        a2_m = float(param_samples["a2"].mean())
        alpha_pred = delta_alpha_vwc_model_quadratic(
            vwc_frac, _tensor(a0_m), _tensor(a1_m), _tensor(a2_m), porosity
        ).clamp_min(0.0).detach().numpy()
        p_reg = 3   # a0, a1, a2

    p_total = p_reg + 1  # + obs_noise_scale
    residuals = alpha_true - alpha_pred
    rss = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((alpha_true - np.mean(alpha_true)) ** 2))
    r2 = float(1.0 - rss / ss_tot) if ss_tot > 1e-12 else float("nan")

    denom = n - p_reg - 1
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / denom) if denom > 0 else float("nan")

    # AIC / BIC via n*log(RSS/n) + 2k / k*log(n) (Burnham & Anderson convention)
    if rss > 1e-12:
        log_term = float(n * np.log(rss / n))
        aic = log_term + 2.0 * p_total
        bic = log_term + p_total * float(np.log(n))
    else:
        aic = bic = float("nan")

    return {
        "n_levels": n,
        "p_reg": p_reg,
        "p_total_with_noise": p_total,
        "r2_levels": round(r2, 6),
        "adj_r2_levels": round(adj_r2, 6),
        "aic_levels": round(aic, 4),
        "bic_levels": round(bic, 4),
        "rss_levels": round(rss, 8),
    }


def _quadratic_fit_diagnostics(
    df: pd.DataFrame,
    a0_pm: float,
    a1_pm: float,
    a2_pm: float,   # expected negative
    porosity: float,
) -> Dict:
    """Per-level fit table, s_star, and curve-reach check for the quadratic model.

    Answers two questions the reviewer needs:
      1. Does s* = a1/(2|a2|) exceed s_max? (monotonic over the VWC range)
      2. Does the curve's maximum alpha reach the observed maximum alpha?
         If not, the inversion will over-predict VWC for high-alpha observations.
    """
    s_max = float(df["vwc"].max()) / 100.0 / porosity
    abs_a2 = abs(a2_pm)
    s_star = float(a1_pm) / (2.0 * abs_a2) if abs_a2 > 1e-9 else float("inf")

    # Global maximum of the concave curve (occurs at s = s_star)
    alpha_global_max = (a1_pm ** 2) / (4.0 * abs_a2) if abs_a2 > 1e-9 else float("inf")
    # Value at the edge of the VWC range
    alpha_at_s_max = a1_pm * s_max + a2_pm * s_max ** 2

    level_obs: Dict = df.groupby("vwc")["alpha_wet"].mean().to_dict()
    max_obs = max(level_obs.values())

    fit_table = {}
    for vwc_pct in sorted(level_obs):
        s = (vwc_pct / 100.0) / porosity
        alpha_hat = max(0.0, a0_pm + a1_pm * s + a2_pm * s ** 2)
        fit_table[f"vwc_{int(vwc_pct)}"] = {
            "s": round(s, 4),
            "alpha_obs": round(float(level_obs[vwc_pct]), 4),
            "alpha_hat": round(float(alpha_hat), 4),
            "residual":  round(float(alpha_hat - level_obs[vwc_pct]), 4),
        }

    return {
        "a0_pm": round(a0_pm, 4),
        "a1_pm": round(a1_pm, 4),
        "a2_pm": round(a2_pm, 4),
        "s_max": round(s_max, 4),
        "s_star": round(s_star, 4),
        "s_star_monotonic": bool(s_star > s_max),
        "alpha_at_s_max": round(float(alpha_at_s_max), 4),
        "alpha_global_max_of_curve": round(float(alpha_global_max), 4),
        "max_obs_alpha": round(float(max_obs), 4),
        "curve_reaches_max_obs": bool(float(alpha_global_max) >= float(max_obs)),
        "fit_table": fit_table,
    }


# =============================================================================
# Data loading
# =============================================================================

def load_alpha_wet_data(csv_path: Path, verbose: bool = True) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"vwc", "alpha_wet"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "alpha_wet_std" not in df.columns:
        df["alpha_wet_std"] = ALPHA_WET_STD_FLOOR

    df["alpha_wet_std"] = np.maximum(df["alpha_wet_std"].astype(float), ALPHA_WET_STD_FLOOR)

    if verbose:
        print("=" * 60)
        print("VWC-ATTENUATION ESTIMATOR (STAGE 3)")
        print("=" * 60)
        print(f"Porosity φ = {DEFAULT_POROSITY}")
        print(f"[INFO] Loaded {len(df)} alpha_wet - VWC pairs from {csv_path}")
        print(f"[INFO] Columns: {list(df.columns)}")
        vwc_vals = df["vwc"].to_numpy(dtype=float)
        alpha_vals = df["alpha_wet"].to_numpy(dtype=float)
        print(f"[INFO] VWC range: {vwc_vals.min():.3f} - {vwc_vals.max():.3f}")
        print(f"[INFO] VWC units: {'%' if vwc_vals.max() > 1.0 else 'fraction'}")
        print(f"[INFO] Alpha_wet range: {alpha_vals.min():.4f} - {alpha_vals.max():.4f} Np/m")

    return df


def prepare_vwc_tensors(df: pd.DataFrame, porosity: float = DEFAULT_POROSITY, verbose: bool = True):
    vwc_raw = df["vwc"].to_numpy(dtype=float)
    alpha_raw = df["alpha_wet"].to_numpy(dtype=float)
    std_raw = df["alpha_wet_std"].to_numpy(dtype=float)

    vwc_obs = _tensor(vwc_raw)
    alpha_wet_obs = _tensor(alpha_raw)
    alpha_wet_std = _tensor(std_raw)

    vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
    saturation_ratio = (vwc_fraction / porosity).clamp(min=EPS, max=1.0)

    if verbose:
        print(f"[DEBUG] Raw VWC from CSV: {vwc_raw}")
        print(f"[DEBUG] VWC interpreted as {'percentage' if vwc_raw.max() > 1.0 else 'fraction'}: {vwc_obs}")
        print(f"[DEBUG] Alpha_wet: {alpha_wet_obs}")
        print(f"[DEBUG] Saturation ratios: {saturation_ratio}")

    return vwc_obs, alpha_wet_obs, alpha_wet_std, saturation_ratio


# =============================================================================
# Forward models
# =============================================================================
def delta_alpha_vwc_model_power(
    vwc_fraction: torch.Tensor,
    k: torch.Tensor,
    p: torch.Tensor,
    porosity: float = DEFAULT_POROSITY,
) -> torch.Tensor:
    """
    Power model in dB scale: α_dB = 10 * p * log10(k * s)
    where s = VWC/φ is the saturation ratio
    """
    s = (vwc_fraction / porosity).clamp(min=EPS, max=1.0)
    # α_dB = 10 * p * log10(k * s)
    log_term = torch.log10((k * s).clamp_min(EPS))
    return (10.0 * p * log_term).clamp_min(EPS)


def delta_alpha_vwc_model_quadratic(
    vwc_fraction: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    porosity: float = DEFAULT_POROSITY,
) -> torch.Tensor:
    s = (vwc_fraction / porosity).clamp(min=0.0, max=1.0)
    return a0 + a1 * s + a2 * s**2


# =============================================================================
# Pyro models
# =============================================================================

def model_vwc_attenuation_power(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)

    # Updated priors for dB scale model
    # k should be dimensionless and positive
    k = pyro.sample("k", dist.LogNormal(torch.tensor(0.0), torch.tensor(1.0)))  # More spread for log scale
    
    # p is the slope parameter (should be positive for increasing relationship)
    p_raw = pyro.sample("p_raw", dist.Normal(torch.tensor(0.0), torch.tensor(0.5)))
    p = 1.0 + torch.nn.functional.softplus(p_raw)
    pyro.deterministic("p", p)

    # Wider noise prior — consistent with quadratic; avoids overconfidence in VWC intervals
    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(1.5)))

    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model_power(vwc_fraction, k, p, porosity)
        model_uncertainty = 0.20 * torch.abs(pred)  # 20% of prediction
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2 + model_uncertainty**2)
        pyro.sample("alpha_wet", dist.Normal(pred, total_std), obs=alpha_wet_obs)


def model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)

    # Quadratic: alpha = a0 + a1*s + a2*s^2, predictions clamped >= 0.
    # a0: free (typically negative) — shifts the curve so alpha≈0 at low VWC;
    #     prior centred at 0 so data drives it (we have no VWC=0% point).
    # a1 > 0: attenuation increases with moisture (LogNormal).
    # a2 < 0: concave/saturating shape (−softplus reparameterization).
    a0 = pyro.sample("a0", dist.Normal(torch.tensor(0.0), torch.tensor(5.0)))
    a1 = pyro.sample("a1", dist.LogNormal(torch.tensor(np.log(10.0)), torch.tensor(1.0)))
    a2_raw = pyro.sample("a2_raw", dist.Normal(torch.tensor(4.0), torch.tensor(4.0)))
    a2 = -torch.nn.functional.softplus(a2_raw)   # always < 0
    pyro.deterministic("a2", a2)

    # Wider noise prior to avoid overconfidence in the alpha→VWC inversion
    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(1.5)))

    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model_quadratic(vwc_fraction, a0, a1, a2, porosity).clamp_min(0.0)
        model_uncertainty = 0.2 * torch.abs(pred)  # 20% of prediction
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2 + model_uncertainty**2)
        pyro.sample("alpha_wet", dist.Normal(pred, total_std), obs=alpha_wet_obs)


def delta_alpha_vwc_model_log(
    vwc_pct: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """Logarithmic model: Δα = a·ln(VWC%) + b, clamped ≥ 0.

    VWC is supplied in percent (4, 8, 12, 16…).  Closed-form inversion:
    VWC% = exp((α − b) / a).
    """
    return (a * torch.log(vwc_pct.clamp_min(EPS)) + b).clamp_min(0.0)


def model_vwc_attenuation_log(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)

    # a > 0: slope in log-VWC space (LogNormal, median ≈ 4 based on data)
    a = pyro.sample("a", dist.LogNormal(torch.tensor(np.log(4.0)), torch.tensor(1.0)))
    # b: intercept (typically negative, data-driven)
    b = pyro.sample("b", dist.Normal(torch.tensor(-5.0), torch.tensor(3.0)))

    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(1.5)))

    with pyro.plate("data", n):
        vwc_pct = vwc_obs if float(vwc_obs.max()) > 1.0 else vwc_obs * 100.0
        pred = delta_alpha_vwc_model_log(vwc_pct, a, b)
        model_uncertainty = 0.20 * torch.abs(pred)
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2 + model_uncertainty**2)
        pyro.sample("alpha_wet", dist.Normal(pred, total_std), obs=alpha_wet_obs)


def _sample_predictive_alpha(
    alpha_wet_obs: torch.Tensor,
    alpha_wet_std: torch.Tensor,
    obs_noise_samples: torch.Tensor,
) -> torch.Tensor:
    """Return [n_samples, N] noisy alpha by drawing from the predictive distribution.

    Each sample i uses its own obs_noise_scale[i], so the VWC intervals that
    result from inverting this matrix correctly capture BOTH parameter uncertainty
    AND observation noise — preventing overconfidence in well-fitting models.
    """
    n_s  = len(obs_noise_samples)
    n_obs = len(alpha_wet_obs)
    sigma = torch.sqrt(
        obs_noise_samples.reshape(-1, 1) ** 2
        + alpha_wet_std.reshape(1, -1) ** 2
    )  # [n_s, N]
    noise = torch.randn(n_s, n_obs, dtype=alpha_wet_obs.dtype)
    return (alpha_wet_obs.reshape(1, -1) + sigma * noise).clamp_min(0.0)  # [n_s, N]


def _load_alpha_pred_npy(csv_path: Path) -> Optional[np.ndarray]:
    """Load the sibling posterior-predictive alpha matrix for a CSV, if present.

    Looks for "<csv_stem>_predalpha.npy" next to csv_path (e.g.
    alpha_wet_vwc_test.csv -> alpha_wet_vwc_test_predalpha.npy), written by
    main_pipeline._build_and_save_predictive_alpha. Absence is the normal,
    backward-compatible case (older runs / non-log models).
    """
    csv_path = Path(csv_path)
    npy_path = csv_path.with_name(f"{csv_path.stem}_predalpha.npy")
    if not npy_path.exists():
        return None
    arr = np.load(npy_path)
    return arr


def _pair_predictive_samples(alpha_pred: torch.Tensor, *param_samples: torch.Tensor, seed: int):
    """Align an [n_a, N] predictive-alpha matrix with one or more [n_p] parameter
    sample vectors so they can be combined element-wise.

    If n_a == n_p, returns them unchanged (already paired 1:1 by construction).
    Otherwise subsamples BOTH sides independently to n = min(n_a, n_p) using a
    fixed-seed RNG (random indices, not a head truncation) — this avoids
    spuriously correlating the epistemic alpha draws with the (a, b) draws,
    while staying reproducible across runs.
    """
    n_a = alpha_pred.shape[0]
    n_p = len(param_samples[0])
    if n_a == n_p:
        return (alpha_pred,) + tuple(param_samples)
    n = min(n_a, n_p)
    g = torch.Generator().manual_seed(int(seed))
    idx_a = torch.randperm(n_a, generator=g)[:n]
    idx_p = torch.randperm(n_p, generator=g)[:n]
    return (alpha_pred[idx_a],) + tuple(p[idx_p] for p in param_samples)


def _picp_summary(vwc_true_pct: torch.Tensor, vwc_pred_samples_pct: torch.Tensor,
                  levels=(0.50, 0.80, 0.90, 0.95)) -> Dict[str, float]:
    """Raw (uncalibrated) PICP at each nominal level, plus mean 95% interval
    width in %VWC — used to print before/after comparisons when the
    posterior-predictive alpha propagation is enabled."""
    yt = vwc_true_pct.detach().cpu().numpy()
    out: Dict[str, float] = {}
    for conf in levels:
        lo_q, hi_q = (1.0 - conf) / 2.0, 1.0 - (1.0 - conf) / 2.0
        lo = torch.quantile(vwc_pred_samples_pct, lo_q, dim=0).detach().cpu().numpy()
        hi = torch.quantile(vwc_pred_samples_pct, hi_q, dim=0).detach().cpu().numpy()
        out[f"picp_{int(round(conf * 100))}"] = float(np.mean((yt >= lo) & (yt <= hi)))
        if abs(conf - 0.95) < 1e-9:
            out["width_95"] = float(np.mean(hi - lo))
    return out


def _print_picp_before_after(tag: str, before: Dict[str, float], after: Dict[str, float]) -> None:
    print(f"[VALIDATION][{tag}] Raw PICP before (level-mean std) -> after (posterior-predictive alpha):")
    for k in ("picp_50", "picp_80", "picp_90", "picp_95"):
        print(f"    {k}: {before[k]:.3f} -> {after[k]:.3f}")
    print(f"    mean 95% interval width (%VWC): {before['width_95']:.3f} -> {after['width_95']:.3f}")


def _plot_vwc_reliability_and_predictions(
    mu_cal, sigma_cal, y_cal,
    mu_test, sigma_test, y_test,
    report, figs_dir: Path, model_name: str,
) -> None:
    """Reliability diagram + predicted-vs-observed for VWC B3 recalibration."""
    from scipy.stats import norm as _norm
    from calibration import variance_recalibration

    nominals = [0.50, 0.80, 0.90, 0.95]
    eps = 1e-8

    # Orange curve: per-level recalibration — s_c tuned to each nominal coverage
    # so the curve tracks the diagonal at every point.
    raw_emp, var_emp, s_per_level = [], [], []
    for conf in nominals:
        z = _norm.ppf(0.5 + conf / 2.0)
        lo_r = mu_test - z * np.maximum(sigma_test, eps)
        hi_r = mu_test + z * np.maximum(sigma_test, eps)
        raw_emp.append(float(np.mean((y_test >= lo_r) & (y_test <= hi_r))))

        s_c = variance_recalibration(mu_cal, sigma_cal, y_cal, target_coverage=conf)
        s_per_level.append(s_c)
        lo_v = mu_test - z * s_c * np.maximum(sigma_test, eps)
        hi_v = mu_test + z * s_c * np.maximum(sigma_test, eps)
        var_emp.append(float(np.mean((y_test >= lo_v) & (y_test <= hi_v))))

    # ── Reliability diagram ────────────────────────────────────────────────
    plt.figure(figsize=(4.5, 4.5))
    plt.plot(nominals, nominals, "k--", linewidth=1.5, label="Perfect calibration")
    plt.plot(nominals, raw_emp, "o--", linewidth=1.5, label="Raw")
    plt.plot(nominals, var_emp, "s-",  linewidth=1.5,
             label="Per-level variance recal")
    plt.xlabel("Nominal coverage")
    plt.ylabel("Empirical coverage (test)")
    plt.title(f"{model_name.title()} VWC reliability")
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.xlim(0.45, 1.0); plt.ylim(0.0, 1.05)
    _savefig(figs_dir / f"b3_vwc_reliability_{model_name}.pdf")

    # ── Predicted vs observed (95%-level recal bars) ───────────────────────
    # Use the s tuned to 95 % specifically for the error-bar figure
    s_95 = s_per_level[nominals.index(0.95)]
    z95  = _norm.ppf(0.975)
    lo_v = mu_test - z95 * s_95 * np.maximum(sigma_test, eps)
    hi_v = mu_test + z95 * s_95 * np.maximum(sigma_test, eps)
    sort_idx = np.argsort(y_test)

    plt.figure(figsize=(5, 5))
    plt.errorbar(
        y_test[sort_idx], mu_test[sort_idx],
        yerr=[mu_test[sort_idx] - lo_v[sort_idx],
              hi_v[sort_idx]  - mu_test[sort_idx]],
        fmt="o", capsize=3, alpha=0.75, label=r"Pred $\pm$ 95% (recal)",
    )
    lo_all = min(float(y_test.min()), float(mu_test.min()))
    hi_all = max(float(y_test.max()), float(mu_test.max()))
    plt.plot([lo_all, hi_all], [lo_all, hi_all], "k--", linewidth=2, label="1:1")
    plt.xlabel(r"Observed VWC [\%]")
    plt.ylabel(r"Predicted VWC [\%]")
    plt.title(f"{model_name.title()}: pred vs obs\n(B3 VWC, 95% recal CI)")
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    _savefig(figs_dir / f"b3_vwc_pred_vs_obs_{model_name}.pdf")


def build_model_closure(model_name: str, tensors, porosity: float):
    vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors

    if model_name == "power":
        return lambda: model_vwc_attenuation_power(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    if model_name == "quadratic":
        return lambda: model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    if model_name == "log":
        return lambda: model_vwc_attenuation_log(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    raise ValueError(f"Unsupported model: {model_name}")


# =============================================================================
# Training helpers
# =============================================================================

def default_training_scheme(total_steps: int) -> List[Dict]:
    warm = max(1, int(total_steps * 0.25))
    main = max(1, int(total_steps * 0.60))
    fine = max(1, total_steps - warm - main)
    return [
        {"name": "warmup", "steps": warm, "lr_mult": 2.0, "clip_norm": 10.0},
        {"name": "main_fit", "steps": main, "lr_mult": 1.0, "clip_norm": 10.0},
        {"name": "fine_tune", "steps": fine, "lr_mult": 0.4, "clip_norm": 10.0},
    ]


def _run_svi_phase(svi: SVI, *, steps: int, verbose: bool, phase_name: str) -> List[float]:
    losses = []
    for step in range(steps):
        loss = float(svi.step())
        losses.append(loss)
        if verbose and ((step + 1) % max(1, steps // 4) == 0 or step == 0 or step + 1 == steps):
            window = losses[max(0, len(losses) - 100):]
            print(f"[{phase_name}] step {step+1:5d}/{steps:<5d} | ELBO: {loss:11.3f} | Avg(100): {np.mean(window):11.3f}")
    return losses


def fit_svi_model(
    df: pd.DataFrame,
    *,
    model_name: str,
    total_steps: int,
    lr: float,
    seed: int,
    porosity: float,
    training_scheme: str,
    svi_guide: str = "mean_field",
    verbose: bool,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()

    tensors = prepare_vwc_tensors(df, porosity=porosity, verbose=verbose)
    model_closure = build_model_closure(model_name, tensors, porosity)
    if svi_guide == "full_rank":
        from pyro.infer.autoguide import AutoMultivariateNormal
        guide = AutoMultivariateNormal(model_closure)
    else:
        guide = AutoNormal(model_closure)
    optimizer = ClippedAdam({"lr": lr, "clip_norm": 10.0})
    svi = SVI(model_closure, guide, optimizer, loss=Trace_ELBO())

    start = time.time()

    if training_scheme == "single":
        losses = _run_svi_phase(svi, steps=total_steps, verbose=verbose, phase_name=model_name.upper())
        phase_ranges = [{"name": "single", "start_step": 1, "end_step": len(losses), "lr": lr}]
    else:
        losses = []
        phase_ranges = []
        step0 = 0
        for phase in default_training_scheme(total_steps):
            phase_lr = lr * phase["lr_mult"]
            svi.optim = ClippedAdam({"lr": phase_lr, "clip_norm": phase.get("clip_norm", 10.0)})
            if verbose:
                print(f"[{model_name.upper()}] Starting phase: {phase['name']} | steps={phase['steps']} | lr={phase_lr:.6f}")
            phase_losses = _run_svi_phase(
                svi,
                steps=phase["steps"],
                verbose=verbose,
                phase_name=f"{model_name.upper()}-{phase['name']}",
            )
            losses.extend(phase_losses)
            phase_ranges.append(
                {
                    "name": phase["name"],
                    "start_step": step0 + 1,
                    "end_step": step0 + len(phase_losses),
                    "lr": phase_lr,
                }
            )
            step0 += len(phase_losses)

    timing = {"training_time": time.time() - start}
    train_info = {
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "phase_ranges": phase_ranges,
        "total_steps": len(losses),
        "timing": timing,
    }
    return guide, tensors, train_info, model_closure


def fit_mcmc_model(
    model_closure,
    *,
    num_samples: int,
    num_warmup: int,
    num_chains: int,
    seed: int,
    verbose: bool,
):
    """Sequential multi-chain MCMC via mcmc_utils.run_mcmc_sequential."""
    from mcmc_utils import run_mcmc_sequential, compute_chain_diagnostics, pool_samples

    t0 = time.time()
    stacked, chain_meta = run_mcmc_sequential(
        model_closure,
        num_chains=num_chains,
        num_samples=num_samples,
        num_warmup=num_warmup,
        max_tree_depth=10,
        base_seed=seed,
        verbose=verbose,
        stage_name="vwc",
    )
    diagnostics = compute_chain_diagnostics(stacked, chain_meta)
    pooled = pool_samples(stacked)
    timing = {
        "sampling_time":     time.time() - t0,
        "effective_samples": num_samples * num_chains,
        "num_chains":        num_chains,
        "chain_meta":        chain_meta,
        "mcmc_diagnostics":  diagnostics,
    }
    return pooled, timing


# =============================================================================
# Predictions
# =============================================================================

def predict_vwc_from_alpha_power(alpha_wet, k_samples, p_samples, porosity=DEFAULT_POROSITY):
    """
    Inverse power model: given α_dB, solve for VWC
    α_dB = 10 * p * log10(k * s)  =>  s = 10^(α_dB/(10*p)) / k
    """
    alpha_wet = _tensor(alpha_wet).reshape(1, -1)
    k = _tensor(k_samples).reshape(-1, 1).clamp_min(EPS)
    p = _tensor(p_samples).reshape(-1, 1).clamp_min(EPS)
    
    # s = 10^(α_dB/(10*p)) / k
    exponent = alpha_wet / (10.0 * p)
    s = torch.pow(10.0, exponent) / k
    s = s.clamp(min=0.0, max=1.0)
    
    # VWC = φ * s
    vwc = porosity * s
    return vwc.clamp(min=0.0, max=porosity)


def predict_alpha_from_vwc_power(vwc_true_pct, k_samples, p_samples, porosity=DEFAULT_POROSITY):
    """
    Forward power model: given VWC, predict α_dB
    α_dB = 10 * p * log10(k * s)
    """
    vwc_fraction = _tensor(vwc_true_pct) / 100.0
    k = _tensor(k_samples).reshape(-1, 1)
    p = _tensor(p_samples).reshape(-1, 1)
    return delta_alpha_vwc_model_power(vwc_fraction.reshape(1, -1), k, p, porosity)


def predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples, a1_samples, a2_samples, porosity=DEFAULT_POROSITY):
    vwc_fraction = _tensor(vwc_true_pct) / 100.0
    s = (vwc_fraction / porosity).clamp(min=0.0, max=1.0).reshape(1, -1)
    a0 = _tensor(a0_samples).reshape(-1, 1)
    a1 = _tensor(a1_samples).reshape(-1, 1)
    a2 = _tensor(a2_samples).reshape(-1, 1)
    return a0 + a1 * s + a2 * s**2


def predict_alpha_from_vwc_log(vwc_true_pct, a_samples, b_samples):
    """Forward log model: Δα = a·ln(VWC%) + b, clamped ≥ 0."""
    vwc_pct = _tensor(vwc_true_pct)
    a_s = _tensor(a_samples).reshape(-1, 1).clamp_min(EPS)
    b_s = _tensor(b_samples).reshape(-1, 1)
    return (a_s * torch.log(vwc_pct.reshape(1, -1).clamp_min(EPS)) + b_s).clamp_min(0.0)


def predict_vwc_from_alpha_log(alpha_wet, a_samples, b_samples):
    """Inverse log model: VWC% = exp((α − b) / a); returns VWC as fraction [0, 1].

    alpha_wet may be 1-D [N] (broadcast against n_samples) or 2-D [n_samples, N]
    (element-wise — each sample uses its own noisy alpha row).
    """
    alpha = _tensor(alpha_wet).clamp_min(0.0)
    if alpha.dim() == 1:
        alpha = alpha.reshape(1, -1)   # [1, N] → broadcasts to [n_s, N]
    a_s = _tensor(a_samples).reshape(-1, 1).clamp_min(EPS)
    b_s = _tensor(b_samples).reshape(-1, 1)
    vwc_pct = torch.exp((alpha - b_s) / a_s)
    return (vwc_pct / 100.0).clamp(min=0.0, max=1.0)


def predict_vwc_from_alpha_quadratic(alpha_wet, a0_samples, a1_samples, a2_samples, porosity=DEFAULT_POROSITY):
    alpha = _tensor(alpha_wet)
    if alpha.dim() == 1:
        alpha = alpha.reshape(1, -1)   # [1, N] → broadcasts; or [n_s, N] for noisy alpha
    a0 = _tensor(a0_samples).reshape(-1, 1)
    a1 = _tensor(a1_samples).reshape(-1, 1)
    a2 = _tensor(a2_samples).reshape(-1, 1)

    # Solve a2*s^2 + a1*s + (a0-alpha)=0
    disc = a1**2 - 4.0 * a2 * (a0 - alpha)
    disc = torch.clamp(disc, min=0.0)
    sqrt_disc = torch.sqrt(disc)
    denom = 2.0 * torch.where(torch.abs(a2) < EPS, torch.full_like(a2, EPS), a2)

    r1 = (-a1 + sqrt_disc) / denom
    r2 = (-a1 - sqrt_disc) / denom

    pred1 = a0 + a1 * r1 + a2 * r1**2
    pred2 = a0 + a1 * r2 + a2 * r2**2

    err1 = torch.abs(pred1 - alpha)
    err2 = torch.abs(pred2 - alpha)

    valid1 = (r1 >= 0.0) & (r1 <= 1.0)
    valid2 = (r2 >= 0.0) & (r2 <= 1.0)

    s = torch.where(
        valid1 & ~valid2,
        r1,
        torch.where(
            valid2 & ~valid1,
            r2,
            torch.where(err1 <= err2, r1, r2),
        ),
    )

    linear_mask = torch.abs(a2) < 1e-5
    s_linear = ((alpha - a0) / torch.where(torch.abs(a1) < EPS, torch.full_like(a1, EPS), a1)).clamp(min=0.0, max=1.0)
    s = torch.where(linear_mask, s_linear, s)

    return (porosity * s).clamp(min=0.0, max=porosity)


# =============================================================================
# Posterior utilities
# =============================================================================

def svi_parameter_samples(guide, model_closure, *, num_samples: int, return_sites: List[str]):
    predictive = Predictive(model_closure, guide=guide, num_samples=num_samples, return_sites=return_sites)
    draws = predictive()
    return {k: v.detach().cpu() for k, v in draws.items()}


def save_estimator_payload(path: Path, *, model_name: str, parameters: Dict, posterior: Dict, metrics: Dict, porosity: float):
    payload = {
        "model_type": model_name,
        "parameters": parameters,
        "posterior": posterior,
        "metrics": metrics,
        "porosity": porosity,
    }
    torch.save(payload, path)


# =============================================================================
# Plots
# =============================================================================

def plot_training_curve(losses: List[float], out_path: Path, phase_ranges: Optional[List[Dict]] = None, title_suffix: str = ""):
    plt.figure(figsize=(6, 4))
    plt.plot(losses, linewidth=1.5)
    if phase_ranges:
        for phase in phase_ranges:
            plt.axvline(phase["end_step"], linestyle="--", alpha=0.3)
    plt.xlabel("Step")
    plt.ylabel("ELBO")
    plt.title(f"Training Curve{title_suffix}")
    plt.grid(True, alpha=0.3)
    _savefig(out_path)


def plot_vwc_predictions_vs_observations(
    vwc_true,
    vwc_pred,
    out_path,
    vwc_lower=None,
    vwc_upper=None,
    title="VWC Predictions vs Observations",
):
    x = _tensor(vwc_true).detach().cpu().numpy()
    y = _tensor(vwc_pred).detach().cpu().numpy()

    plt.figure(figsize=(6, 6))

    # Sort by x values to connect dots properly
    sort_indices = np.argsort(x)
    x_sorted = x[sort_indices]
    y_sorted = y[sort_indices]

    # Plot predictions in red with line connecting dots
    plt.plot(x_sorted, y_sorted, 'ro-', linewidth=3, markersize=6, alpha=0.8)

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    plt.plot([lo, hi], [lo, hi], "k--", linewidth=3, label="1:1 Prediction")

    mae = np.mean(np.abs(y - x))
    rmse = np.sqrt(np.mean((y - x) ** 2))
    denom = np.sum((x - np.mean(x)) ** 2)
    r2 = 1.0 - np.sum((x - y) ** 2) / denom if denom > 0 else np.nan

    plt.xlabel(r"Observed VWC [\%]")
    plt.ylabel(r"Predicted VWC [\%]")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    _savefig(out_path)


def plot_parameter_posteriors(parameter_sets: Dict[str, torch.Tensor], out_path: Path, title: str):
    n = len(parameter_sets)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5))
    if n == 1:
        axes = [axes]

    for ax, (name, vals) in zip(axes, parameter_sets.items()):
        arr = _tensor(vals).detach().cpu().numpy().ravel()
        ax.hist(arr, bins=40, density=True, alpha=0.7)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    _savefig(out_path)


def plot_model_fit_comparison(
    vwc_true_pct,
    alpha_wet_obs,
    alpha_pred_svi_samples=None,
    alpha_pred_mcmc_samples=None,
    out_path=None,
    title="Model fit comparison",
    s_scale_recal: Optional[float] = None,
    picp_raw: Optional[float] = None,
    picp_recal: Optional[float] = None,
):
    """Delta-alpha vs VWC curve.

    If s_scale_recal is provided, overlays a variance-recalibrated 95 % band on
    top of the existing raw SVI / MCMC bands and annotates PICPs in the legend.
    """
    plt.figure(figsize=(6, 4))

    x = np.asarray(_tensor(vwc_true_pct).detach().cpu().numpy())
    y = np.asarray(_tensor(alpha_wet_obs).detach().cpu().numpy())

    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]

    plt.scatter(x_sorted, y_sorted, s=80, alpha=0.9, color='#2c3e50', edgecolors='white',
                linewidth=2, zorder=5, label=r"$\Delta \alpha$ (obs)")

    if alpha_pred_svi_samples is not None:
        svi = _tensor(alpha_pred_svi_samples).detach().cpu().numpy()
        svi = svi[:, order]
        svi_mean  = np.mean(svi, axis=0)
        svi_lo    = np.quantile(svi, 0.05, axis=0)
        svi_hi    = np.quantile(svi, 0.95, axis=0)
        svi_sigma = np.std(svi, axis=0)
        plt.plot(x_sorted, svi_mean, linewidth=2, label="SVI mean")
        raw_label = (r"SVI 90\% CI" if picp_raw is None
                     else fr"SVI 90\% CI (PICP={picp_raw:.2f})")
        plt.fill_between(x_sorted, svi_lo, svi_hi, alpha=0.20, label=raw_label)

        # ── Variance-recalibrated 95 % band (C3) ──────────────────────────
        if s_scale_recal is not None:
            from scipy.stats import norm as _norm_c3
            z95 = _norm_c3.ppf(0.975)
            eps = 1e-8
            lo_recal = svi_mean - z95 * s_scale_recal * np.maximum(svi_sigma, eps)
            hi_recal = svi_mean + z95 * s_scale_recal * np.maximum(svi_sigma, eps)
            recal_label = (f"SVI 95% recal (s={s_scale_recal:.2f})" if picp_recal is None
                           else f"SVI 95% recal, s={s_scale_recal:.2f} (PICP={picp_recal:.2f})")
            plt.fill_between(x_sorted, lo_recal, hi_recal, alpha=0.15,
                             color='#27ae60', zorder=-1, label=recal_label)

    if alpha_pred_mcmc_samples is not None:
        mcmc = _tensor(alpha_pred_mcmc_samples).detach().cpu().numpy()
        mcmc = mcmc[:, order]
        mcmc_mean = np.mean(mcmc, axis=0)
        mcmc_lo   = np.quantile(mcmc, 0.05, axis=0)
        mcmc_hi   = np.quantile(mcmc, 0.95, axis=0)
        plt.plot(x_sorted, mcmc_mean, linewidth=2.5, linestyle="--",
                 color='#8B0000', alpha=0.7, zorder=2, label="MCMC mean")
        plt.fill_between(x_sorted, mcmc_lo, mcmc_hi, alpha=0.12,
                         color='#8B0000', zorder=0, label=r"MCMC 90\% CI")

    plt.xlabel(r"VWC [\%]")
    plt.ylabel(r"$\Delta \alpha (VWC)$ [Np/m]")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    _savefig(out_path)


# =============================================================================
# Results helpers
# =============================================================================

def make_power_results_dict(
    guide,
    train_info,
    model_closure,
    *,
    k_samples_svi,
    p_samples_svi,
    vwc_pred_svi,
    vwc_pred_svi_samples,
    vwc_pred_svi_lower,
    vwc_pred_svi_upper,
    alpha_pred_svi_samples,
    metrics_svi,
    mcmc_bundle,
    metrics_mcmc,
):
    return {
        "svi": {
            "guide": guide,
            "train_info": train_info,
            "model_closure": model_closure,
            "k_samples": k_samples_svi,
            "p_samples": p_samples_svi,
            "vwc_pred": vwc_pred_svi,
            "vwc_pred_samples": vwc_pred_svi_samples,
            "vwc_pred_lower": vwc_pred_svi_lower,
            "vwc_pred_upper": vwc_pred_svi_upper,
            "alpha_pred_samples": alpha_pred_svi_samples,
            "metrics": metrics_svi,
        },
        "mcmc": mcmc_bundle,
        "mcmc_metrics": metrics_mcmc,
    }


def make_quadratic_results_dict(
    guide,
    train_info,
    model_closure,
    *,
    a0_samples_svi,
    a1_samples_svi,
    a2_samples_svi,
    vwc_pred_svi,
    vwc_pred_svi_samples,
    vwc_pred_svi_lower,
    vwc_pred_svi_upper,
    alpha_pred_svi_samples,
    metrics_svi,
    mcmc_bundle,
    metrics_mcmc,
):
    return {
        "svi": {
            "guide": guide,
            "train_info": train_info,
            "model_closure": model_closure,
            "a0_samples": a0_samples_svi,
            "a1_samples": a1_samples_svi,
            "a2_samples": a2_samples_svi,
            "vwc_pred": vwc_pred_svi,
            "vwc_pred_samples": vwc_pred_svi_samples,
            "vwc_pred_lower": vwc_pred_svi_lower,
            "vwc_pred_upper": vwc_pred_svi_upper,
            "alpha_pred_samples": alpha_pred_svi_samples,
            "metrics": metrics_svi,
        },
        "mcmc": mcmc_bundle,
        "mcmc_metrics": metrics_mcmc,
    }

def make_log_results_dict(
    guide,
    train_info,
    model_closure,
    *,
    a_samples_svi,
    b_samples_svi,
    vwc_pred_svi,
    vwc_pred_svi_samples,
    vwc_pred_svi_lower,
    vwc_pred_svi_upper,
    alpha_pred_svi_samples,
    metrics_svi,
    mcmc_bundle,
    metrics_mcmc,
):
    return {
        "svi": {
            "guide": guide,
            "train_info": train_info,
            "model_closure": model_closure,
            "a_samples": a_samples_svi,
            "b_samples": b_samples_svi,
            "vwc_pred": vwc_pred_svi,
            "vwc_pred_samples": vwc_pred_svi_samples,
            "vwc_pred_lower": vwc_pred_svi_lower,
            "vwc_pred_upper": vwc_pred_svi_upper,
            "alpha_pred_samples": alpha_pred_svi_samples,
            "metrics": metrics_svi,
        },
        "mcmc": mcmc_bundle,
        "mcmc_metrics": metrics_mcmc,
    }


def calculate_calibration_metrics(true_values, pred_samples, confidence_level=0.9):
    """Calculate uncertainty calibration metrics"""
    true_values = _tensor(true_values).detach().cpu().numpy()
    pred_samples = _tensor(pred_samples).detach().cpu().numpy()
    
    # Calculate prediction intervals
    alpha = 1 - confidence_level
    lower_quantile = alpha / 2
    upper_quantile = 1 - alpha / 2
    
    pred_lower = np.quantile(pred_samples, lower_quantile, axis=0)
    pred_upper = np.quantile(pred_samples, upper_quantile, axis=0)
    pred_mean = np.mean(pred_samples, axis=0)
    pred_std = np.std(pred_samples, axis=0)
    
    # PICP - Prediction Interval Coverage Probability
    coverage = np.mean((true_values >= pred_lower) & (true_values <= pred_upper))
    picp = float(coverage)
    
    # MPIW - Mean Prediction Interval Width
    mpiw = float(np.mean(pred_upper - pred_lower))
    
    # NLPD - Negative Log Predictive Density (assuming Gaussian)
    # For each true value, calculate the log probability under the predictive distribution
    nlpd_values = []
    for i in range(len(true_values)):
        if pred_std[i] > 1e-8:  # Avoid division by zero
            log_prob = -0.5 * np.log(2 * np.pi * pred_std[i]**2) - 0.5 * ((true_values[i] - pred_mean[i]) / pred_std[i])**2
            nlpd_values.append(-log_prob)  # Negative log probability
        else:
            nlpd_values.append(float('inf'))  # Perfect prediction, but numerical issues
    
    nlpd = float(np.mean(nlpd_values))
    
    # Calibration error - how far is PICP from expected coverage
    calibration_error = abs(picp - confidence_level)
    
    return {
        "picp": picp,
        "expected_coverage": confidence_level,
        "calibration_error": calibration_error,
        "mpiw": mpiw,
        "nlpd": nlpd,
    }

def evaluate_model_on_test_data(
    model_name: str,
    guide,
    model_closure,
    test_df: pd.DataFrame,
    porosity: float,
    prediction_samples: int,
    mcmc_bundle=None,
    verbose: bool = True,
    alpha_pred_samples: Optional[np.ndarray] = None,
):
    """Evaluate trained model on test dataset using both SVI and MCMC.

    alpha_pred_samples: optional [n_samples, N] posterior-PREDICTIVE alpha
    matrix (Stage-2 latent posterior ⊕ observation noise), row-aligned with
    test_df. When provided AND model_name == "log", this is used directly as
    the noisy-alpha matrix for both SVI and MCMC (bypassing
    _sample_predictive_alpha). Absent -> identical old behavior.
    """
    if verbose:
        print(f"\n[VALIDATION] Evaluating {model_name.upper()} model on test data...")
    
    # Prepare test tensors
    test_tensors = prepare_vwc_tensors(test_df, porosity=porosity, verbose=False)
    vwc_test_obs, alpha_wet_test_obs, alpha_wet_test_std, _ = test_tensors
    vwc_test_pct = vwc_test_obs
    
    # Initialize results dictionary
    test_results = {
        "vwc_true": vwc_test_pct,
        "alpha_true": alpha_wet_test_obs,
        "svi": None,
        "mcmc": None,
    }
    
    # === SVI VALIDATION ===
    if verbose:
        print(f"[VALIDATION] Running SVI validation...")
    
    if model_name == "power":
        # Sample parameters from trained SVI model
        test_draws = svi_parameter_samples(
            guide,
            model_closure,
            num_samples=prediction_samples,
            return_sites=["k", "p", "p_raw"],
        )
        k_samples_svi = test_draws["k"]
        p_samples_svi = test_draws.get("p")
        if p_samples_svi is None:
            p_samples_svi = 1.0 + torch.nn.functional.softplus(test_draws["p_raw"])
        
        # Make SVI predictions on test data
        vwc_pred_test_samples_svi = predict_vwc_from_alpha_power(
            alpha_wet_test_obs, k_samples_svi, p_samples_svi, porosity
        ) * 100.0
        alpha_pred_test_samples_svi = predict_alpha_from_vwc_power(
            vwc_test_pct, k_samples_svi, p_samples_svi, porosity
        )
        
        svi_params = {
            "k_mean": float(k_samples_svi.mean()),
            "k_std": float(k_samples_svi.std()),
            "p_mean": float(p_samples_svi.mean()),
            "p_std": float(p_samples_svi.std()),
        }
        
    elif model_name == "quadratic":
        # Sample parameters from trained SVI model
        test_draws = svi_parameter_samples(
            guide,
            model_closure,
            num_samples=prediction_samples,
            return_sites=["a0", "a1", "a2_raw", "a2", "obs_noise_scale"],
        )
        a0_samples_svi = test_draws["a0"]
        a1_samples_svi = test_draws["a1"]
        a2_samples_svi = test_draws.get("a2")
        if a2_samples_svi is None:
            a2_samples_svi = -torch.nn.functional.softplus(test_draws["a2_raw"])

        # Propagate obs noise → prevents overconfidence
        alpha_noisy_t = _sample_predictive_alpha(alpha_wet_test_obs, alpha_wet_test_std, test_draws["obs_noise_scale"])
        vwc_pred_test_samples_svi = predict_vwc_from_alpha_quadratic(
            alpha_noisy_t, a0_samples_svi, a1_samples_svi, a2_samples_svi, porosity
        ) * 100.0
        alpha_pred_test_samples_svi = predict_alpha_from_vwc_quadratic(
            vwc_test_pct, a0_samples_svi, a1_samples_svi, a2_samples_svi, porosity
        )
        
        svi_params = {
            "a0_mean": float(a0_samples_svi.mean()),
            "a0_std": float(a0_samples_svi.std()),
            "a1_mean": float(a1_samples_svi.mean()),
            "a1_std": float(a1_samples_svi.std()),
            "a2_mean": float(a2_samples_svi.mean()),
            "a2_std": float(a2_samples_svi.std()),
        }

    elif model_name == "log":
        test_draws = svi_parameter_samples(
            guide,
            model_closure,
            num_samples=prediction_samples,
            return_sites=["a", "b", "obs_noise_scale"],
        )
        a_samples_svi = test_draws["a"]
        b_samples_svi = test_draws["b"]

        if alpha_pred_samples is not None:
            # Posterior-PREDICTIVE alpha samples already encode Stage-2's
            # latent posterior ⊕ observation noise — use directly, paired
            # 1:1 (after alignment) with the Stage-3 (a, b) draws.
            alpha_noisy_t_l, a_used_svi, b_used_svi = _pair_predictive_samples(
                _tensor(alpha_pred_samples), a_samples_svi, b_samples_svi, seed=20260601
            )
            if verbose:
                _alpha_noisy_old = _sample_predictive_alpha(alpha_wet_test_obs, alpha_wet_test_std, test_draws["obs_noise_scale"])
                _vwc_old = predict_vwc_from_alpha_log(_alpha_noisy_old, a_samples_svi, b_samples_svi) * 100.0
                _vwc_new = predict_vwc_from_alpha_log(alpha_noisy_t_l, a_used_svi, b_used_svi) * 100.0
                _print_picp_before_after("LOG-SVI", _picp_summary(vwc_test_pct, _vwc_old), _picp_summary(vwc_test_pct, _vwc_new))
        else:
            alpha_noisy_t_l = _sample_predictive_alpha(alpha_wet_test_obs, alpha_wet_test_std, test_draws["obs_noise_scale"])
            a_used_svi, b_used_svi = a_samples_svi, b_samples_svi

        vwc_pred_test_samples_svi = predict_vwc_from_alpha_log(
            alpha_noisy_t_l, a_used_svi, b_used_svi
        ) * 100.0
        alpha_pred_test_samples_svi = predict_alpha_from_vwc_log(
            vwc_test_pct, a_used_svi, b_used_svi
        )
        svi_params = {
            "a_mean": float(a_samples_svi.mean()),
            "a_std":  float(a_samples_svi.std()),
            "b_mean": float(b_samples_svi.mean()),
            "b_std":  float(b_samples_svi.std()),
        }

    # Calculate SVI test metrics
    vwc_pred_test_svi = vwc_pred_test_samples_svi.mean(dim=0)
    vwc_pred_test_lower_svi = torch.quantile(vwc_pred_test_samples_svi, 0.05, dim=0)
    vwc_pred_test_upper_svi = torch.quantile(vwc_pred_test_samples_svi, 0.95, dim=0)
    alpha_pred_test_svi = alpha_pred_test_samples_svi.mean(dim=0)
    
    svi_metrics = {
        "vwc_mae": float(torch.mean(torch.abs(vwc_pred_test_svi - vwc_test_pct))),
        "vwc_rmse": float(torch.sqrt(torch.mean((vwc_pred_test_svi - vwc_test_pct) ** 2))),
        "vwc_mean_ci90_width": float(torch.mean(vwc_pred_test_upper_svi - vwc_pred_test_lower_svi)),
        "alpha_mae": float(torch.mean(torch.abs(alpha_pred_test_svi - alpha_wet_test_obs))),
        "alpha_rmse": float(torch.sqrt(torch.mean((alpha_pred_test_svi - alpha_wet_test_obs) ** 2))),
        "test_data_points": len(test_df),
    }

    # Add calibration metrics for SVI
    svi_calibration = calculate_calibration_metrics(
        vwc_test_pct, vwc_pred_test_samples_svi, confidence_level=0.9
    )
    svi_metrics.update({
        f"picp_90": svi_calibration["picp"],
        f"calibration_error_90": svi_calibration["calibration_error"],
        f"mpiw_90": svi_calibration["mpiw"],
        f"nlpd": svi_calibration["nlpd"],
    })
    
    # Also add 95% CI metrics
    svi_calibration_95 = calculate_calibration_metrics(
        vwc_test_pct, vwc_pred_test_samples_svi, confidence_level=0.95
    )
    svi_metrics.update({
        f"picp_95": svi_calibration_95["picp"],
        f"calibration_error_95": svi_calibration_95["calibration_error"],
        f"mpiw_95": svi_calibration_95["mpiw"],
    })
    
    # Calculate R² for SVI predictions
    vwc_test_np = vwc_test_pct.detach().cpu().numpy()
    vwc_pred_test_svi_np = vwc_pred_test_svi.detach().cpu().numpy()
    vwc_mean = np.mean(vwc_test_np)
    ss_res = np.sum((vwc_test_np - vwc_pred_test_svi_np) ** 2)
    ss_tot = np.sum((vwc_test_np - vwc_mean) ** 2)
    svi_metrics["vwc_r2"] = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else np.nan

    alpha_test_np = alpha_wet_test_obs.detach().cpu().numpy()
    alpha_pred_test_svi_np = alpha_pred_test_svi.detach().cpu().numpy()
    alpha_mean = np.mean(alpha_test_np)
    ss_res_alpha = np.sum((alpha_test_np - alpha_pred_test_svi_np) ** 2)
    ss_tot_alpha = np.sum((alpha_test_np - alpha_mean) ** 2)
    svi_metrics["alpha_r2"] = float(1 - (ss_res_alpha / ss_tot_alpha)) if ss_tot_alpha > 0 else np.nan

    # Bootstrap confidence intervals (add to existing metrics without replacing them)
    try:
        from metrics_utils import bootstrap_metric_cis
        _boot_svi = bootstrap_metric_cis(
            vwc_test_np, vwc_pred_test_svi_np,
            vwc_pred_test_samples_svi.numpy(),
            n_boot=2000, seed=42,
        )
        svi_metrics.update({
            "N_test":        _boot_svi["N_test"],
            "vwc_units":     "pct_vwc",
            "mae_ci95":      _boot_svi["mae_ci95"],
            "rmse_ci95":     _boot_svi["rmse_ci95"],
            "r2_ci95":       _boot_svi["r2_ci95"],
            "picp_50":       _boot_svi.get("picp_50"),
            "picp_50_ci95":  _boot_svi.get("picp_50_ci95"),
            "picp_80":       _boot_svi.get("picp_80"),
            "picp_80_ci95":  _boot_svi.get("picp_80_ci95"),
            "picp_90_ci95":  _boot_svi.get("picp_90_ci95"),
            "picp_95_ci95":  _boot_svi.get("picp_95_ci95"),
            "nlpd_ci95":     _boot_svi.get("nlpd_ci95"),
            "bootstrap_n_resamples": 2000,
            "eval_mode":     "pooled_interpolation",
        })
    except Exception as _be:
        svi_metrics["bootstrap_error"] = str(_be)
    
    test_results["svi"] = {
        "metrics": svi_metrics,
        "parameters": svi_params,
        "vwc_pred": vwc_pred_test_svi,
        "vwc_pred_samples": vwc_pred_test_samples_svi,
        "vwc_pred_lower": vwc_pred_test_lower_svi,
        "vwc_pred_upper": vwc_pred_test_upper_svi,
        "alpha_pred": alpha_pred_test_svi,
        "alpha_pred_samples": alpha_pred_test_samples_svi,
    }
    
    if verbose:
        print(f"[VALIDATION] SVI Test VWC RMSE: {svi_metrics['vwc_rmse']:.3f}%")
        print(f"[VALIDATION] SVI Test VWC R²: {svi_metrics['vwc_r2']:.3f}")
        print(f"[VALIDATION] SVI Test Alpha RMSE: {svi_metrics['alpha_rmse']:.4f} Np/m")
        print(f"[VALIDATION] SVI Test Alpha R²: {svi_metrics['alpha_r2']:.3f}")
    
    # === MCMC VALIDATION ===
    if mcmc_bundle is not None:
        if verbose:
            print(f"[VALIDATION] Running MCMC validation...")
        
        if model_name == "power":
            k_samples_mcmc = mcmc_bundle["k_samples"]
            p_samples_mcmc = mcmc_bundle["p_samples"]
            
            # Make MCMC predictions on test data
            vwc_pred_test_samples_mcmc = predict_vwc_from_alpha_power(
                alpha_wet_test_obs, k_samples_mcmc, p_samples_mcmc, porosity
            ) * 100.0
            alpha_pred_test_samples_mcmc = predict_alpha_from_vwc_power(
                vwc_test_pct, k_samples_mcmc, p_samples_mcmc, porosity
            )
            
            mcmc_params = {
                "k_mean": float(k_samples_mcmc.mean()),
                "k_std": float(k_samples_mcmc.std()),
                "p_mean": float(p_samples_mcmc.mean()),
                "p_std": float(p_samples_mcmc.std()),
            }
            
        elif model_name == "quadratic":
            a0_samples_mcmc = mcmc_bundle["a0_samples"]
            a1_samples_mcmc = mcmc_bundle["a1_samples"]
            a2_samples_mcmc = mcmc_bundle["a2_samples"]
            _ons_mc_q = mcmc_bundle.get("obs_noise_samples", torch.ones(len(a1_samples_mcmc)) * 0.5)
            alpha_noisy_mc_q = _sample_predictive_alpha(alpha_wet_test_obs, alpha_wet_test_std, _ons_mc_q)
            vwc_pred_test_samples_mcmc = predict_vwc_from_alpha_quadratic(
                alpha_noisy_mc_q, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, porosity
            ) * 100.0
            alpha_pred_test_samples_mcmc = predict_alpha_from_vwc_quadratic(
                vwc_test_pct, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, porosity
            )
            
            mcmc_params = {
                "a0_mean": float(a0_samples_mcmc.mean()),
                "a0_std": float(a0_samples_mcmc.std()),
                "a1_mean": float(a1_samples_mcmc.mean()),
                "a1_std": float(a1_samples_mcmc.std()),
                "a2_mean": float(a2_samples_mcmc.mean()),
                "a2_std": float(a2_samples_mcmc.std()),
            }

        elif model_name == "log":
            a_samples_mcmc = mcmc_bundle["a_samples"]
            b_samples_mcmc = mcmc_bundle["b_samples"]

            if alpha_pred_samples is not None:
                alpha_noisy_mc_tl, a_used_mcmc, b_used_mcmc = _pair_predictive_samples(
                    _tensor(alpha_pred_samples), a_samples_mcmc, b_samples_mcmc, seed=20260602
                )
                if verbose:
                    _ons_mc_tl_old = mcmc_bundle.get("obs_noise_samples", torch.ones(len(a_samples_mcmc)) * 0.5)
                    _alpha_noisy_old_mc = _sample_predictive_alpha(alpha_wet_test_obs, alpha_wet_test_std, _ons_mc_tl_old)
                    _vwc_old_mc = predict_vwc_from_alpha_log(_alpha_noisy_old_mc, a_samples_mcmc, b_samples_mcmc) * 100.0
                    _vwc_new_mc = predict_vwc_from_alpha_log(alpha_noisy_mc_tl, a_used_mcmc, b_used_mcmc) * 100.0
                    _print_picp_before_after("LOG-MCMC", _picp_summary(vwc_test_pct, _vwc_old_mc), _picp_summary(vwc_test_pct, _vwc_new_mc))
            else:
                _ons_mc_tl = mcmc_bundle.get("obs_noise_samples", torch.ones(len(a_samples_mcmc)) * 0.5)
                alpha_noisy_mc_tl = _sample_predictive_alpha(alpha_wet_test_obs, alpha_wet_test_std, _ons_mc_tl)
                a_used_mcmc, b_used_mcmc = a_samples_mcmc, b_samples_mcmc

            vwc_pred_test_samples_mcmc = predict_vwc_from_alpha_log(
                alpha_noisy_mc_tl, a_used_mcmc, b_used_mcmc
            ) * 100.0
            alpha_pred_test_samples_mcmc = predict_alpha_from_vwc_log(
                vwc_test_pct, a_used_mcmc, b_used_mcmc
            )
            mcmc_params = {
                "a_mean": float(a_samples_mcmc.mean()),
                "a_std":  float(a_samples_mcmc.std()),
                "b_mean": float(b_samples_mcmc.mean()),
                "b_std":  float(b_samples_mcmc.std()),
            }

        # Calculate MCMC test metrics
        vwc_pred_test_mcmc = vwc_pred_test_samples_mcmc.mean(dim=0)
        vwc_pred_test_lower_mcmc = torch.quantile(vwc_pred_test_samples_mcmc, 0.05, dim=0)
        vwc_pred_test_upper_mcmc = torch.quantile(vwc_pred_test_samples_mcmc, 0.95, dim=0)
        alpha_pred_test_mcmc = alpha_pred_test_samples_mcmc.mean(dim=0)
        
        mcmc_metrics = {
            "vwc_mae": float(torch.mean(torch.abs(vwc_pred_test_mcmc - vwc_test_pct))),
            "vwc_rmse": float(torch.sqrt(torch.mean((vwc_pred_test_mcmc - vwc_test_pct) ** 2))),
            "vwc_mean_ci90_width": float(torch.mean(vwc_pred_test_upper_mcmc - vwc_pred_test_lower_mcmc)),
            "alpha_mae": float(torch.mean(torch.abs(alpha_pred_test_mcmc - alpha_wet_test_obs))),
            "alpha_rmse": float(torch.sqrt(torch.mean((alpha_pred_test_mcmc - alpha_wet_test_obs) ** 2))),
            "test_data_points": len(test_df),
        }

        mcmc_calibration = calculate_calibration_metrics(
            vwc_test_pct, vwc_pred_test_samples_mcmc, confidence_level=0.9
        )
        mcmc_metrics.update({
            f"picp_90": mcmc_calibration["picp"],
            f"calibration_error_90": mcmc_calibration["calibration_error"],
            f"mpiw_90": mcmc_calibration["mpiw"],
            f"nlpd": mcmc_calibration["nlpd"],
        })
        
        # Also add 95% CI metrics
        mcmc_calibration_95 = calculate_calibration_metrics(
            vwc_test_pct, vwc_pred_test_samples_mcmc, confidence_level=0.95
        )
        mcmc_metrics.update({
            f"picp_95": mcmc_calibration_95["picp"],
            f"calibration_error_95": mcmc_calibration_95["calibration_error"],
            f"mpiw_95": mcmc_calibration_95["mpiw"],
        })
        
        # Calculate R² for MCMC predictions
        vwc_pred_test_mcmc_np = vwc_pred_test_mcmc.detach().cpu().numpy()
        ss_res_mcmc = np.sum((vwc_test_np - vwc_pred_test_mcmc_np) ** 2)
        mcmc_metrics["vwc_r2"] = float(1 - (ss_res_mcmc / ss_tot)) if ss_tot > 0 else np.nan

        alpha_pred_test_mcmc_np = alpha_pred_test_mcmc.detach().cpu().numpy()
        ss_res_alpha_mcmc = np.sum((alpha_test_np - alpha_pred_test_mcmc_np) ** 2)
        mcmc_metrics["alpha_r2"] = float(1 - (ss_res_alpha_mcmc / ss_tot_alpha)) if ss_tot_alpha > 0 else np.nan

        try:
            from metrics_utils import bootstrap_metric_cis
            _boot_mc = bootstrap_metric_cis(
                vwc_test_np, vwc_pred_test_mcmc_np,
                vwc_pred_test_samples_mcmc.numpy(),
                n_boot=2000, seed=42,
            )
            mcmc_metrics.update({
                "N_test":        _boot_mc["N_test"],
                "vwc_units":     "pct_vwc",
                "mae_ci95":      _boot_mc["mae_ci95"],
                "rmse_ci95":     _boot_mc["rmse_ci95"],
                "r2_ci95":       _boot_mc["r2_ci95"],
                "picp_50":       _boot_mc.get("picp_50"),
                "picp_50_ci95":  _boot_mc.get("picp_50_ci95"),
                "picp_80":       _boot_mc.get("picp_80"),
                "picp_80_ci95":  _boot_mc.get("picp_80_ci95"),
                "picp_90_ci95":  _boot_mc.get("picp_90_ci95"),
                "picp_95_ci95":  _boot_mc.get("picp_95_ci95"),
                "nlpd_ci95":     _boot_mc.get("nlpd_ci95"),
                "bootstrap_n_resamples": 2000,
                "eval_mode":     "pooled_interpolation",
            })
        except Exception as _be:
            mcmc_metrics["bootstrap_error"] = str(_be)
        
        test_results["mcmc"] = {
            "metrics": mcmc_metrics,
            "parameters": mcmc_params,
            "vwc_pred": vwc_pred_test_mcmc,
            "vwc_pred_samples": vwc_pred_test_samples_mcmc,
            "vwc_pred_lower": vwc_pred_test_lower_mcmc,
            "vwc_pred_upper": vwc_pred_test_upper_mcmc,
            "alpha_pred": alpha_pred_test_mcmc,
            "alpha_pred_samples": alpha_pred_test_samples_mcmc,
        }
        
        if verbose:
            print(f"[VALIDATION] MCMC Test VWC RMSE: {mcmc_metrics['vwc_rmse']:.3f}%")
            print(f"[VALIDATION] MCMC Test VWC R²: {mcmc_metrics['vwc_r2']:.3f}")
            print(f"[VALIDATION] MCMC Test PICP (90%): {mcmc_metrics['picp_90']:.3f}")
            print(f"[VALIDATION] MCMC Test NLPD: {mcmc_metrics['nlpd']:.3f}")
            if "alpha_rmse" in mcmc_metrics:
                print(f"[VALIDATION] MCMC Test Alpha RMSE: {mcmc_metrics['alpha_rmse']:.4f} Np/m")
                print(f"[VALIDATION] MCMC Test Alpha R²: {mcmc_metrics['alpha_r2']:.3f}")
    
    return test_results

def plot_validation_results(
    model_name: str,
    test_results: Dict,
    out_dir: Path,
    verbose: bool = True,
):
    """Generate validation plots for both SVI and MCMC"""
    if verbose:
        print(f"[VALIDATION] Generating validation plots for {model_name}...")
    
    val_dir = out_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot SVI validation results
    if test_results["svi"] is not None:
        # VWC predictions vs observations for SVI
        plot_vwc_predictions_vs_observations(
            test_results["vwc_true"],
            test_results["svi"]["vwc_pred"],
            val_dir / f"test_vwc_predictions_vs_observations_{model_name}_svi.pdf",
            test_results["svi"].get("vwc_pred_lower"),
            test_results["svi"].get("vwc_pred_upper"),
            title=f"{model_name.title()} SVI Test VWC Predictions",
        )
        
        # Alpha model fit for SVI
        plot_model_fit_comparison(
            test_results["vwc_true"],
            test_results["alpha_true"],
            alpha_pred_svi_samples=test_results["svi"]["alpha_pred_samples"],
            alpha_pred_mcmc_samples=None,
            out_path=val_dir / f"test_alpha_fit_{model_name}_svi.pdf",
            title=f"{model_name.title()} SVI Test Alpha Predictions",
        )
    
    # Plot MCMC validation results
    if test_results["mcmc"] is not None:
        # VWC predictions vs observations for MCMC
        plot_vwc_predictions_vs_observations(
            test_results["vwc_true"],
            test_results["mcmc"]["vwc_pred"],
            val_dir / f"test_vwc_predictions_vs_observations_{model_name}_mcmc.pdf",
            test_results["mcmc"].get("vwc_pred_lower"),
            test_results["mcmc"].get("vwc_pred_upper"),
            title=f"{model_name.title()} MCMC Test VWC Predictions",
        )
        
        # Alpha model fit for MCMC
        plot_model_fit_comparison(
            test_results["vwc_true"],
            test_results["alpha_true"],
            alpha_pred_svi_samples=None,
            alpha_pred_mcmc_samples=test_results["mcmc"]["alpha_pred_samples"],
            out_path=val_dir / f"test_alpha_fit_{model_name}_mcmc.pdf",
            title=f"{model_name.title()} MCMC Test Alpha Predictions",
        )
    
    # Plot comparison of SVI vs MCMC on test data
    if test_results["svi"] is not None and test_results["mcmc"] is not None:
        plot_model_fit_comparison(
            test_results["vwc_true"],
            test_results["alpha_true"],
            alpha_pred_svi_samples=test_results["svi"]["alpha_pred_samples"],
            alpha_pred_mcmc_samples=test_results["mcmc"]["alpha_pred_samples"],
            out_path=val_dir / f"test_alpha_fit_{model_name}_svi_vs_mcmc.pdf",
            title=f"{model_name.title()} Test: SVI vs MCMC Comparison",
        )
# =============================================================================
# Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Training dataset CSV path")
    p.add_argument("--test_csv", help="Test dataset CSV path for validation")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model", choices=["power", "quadratic", "log", "both", "all"], default="power",
                   help="'both'=power+quadratic; 'all'=power+quadratic+log.")
    p.add_argument("--primary_model", choices=["power", "quadratic", "log"], default=None,
                   help="Force this model as primary/best when --model both/all is used.")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--porosity", type=float, default=DEFAULT_POROSITY)
    p.add_argument("--training_scheme", choices=["single", "three_phase"], default="three_phase")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--posterior_samples", type=int, default=5000)
    p.add_argument("--prediction_samples", type=int, default=1000)
    p.add_argument("--mcmc_samples", type=int, default=1500)
    p.add_argument("--mcmc_warmup", type=int, default=800)
    p.add_argument("--mcmc_chains", type=int, default=2)
    p.add_argument("--skip_mcmc", action="store_true")
    p.add_argument("--skip_plots", action="store_true")
    p.add_argument("--cal_csv", default=None,
                   help="Calibration CSV (alpha_wet_vwc_cal.csv) for VWC-level B3 recalibration.")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--svi_guide", type=str, default="mean_field",
                   choices=["mean_field", "full_rank"],
                   help="SVI guide: mean_field=AutoNormal, full_rank=AutoMultivariateNormal.")
    return p.parse_args()


def main():
    _maybe_use_style()
    args = parse_args()
    verbose = not args.quiet

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    df = load_alpha_wet_data(csv_path, verbose=verbose)
    vwc_true_pct = _tensor(df["vwc"].to_numpy(dtype=float))

    # Load test data if provided
    test_df = None
    alpha_pred_test = None
    if args.test_csv:
        test_csv_path = Path(args.test_csv)
        if verbose:
            print(f"\n[VALIDATION] Loading test dataset from {test_csv_path}")
        test_df = load_alpha_wet_data(test_csv_path, verbose=False)
        if verbose:
            print(f"[VALIDATION] Loaded {len(test_df)} test samples")

        alpha_pred_test = _load_alpha_pred_npy(test_csv_path)
        if alpha_pred_test is not None:
            assert alpha_pred_test.shape[1] == len(test_df), (
                f"alpha_pred row-count mismatch: {alpha_pred_test.shape[1]} vs test CSV {len(test_df)}"
            )
            assert not np.isnan(alpha_pred_test).any(), "alpha_pred_test contains NaNs"
            if verbose:
                print(f"[VALIDATION] Loaded posterior-predictive alpha samples "
                      f"{alpha_pred_test.shape} from {test_csv_path.stem}_predalpha.npy "
                      f"(LOG model test eval will use these directly)")

    if args.model == "both":
        model_names = ["power", "quadratic"]
    elif args.model == "all":
        model_names = ["power", "quadratic", "log"]
    else:
        model_names = [args.model]
    results: Dict[str, Dict] = {}

    for model_name in model_names:
        if verbose:
            print("\n" + "=" * 50)
            print(f"TRAINING {model_name.upper()} MODEL")
            print("=" * 50)

        guide, tensors, train_info, model_closure = fit_svi_model(
            df,
            model_name=model_name,
            total_steps=args.steps,
            lr=args.lr,
            seed=args.seed,
            porosity=args.porosity,
            training_scheme=args.training_scheme,
            svi_guide=args.svi_guide,
            verbose=verbose,
        )

        _, alpha_wet_obs, _, _ = tensors

        if model_name == "power":
            svi_draws = svi_parameter_samples(
                guide,
                model_closure,
                num_samples=args.prediction_samples,
                return_sites=["k", "p", "p_raw"],
            )
            k_samples_svi = svi_draws["k"]
            p_samples_svi = svi_draws.get("p")
            if p_samples_svi is None:
                p_samples_svi = 1.0 + torch.nn.functional.softplus(svi_draws["p_raw"])

            if verbose:
                print(f"[POWER-SVI] k={float(k_samples_svi.mean()):.4f} ± {float(k_samples_svi.std()):.4f}, "
                      f"p={float(p_samples_svi.mean()):.3f} ± {float(p_samples_svi.std()):.3f}")

            vwc_pred_svi_samples = predict_vwc_from_alpha_power(alpha_wet_obs, k_samples_svi, p_samples_svi, args.porosity) * 100.0
            vwc_pred_svi = vwc_pred_svi_samples.mean(dim=0)
            vwc_pred_svi_lower = torch.quantile(vwc_pred_svi_samples, 0.05, dim=0)
            vwc_pred_svi_upper = torch.quantile(vwc_pred_svi_samples, 0.95, dim=0)
            alpha_pred_svi_samples = predict_alpha_from_vwc_power(vwc_true_pct, k_samples_svi, p_samples_svi, args.porosity)

            mcmc_bundle = None
            metrics_mcmc = None

            if not args.skip_mcmc:
                try:
                    mcmc_samples, timing = fit_mcmc_model(
                        model_closure,
                        num_samples=args.mcmc_samples,
                        num_warmup=args.mcmc_warmup,
                        num_chains=args.mcmc_chains,
                        seed=args.seed,
                        verbose=verbose,
                    )
                    k_samples_mcmc = mcmc_samples["k"].detach().cpu()
                    p_samples_mcmc = mcmc_samples.get("p")
                    if p_samples_mcmc is None:
                        p_samples_mcmc = 1.0 + torch.nn.functional.softplus(mcmc_samples["p_raw"].detach().cpu())
                    else:
                        p_samples_mcmc = p_samples_mcmc.detach().cpu()

                    if verbose:
                        print(f"[POWER-MCMC] k={float(k_samples_mcmc.mean()):.4f}, p={float(p_samples_mcmc.mean()):.3f}")

                    vwc_pred_mcmc_samples = predict_vwc_from_alpha_power(alpha_wet_obs, k_samples_mcmc, p_samples_mcmc, args.porosity) * 100.0
                    vwc_pred_mcmc = vwc_pred_mcmc_samples.mean(dim=0)
                    vwc_pred_mcmc_lower = torch.quantile(vwc_pred_mcmc_samples, 0.05, dim=0)
                    vwc_pred_mcmc_upper = torch.quantile(vwc_pred_mcmc_samples, 0.95, dim=0)
                    alpha_pred_mcmc_samples = predict_alpha_from_vwc_power(vwc_true_pct, k_samples_mcmc, p_samples_mcmc, args.porosity)

                    metrics_mcmc = {
                        "mae": float(torch.mean(torch.abs(vwc_pred_mcmc - vwc_true_pct))),
                        "rmse": float(torch.sqrt(torch.mean((vwc_pred_mcmc - vwc_true_pct) ** 2))),
                        "mean_ci90_width": float(torch.mean(vwc_pred_mcmc_upper - vwc_pred_mcmc_lower)),
                    }

                    mcmc_bundle = {
                        "samples": mcmc_samples,
                        "timing": timing,
                        "k_samples": k_samples_mcmc,
                        "p_samples": p_samples_mcmc,
                        "vwc_pred": vwc_pred_mcmc,
                        "vwc_pred_samples": vwc_pred_mcmc_samples,
                        "vwc_pred_lower": vwc_pred_mcmc_lower,
                        "vwc_pred_upper": vwc_pred_mcmc_upper,
                        "alpha_pred_samples": alpha_pred_mcmc_samples,
                    }
                except Exception as e:
                    print(f"[WARNING] Power MCMC failed: {e}")

            metrics_svi = {
                "mae": float(torch.mean(torch.abs(vwc_pred_svi - vwc_true_pct))),
                "rmse": float(torch.sqrt(torch.mean((vwc_pred_svi - vwc_true_pct) ** 2))),
                "mean_ci90_width": float(torch.mean(vwc_pred_svi_upper - vwc_pred_svi_lower)),
                "final_loss": train_info["final_loss"],
            }
            metrics_svi["dof_diagnostics"] = _compute_dof_diagnostics(
                df, "power", {"k": k_samples_svi, "p": p_samples_svi}, args.porosity
            )

            # Validation on test data
            test_results = None
            if test_df is not None:
                test_results = evaluate_model_on_test_data(
                    model_name, guide, model_closure, test_df,
                    args.porosity, args.prediction_samples,
                    mcmc_bundle=mcmc_bundle,  # Pass MCMC results
                    verbose=verbose
                )

            results[model_name] = make_power_results_dict(
                guide,
                train_info,
                model_closure,
                k_samples_svi=k_samples_svi,
                p_samples_svi=p_samples_svi,
                vwc_pred_svi=vwc_pred_svi,
                vwc_pred_svi_samples=vwc_pred_svi_samples,
                vwc_pred_svi_lower=vwc_pred_svi_lower,
                vwc_pred_svi_upper=vwc_pred_svi_upper,
                alpha_pred_svi_samples=alpha_pred_svi_samples,
                metrics_svi=metrics_svi,
                mcmc_bundle=mcmc_bundle,
                metrics_mcmc=metrics_mcmc,
            )

            # Update the results dictionary to store test results properly
            results[model_name]["test"] = test_results

            if verbose:
                print(f"[POWER] SVI VWC RMSE: {metrics_svi['rmse']:.3f}%")
                if metrics_mcmc is not None:
                    print(f"[POWER] MCMC VWC RMSE: {metrics_mcmc['rmse']:.3f}%")

        elif model_name == "quadratic":
            svi_draws = svi_parameter_samples(
                guide,
                model_closure,
                num_samples=args.prediction_samples,
                return_sites=["a0", "a1", "a2_raw", "a2", "obs_noise_scale"],
            )
            a0_samples_svi = svi_draws["a0"]
            a1_samples_svi = svi_draws["a1"]
            a2_samples_svi = svi_draws.get("a2")
            if a2_samples_svi is None:
                a2_samples_svi = -torch.nn.functional.softplus(svi_draws["a2_raw"])

            if verbose:
                print(f"[QUAD-SVI] a0={float(a0_samples_svi.mean()):.3f} ± {float(a0_samples_svi.std()):.3f}")
                print(f"[QUAD-SVI] a1={float(a1_samples_svi.mean()):.3f} ± {float(a1_samples_svi.std()):.3f}")
                print(f"[QUAD-SVI] a2={float(a2_samples_svi.mean()):.3f} ± {float(a2_samples_svi.std()):.3f}")

            alpha_pred_svi_samples = predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples_svi, a1_samples_svi, a2_samples_svi, args.porosity)
            alpha_pred_svi = alpha_pred_svi_samples.mean(dim=0)
            # Propagate observation noise into VWC intervals (prevents overconfidence)
            _, _alpha_obs, _alpha_std, _ = tensors
            alpha_noisy_svi = _sample_predictive_alpha(_alpha_obs, _alpha_std, svi_draws["obs_noise_scale"])
            vwc_pred_svi_samples = predict_vwc_from_alpha_quadratic(alpha_noisy_svi, a0_samples_svi, a1_samples_svi, a2_samples_svi, args.porosity) * 100.0
            vwc_pred_svi = vwc_pred_svi_samples.mean(dim=0)
            vwc_pred_svi_lower = torch.quantile(vwc_pred_svi_samples, 0.05, dim=0)
            vwc_pred_svi_upper = torch.quantile(vwc_pred_svi_samples, 0.95, dim=0)

            mcmc_bundle = None
            metrics_mcmc = None

            if not args.skip_mcmc:
                try:
                    mcmc_samples, timing = fit_mcmc_model(
                        model_closure,
                        num_samples=args.mcmc_samples,
                        num_warmup=args.mcmc_warmup,
                        num_chains=args.mcmc_chains,
                        seed=args.seed,
                        verbose=verbose,
                    )
                    a0_samples_mcmc = mcmc_samples["a0"].detach().cpu()
                    a1_samples_mcmc = mcmc_samples["a1"].detach().cpu()
                    a2_samples_mcmc = -torch.nn.functional.softplus(
                        mcmc_samples["a2_raw"].detach().cpu()
                    )

                    if verbose:
                        print(f"[QUAD-MCMC] a0={float(a0_samples_mcmc.mean()):.3f}, "
                              f"a1={float(a1_samples_mcmc.mean()):.3f}, "
                              f"a2={float(a2_samples_mcmc.mean()):.3f}")

                    alpha_pred_mcmc_samples = predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, args.porosity)
                    alpha_pred_mcmc = alpha_pred_mcmc_samples.mean(dim=0)

                    _ons_mcmc = mcmc_samples["obs_noise_scale"].detach().cpu()
                    alpha_noisy_mcmc = _sample_predictive_alpha(_alpha_obs, _alpha_std, _ons_mcmc)
                    vwc_pred_mcmc_samples = predict_vwc_from_alpha_quadratic(alpha_noisy_mcmc, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, args.porosity) * 100.0
                    vwc_pred_mcmc = vwc_pred_mcmc_samples.mean(dim=0)
                    vwc_pred_mcmc_lower = torch.quantile(vwc_pred_mcmc_samples, 0.05, dim=0)
                    vwc_pred_mcmc_upper = torch.quantile(vwc_pred_mcmc_samples, 0.95, dim=0)

                    metrics_mcmc = {
                        "mae_alpha": float(torch.mean(torch.abs(alpha_pred_mcmc - alpha_wet_obs))),
                        "rmse_alpha": float(torch.sqrt(torch.mean((alpha_pred_mcmc - alpha_wet_obs) ** 2))),
                        "mae": float(torch.mean(torch.abs(vwc_pred_mcmc - vwc_true_pct))),
                        "rmse": float(torch.sqrt(torch.mean((vwc_pred_mcmc - vwc_true_pct) ** 2))),
                        "mean_ci90_width": float(torch.mean(vwc_pred_mcmc_upper - vwc_pred_mcmc_lower)),
                    }

                    mcmc_bundle = {
                        "samples": mcmc_samples,
                        "timing": timing,
                        "a0_samples": a0_samples_mcmc,
                        "a1_samples": a1_samples_mcmc,
                        "a2_samples": a2_samples_mcmc,
                        "obs_noise_samples": mcmc_samples["obs_noise_scale"].detach().cpu(),
                        "vwc_pred": vwc_pred_mcmc,
                        "vwc_pred_samples": vwc_pred_mcmc_samples,
                        "vwc_pred_lower": vwc_pred_mcmc_lower,
                        "vwc_pred_upper": vwc_pred_mcmc_upper,
                        "alpha_pred_samples": alpha_pred_mcmc_samples,
                    }
                except Exception as e:
                    print(f"[WARNING] Quadratic MCMC failed: {e}")

            metrics_svi = {
                "mae_alpha": float(torch.mean(torch.abs(alpha_pred_svi - alpha_wet_obs))),
                "rmse_alpha": float(torch.sqrt(torch.mean((alpha_pred_svi - alpha_wet_obs) ** 2))),
                "mae": float(torch.mean(torch.abs(vwc_pred_svi - vwc_true_pct))),
                "rmse": float(torch.sqrt(torch.mean((vwc_pred_svi - vwc_true_pct) ** 2))),
                "mean_ci90_width": float(torch.mean(vwc_pred_svi_upper - vwc_pred_svi_lower)),
                "final_loss": train_info["final_loss"],
            }
            metrics_svi["dof_diagnostics"] = _compute_dof_diagnostics(
                df, "quadratic",
                {"a0": a0_samples_svi, "a1": a1_samples_svi, "a2": a2_samples_svi},
                args.porosity,
            )
            metrics_svi["fit_diagnostics"] = _quadratic_fit_diagnostics(
                df,
                float(a0_samples_svi.mean()),
                float(a1_samples_svi.mean()),
                float(a2_samples_svi.mean()),
                args.porosity,
            )
            if verbose:
                fd = metrics_svi["fit_diagnostics"]
                print(f"[QUAD] a0={fd['a0_pm']:.3f}  a1={fd['a1_pm']:.3f}  a2={fd['a2_pm']:.3f}")
                print(f"[QUAD] s_star={fd['s_star']:.3f}  s_max={fd['s_max']:.3f}  "
                      f"monotonic={fd['s_star_monotonic']}  "
                      f"alpha@s_max={fd['alpha_at_s_max']:.3f}  "
                      f"curve_global_max={fd['alpha_global_max_of_curve']:.3f}  "
                      f"max_obs={fd['max_obs_alpha']:.3f}  "
                      f"reaches_max={fd['curve_reaches_max_obs']}")

            # Validation on test data
            test_results = None
            if test_df is not None:
                test_results = evaluate_model_on_test_data(
                    model_name, guide, model_closure, test_df,
                    args.porosity, args.prediction_samples,
                    mcmc_bundle=mcmc_bundle,  # Pass MCMC results
                    verbose=verbose
                )

            results[model_name] = make_quadratic_results_dict(
                guide,
                train_info,
                model_closure,
                a0_samples_svi=a0_samples_svi,
                a1_samples_svi=a1_samples_svi,
                a2_samples_svi=a2_samples_svi,
                vwc_pred_svi=vwc_pred_svi,
                vwc_pred_svi_samples=vwc_pred_svi_samples,
                vwc_pred_svi_lower=vwc_pred_svi_lower,
                vwc_pred_svi_upper=vwc_pred_svi_upper,
                alpha_pred_svi_samples=alpha_pred_svi_samples,
                metrics_svi=metrics_svi,
                mcmc_bundle=mcmc_bundle,
                metrics_mcmc=metrics_mcmc,
            )

            # Update the results dictionary to store test results properly
            results[model_name]["test"] = test_results

            if verbose:
                print(f"[QUADRATIC] SVI Alpha RMSE: {metrics_svi['rmse_alpha']:.4f} Np/m")
                print(f"[QUADRATIC] SVI VWC RMSE: {metrics_svi['rmse']:.3f}%")
                if metrics_mcmc is not None:
                    print(f"[QUADRATIC] MCMC Alpha RMSE: {metrics_mcmc['rmse_alpha']:.4f} Np/m")
                    print(f"[QUADRATIC] MCMC VWC RMSE: {metrics_mcmc['rmse']:.3f}%")

        elif model_name == "log":
            svi_draws = svi_parameter_samples(
                guide, model_closure,
                num_samples=args.prediction_samples,
                return_sites=["a", "b", "obs_noise_scale"],
            )
            a_samples_svi = svi_draws["a"]
            b_samples_svi = svi_draws["b"]

            if verbose:
                print(f"[LOG-SVI] a={float(a_samples_svi.mean()):.3f} ± {float(a_samples_svi.std()):.3f}")
                print(f"[LOG-SVI] b={float(b_samples_svi.mean()):.3f} ± {float(b_samples_svi.std()):.3f}")

            alpha_pred_svi_samples = predict_alpha_from_vwc_log(vwc_true_pct, a_samples_svi, b_samples_svi)
            alpha_pred_svi = alpha_pred_svi_samples.mean(dim=0)
            # Propagate observation noise into VWC intervals
            _, _alpha_obs_l, _alpha_std_l, _ = tensors
            alpha_noisy_svi_l = _sample_predictive_alpha(_alpha_obs_l, _alpha_std_l, svi_draws["obs_noise_scale"])
            vwc_pred_svi_samples = predict_vwc_from_alpha_log(alpha_noisy_svi_l, a_samples_svi, b_samples_svi) * 100.0
            vwc_pred_svi = vwc_pred_svi_samples.mean(dim=0)
            vwc_pred_svi_lower = torch.quantile(vwc_pred_svi_samples, 0.05, dim=0)
            vwc_pred_svi_upper = torch.quantile(vwc_pred_svi_samples, 0.95, dim=0)

            mcmc_bundle = None
            metrics_mcmc = None

            if not args.skip_mcmc:
                try:
                    mcmc_samples, timing = fit_mcmc_model(
                        model_closure,
                        num_samples=args.mcmc_samples,
                        num_warmup=args.mcmc_warmup,
                        num_chains=args.mcmc_chains,
                        seed=args.seed,
                        verbose=verbose,
                    )
                    a_samples_mcmc = mcmc_samples["a"].detach().cpu()
                    b_samples_mcmc = mcmc_samples["b"].detach().cpu()

                    if verbose:
                        print(f"[LOG-MCMC] a={float(a_samples_mcmc.mean()):.3f}, b={float(b_samples_mcmc.mean()):.3f}")

                    alpha_pred_mcmc_samples = predict_alpha_from_vwc_log(vwc_true_pct, a_samples_mcmc, b_samples_mcmc)
                    alpha_pred_mcmc = alpha_pred_mcmc_samples.mean(dim=0)
                    _ons_mcmc_l = mcmc_samples["obs_noise_scale"].detach().cpu()
                    alpha_noisy_mcmc_l = _sample_predictive_alpha(_alpha_obs_l, _alpha_std_l, _ons_mcmc_l)
                    vwc_pred_mcmc_samples = predict_vwc_from_alpha_log(alpha_noisy_mcmc_l, a_samples_mcmc, b_samples_mcmc) * 100.0
                    vwc_pred_mcmc = vwc_pred_mcmc_samples.mean(dim=0)
                    vwc_pred_mcmc_lower = torch.quantile(vwc_pred_mcmc_samples, 0.05, dim=0)
                    vwc_pred_mcmc_upper = torch.quantile(vwc_pred_mcmc_samples, 0.95, dim=0)

                    metrics_mcmc = {
                        "mae_alpha": float(torch.mean(torch.abs(alpha_pred_mcmc - alpha_wet_obs))),
                        "rmse_alpha": float(torch.sqrt(torch.mean((alpha_pred_mcmc - alpha_wet_obs) ** 2))),
                        "mae": float(torch.mean(torch.abs(vwc_pred_mcmc - vwc_true_pct))),
                        "rmse": float(torch.sqrt(torch.mean((vwc_pred_mcmc - vwc_true_pct) ** 2))),
                        "mean_ci90_width": float(torch.mean(vwc_pred_mcmc_upper - vwc_pred_mcmc_lower)),
                    }
                    mcmc_bundle = {
                        "samples": mcmc_samples,
                        "timing": timing,
                        "a_samples": a_samples_mcmc,
                        "b_samples": b_samples_mcmc,
                        "obs_noise_samples": mcmc_samples["obs_noise_scale"].detach().cpu(),
                        "vwc_pred": vwc_pred_mcmc,
                        "vwc_pred_samples": vwc_pred_mcmc_samples,
                        "vwc_pred_lower": vwc_pred_mcmc_lower,
                        "vwc_pred_upper": vwc_pred_mcmc_upper,
                        "alpha_pred_samples": alpha_pred_mcmc_samples,
                    }
                except Exception as e:
                    print(f"[WARNING] Log MCMC failed: {e}")

            metrics_svi = {
                "mae_alpha": float(torch.mean(torch.abs(alpha_pred_svi - alpha_wet_obs))),
                "rmse_alpha": float(torch.sqrt(torch.mean((alpha_pred_svi - alpha_wet_obs) ** 2))),
                "mae": float(torch.mean(torch.abs(vwc_pred_svi - vwc_true_pct))),
                "rmse": float(torch.sqrt(torch.mean((vwc_pred_svi - vwc_true_pct) ** 2))),
                "mean_ci90_width": float(torch.mean(vwc_pred_svi_upper - vwc_pred_svi_lower)),
                "final_loss": train_info["final_loss"],
            }
            metrics_svi["dof_diagnostics"] = _compute_dof_diagnostics(
                df, "log", {"a": a_samples_svi, "b": b_samples_svi}, args.porosity
            )

            # Per-level fit table for the log model
            a_pm = float(a_samples_svi.mean())
            b_pm = float(b_samples_svi.mean())
            level_obs: Dict = df.groupby("vwc")["alpha_wet"].mean().to_dict()
            fit_table = {}
            for vwc_pct_v in sorted(level_obs):
                alpha_hat = max(0.0, a_pm * float(np.log(vwc_pct_v)) + b_pm)
                fit_table[f"vwc_{int(vwc_pct_v)}"] = {
                    "vwc_pct": vwc_pct_v,
                    "alpha_obs": round(float(level_obs[vwc_pct_v]), 4),
                    "alpha_hat": round(alpha_hat, 4),
                    "residual":  round(alpha_hat - float(level_obs[vwc_pct_v]), 4),
                }
            max_obs_a = max(v["alpha_obs"] for v in fit_table.values())
            max_vwc_pct = float(max(level_obs.keys()))
            alpha_at_max = max(0.0, a_pm * float(np.log(max_vwc_pct)) + b_pm)
            metrics_svi["fit_diagnostics"] = {
                "a_pm": round(a_pm, 4),
                "b_pm": round(b_pm, 4),
                "monotonic": True,           # ln is monotone for a > 0
                "alpha_at_max_vwc": round(alpha_at_max, 4),
                "max_obs_alpha": round(max_obs_a, 4),
                "curve_reaches_max_obs": bool(alpha_at_max >= max_obs_a),
                "fit_table": fit_table,
            }
            if verbose:
                fd = metrics_svi["fit_diagnostics"]
                print(f"[LOG] a={a_pm:.3f}  b={b_pm:.3f}  alpha@max_vwc={fd['alpha_at_max_vwc']:.3f}  "
                      f"max_obs={fd['max_obs_alpha']:.3f}  reaches={fd['curve_reaches_max_obs']}")

            test_results = None
            if test_df is not None:
                test_results = evaluate_model_on_test_data(
                    model_name, guide, model_closure, test_df,
                    args.porosity, args.prediction_samples,
                    mcmc_bundle=mcmc_bundle,
                    verbose=verbose,
                    alpha_pred_samples=alpha_pred_test,
                )

            results[model_name] = make_log_results_dict(
                guide, train_info, model_closure,
                a_samples_svi=a_samples_svi,
                b_samples_svi=b_samples_svi,
                vwc_pred_svi=vwc_pred_svi,
                vwc_pred_svi_samples=vwc_pred_svi_samples,
                vwc_pred_svi_lower=vwc_pred_svi_lower,
                vwc_pred_svi_upper=vwc_pred_svi_upper,
                alpha_pred_svi_samples=alpha_pred_svi_samples,
                metrics_svi=metrics_svi,
                mcmc_bundle=mcmc_bundle,
                metrics_mcmc=metrics_mcmc,
            )
            results[model_name]["test"] = test_results

            if verbose:
                print(f"[LOG] SVI Alpha RMSE: {metrics_svi['rmse_alpha']:.4f} Np/m")
                print(f"[LOG] SVI VWC RMSE: {metrics_svi['rmse']:.3f}%")

    # choose best model — primary_model forces the selection; without it auto-picks by SVI RMSE
    if args.model in ("both", "all"):
        if args.primary_model and args.primary_model in results:
            best_model = args.primary_model
        else:
            best_model = min(results.keys(), key=lambda m: results[m]["svi"]["metrics"]["rmse"])
    else:
        best_model = model_names[0]

    # Generate validation plots if test data provided
    if test_df is not None and not args.skip_plots:
        if verbose:
            print("\n[VALIDATION] Generating validation plots...")
        for model_name, model_results in results.items():
            test_data = model_results.get("test")
            if verbose:
                print(f"[VALIDATION] Checking {model_name}: test_data={'present' if test_data is not None else 'missing'}")
            if test_data is not None:
                if verbose:
                    print(f"[VALIDATION] Generating plots for {model_name}...")
                plot_validation_results(model_name, test_data, out_dir, verbose)
            else:
                if verbose:
                    print(f"[VALIDATION] No test data found for {model_name}")

    # plots
    if not args.skip_plots:
        if verbose:
            print("\n[PLOTS] Generating comprehensive plots...")

        for model_name, model_results in results.items():
            model_dir = figs_dir / model_name
            model_dir.mkdir(parents=True, exist_ok=True)

            plot_training_curve(
                model_results["svi"]["train_info"]["losses"],
                model_dir / f"training_curve_{model_name}.pdf",
                model_results["svi"]["train_info"].get("phase_ranges"),
                f" ({model_name.title()} Model)",
            )

            plot_vwc_predictions_vs_observations(
                vwc_true_pct,
                model_results["svi"]["vwc_pred"],
                model_dir / "vwc_predictions_vs_observations_svi.pdf",
                model_results["svi"].get("vwc_pred_lower"),
                model_results["svi"].get("vwc_pred_upper"),
                title=f"{model_name.title()} SVI",
            )

            if model_results["mcmc"] is not None:
                plot_vwc_predictions_vs_observations(
                    vwc_true_pct,
                    model_results["mcmc"]["vwc_pred"],
                    model_dir / "vwc_predictions_vs_observations_mcmc.pdf",
                    model_results["mcmc"].get("vwc_pred_lower"),
                    model_results["mcmc"].get("vwc_pred_upper"),
                    title=f"{model_name.title()} MCMC",
                )

            plot_model_fit_comparison(
                vwc_true_pct,
                alpha_wet_obs,
                alpha_pred_svi_samples=model_results["svi"]["alpha_pred_samples"],
                alpha_pred_mcmc_samples=None if model_results["mcmc"] is None else model_results["mcmc"]["alpha_pred_samples"],
                out_path=model_dir / "alpha_fit_svi_mcmc.pdf",
                title=fr"{model_name.title()} alpha_wet fit",
            )

            plot_model_fit_comparison(
                vwc_true_pct,
                alpha_wet_obs,
                alpha_pred_svi_samples=None,
                alpha_pred_mcmc_samples=None if model_results["mcmc"] is None else model_results["mcmc"]["alpha_pred_samples"],
                out_path=model_dir / "alpha_fit_mcmc.pdf",
                title=fr"{model_name.title()} $\Delta \alpha (VWC)$ MCMC fit",
            )

            if model_name == "power":
                plot_parameter_posteriors(
                    {
                        "k (SVI)": model_results["svi"]["k_samples"],
                        "p (SVI)": model_results["svi"]["p_samples"],
                    },
                    model_dir / "parameter_posteriors_svi.pdf",
                    f"{model_name.title()} SVI posteriors",
                )
                if model_results["mcmc"] is not None:
                    plot_parameter_posteriors(
                        {
                            "k (MCMC)": model_results["mcmc"]["k_samples"],
                            "p (MCMC)": model_results["mcmc"]["p_samples"],
                        },
                        model_dir / "parameter_posteriors_mcmc.pdf",
                        f"{model_name.title()} MCMC posteriors",
                    )
            elif model_name == "quadratic":
                plot_parameter_posteriors(
                    {
                        "a0 (SVI)": model_results["svi"]["a0_samples"],
                        "a1 (SVI)": model_results["svi"]["a1_samples"],
                        "a2 (SVI)": model_results["svi"]["a2_samples"],
                    },
                    model_dir / "parameter_posteriors_svi.pdf",
                    f"{model_name.title()} SVI posteriors",
                )
                if model_results["mcmc"] is not None:
                    plot_parameter_posteriors(
                        {
                            "a0 (MCMC)": model_results["mcmc"]["a0_samples"],
                            "a1 (MCMC)": model_results["mcmc"]["a1_samples"],
                            "a2 (MCMC)": model_results["mcmc"]["a2_samples"],
                        },
                        model_dir / "parameter_posteriors_mcmc.pdf",
                        f"{model_name.title()} MCMC posteriors",
                    )
            elif model_name == "log":
                plot_parameter_posteriors(
                    {
                        "a (SVI)": model_results["svi"]["a_samples"],
                        "b (SVI)": model_results["svi"]["b_samples"],
                    },
                    model_dir / "parameter_posteriors_svi.pdf",
                    "Log model SVI posteriors",
                )
                if model_results["mcmc"] is not None:
                    plot_parameter_posteriors(
                        {
                            "a (MCMC)": model_results["mcmc"]["a_samples"],
                            "b (MCMC)": model_results["mcmc"]["b_samples"],
                        },
                        model_dir / "parameter_posteriors_mcmc.pdf",
                        "Log model MCMC posteriors",
                    )

        if verbose:
            print(f"[PLOTS] Generated comprehensive plots in: {figs_dir}")

    # save best payload
    best = results[best_model]

    if best_model == "power":
        best_params = {
            "k": {"mean": float(best["svi"]["k_samples"].mean()), "std": float(best["svi"]["k_samples"].std())},
            "p": {"mean": float(best["svi"]["p_samples"].mean()), "std": float(best["svi"]["p_samples"].std())},
        }
        best_post = {
            "k": best["svi"]["k_samples"],
            "p": best["svi"]["p_samples"],
        }
    elif best_model == "log":
        best_params = {
            "a": {"mean": float(best["svi"]["a_samples"].mean()), "std": float(best["svi"]["a_samples"].std())},
            "b": {"mean": float(best["svi"]["b_samples"].mean()), "std": float(best["svi"]["b_samples"].std())},
        }
        best_post = {
            "a": best["svi"]["a_samples"],
            "b": best["svi"]["b_samples"],
        }
    else:  # quadratic
        best_params = {
            "a0": {"mean": float(best["svi"]["a0_samples"].mean()), "std": float(best["svi"]["a0_samples"].std())},
            "a1": {"mean": float(best["svi"]["a1_samples"].mean()), "std": float(best["svi"]["a1_samples"].std())},
            "a2": {"mean": float(best["svi"]["a2_samples"].mean()), "std": float(best["svi"]["a2_samples"].std())},
        }
        best_post = {
            "a0": best["svi"]["a0_samples"],
            "a1": best["svi"]["a1_samples"],
            "a2": best["svi"]["a2_samples"],
        }

    save_estimator_payload(
        out_dir / "vwc_estimator.pt",
        model_name=best_model,
        parameters=best_params,
        posterior=best_post,
        metrics=best["svi"]["metrics"],
        porosity=args.porosity,
    )

    save_estimator_payload(
        out_dir / "posterior_vwc_model_best.pt",
        model_name=best_model,
        parameters=best_params,
        posterior=best_post,
        metrics=best["svi"]["metrics"],
        porosity=args.porosity,
    )

    # save per-model payloads
    for model_name, model_results in results.items():
        if model_name == "power":
            params = {
                "k": {"mean": float(model_results["svi"]["k_samples"].mean()), "std": float(model_results["svi"]["k_samples"].std())},
                "p": {"mean": float(model_results["svi"]["p_samples"].mean()), "std": float(model_results["svi"]["p_samples"].std())},
            }
            posterior = {
                "k": model_results["svi"]["k_samples"],
                "p": model_results["svi"]["p_samples"],
            }
        elif model_name == "log":
            params = {
                "a": {"mean": float(model_results["svi"]["a_samples"].mean()), "std": float(model_results["svi"]["a_samples"].std())},
                "b": {"mean": float(model_results["svi"]["b_samples"].mean()), "std": float(model_results["svi"]["b_samples"].std())},
            }
            posterior = {
                "a": model_results["svi"]["a_samples"],
                "b": model_results["svi"]["b_samples"],
            }
        else:
            params = {
                "a0": {"mean": float(model_results["svi"]["a0_samples"].mean()), "std": float(model_results["svi"]["a0_samples"].std())},
                "a1": {"mean": float(model_results["svi"]["a1_samples"].mean()), "std": float(model_results["svi"]["a1_samples"].std())},
                "a2": {"mean": float(model_results["svi"]["a2_samples"].mean()), "std": float(model_results["svi"]["a2_samples"].std())},
            }
            posterior = {
                "a0": model_results["svi"]["a0_samples"],
                "a1": model_results["svi"]["a1_samples"],
                "a2": model_results["svi"]["a2_samples"],
            }

        save_estimator_payload(
            out_dir / f"posterior_vwc_model_{model_name}.pt",
            model_name=model_name,
            parameters=params,
            posterior=posterior,
            metrics=model_results["svi"]["metrics"],
            porosity=args.porosity,
        )

        if model_results["mcmc"] is not None:
            if model_name == "power":
                mcmc_payload = {
                    "samples": model_results["mcmc"]["samples"],
                    "timing": model_results["mcmc"]["timing"],
                    "parameters": {
                        "k_mean": float(model_results["mcmc"]["k_samples"].mean()),
                        "k_std": float(model_results["mcmc"]["k_samples"].std()),
                        "p_mean": float(model_results["mcmc"]["p_samples"].mean()),
                        "p_std": float(model_results["mcmc"]["p_samples"].std()),
                    },
                }
            elif model_name == "log":
                mcmc_payload = {
                    "samples": model_results["mcmc"]["samples"],
                    "timing": model_results["mcmc"]["timing"],
                    "parameters": {
                        "a_mean": float(model_results["mcmc"]["a_samples"].mean()),
                        "a_std":  float(model_results["mcmc"]["a_samples"].std()),
                        "b_mean": float(model_results["mcmc"]["b_samples"].mean()),
                        "b_std":  float(model_results["mcmc"]["b_samples"].std()),
                    },
                }
            else:  # quadratic
                mcmc_payload = {
                    "samples": model_results["mcmc"]["samples"],
                    "timing": model_results["mcmc"]["timing"],
                    "parameters": {
                        "a0_mean": float(model_results["mcmc"]["a0_samples"].mean()),
                        "a0_std": float(model_results["mcmc"]["a0_samples"].std()),
                        "a1_mean": float(model_results["mcmc"]["a1_samples"].mean()),
                        "a1_std": float(model_results["mcmc"]["a1_samples"].std()),
                        "a2_mean": float(model_results["mcmc"]["a2_samples"].mean()),
                        "a2_std": float(model_results["mcmc"]["a2_samples"].std()),
                    },
                }

            torch.save(mcmc_payload, out_dir / f"mcmc_posterior_vwc_{model_name}.pt")

    summary = {
        "experiment": "vwc_attenuation_estimator",
        "data_points": len(df),
        "test_data_points": len(test_df) if test_df is not None else 0,
        "porosity": args.porosity,
        "models_trained": list(results.keys()),
        "best_model": best_model,
        "primary_model_note": {
            "log": (
                "log is the primary model: Δα = a·ln(VWC%) + b  "
                "(a>0, b typically negative; monotone; closed-form inversion VWC%=exp((α−b)/a)). "
                "p_reg=2, p_total=3. DOF diagnostics use n=distinct VWC levels."
            ),
            "quadratic": (
                "quadratic is the primary model: α = max(0, a0+a1·s+a2·s²). "
                "a0 free (typically negative), a1>0 (LogNormal), a2<0 (−softplus). "
                "s=VWC/φ. p_reg=3, p_total=4. DOF diagnostics use n=distinct VWC levels."
            ),
            "power": (
                "power is the primary model: α=10·p·log10(k·s), s=VWC/φ. "
                "k>0 (LogNormal), p>1 (softplus). p_reg=2, p_total=3. "
                "DOF diagnostics use n=distinct VWC levels."
            ),
        }.get(best_model, f"{best_model} is the primary model."),
        "results": {},
        "files_generated": {
            "best_model": "posterior_vwc_model_best.pt",
            "estimator": "vwc_estimator.pt",
            "summary": "run_summary_comprehensive.json",
            "figures": str(figs_dir.relative_to(out_dir)),
        },
    }

    for model_name, model_results in results.items():
        summary["results"][model_name] = {"svi": model_results["svi"]["metrics"]}
        if model_results["mcmc_metrics"] is not None:
            summary["results"][model_name]["mcmc"] = model_results["mcmc_metrics"]
        if model_results.get("test") is not None:
            summary["results"][model_name]["test"] = {}
            if model_results["test"]["svi"] is not None:
                summary["results"][model_name]["test"]["svi"] = model_results["test"]["svi"]["metrics"]
            if model_results["test"]["mcmc"] is not None:
                summary["results"][model_name]["test"]["mcmc"] = model_results["test"]["mcmc"]["metrics"]

    save_json(out_dir / "run_summary_comprehensive.json", summary)

    # ── B3 VWC-level recalibration ────────────────────────────────────────────
    # Requires --cal_csv (alpha_wet_vwc_cal.csv) AND a test set that was already
    # evaluated.  Uses SVI predictions for the best model throughout.
    if getattr(args, "cal_csv", None) and test_df is not None and results.get(best_model):
        try:
            from calibration import calibrate_and_report, save_calibration_report

            cal_csv_path = Path(args.cal_csv)
            cal_df_b3 = load_alpha_wet_data(cal_csv_path, verbose=False)

            alpha_pred_cal = _load_alpha_pred_npy(cal_csv_path)
            if alpha_pred_cal is not None:
                assert alpha_pred_cal.shape[1] == len(cal_df_b3), (
                    f"alpha_pred row-count mismatch: {alpha_pred_cal.shape[1]} vs cal CSV {len(cal_df_b3)}"
                )
                assert not np.isnan(alpha_pred_cal).any(), "alpha_pred_cal contains NaNs"

            guide_best = results[best_model]["svi"]["guide"]
            mc_best    = results[best_model]["svi"]["model_closure"]

            cal_eval = evaluate_model_on_test_data(
                best_model, guide_best, mc_best, cal_df_b3,
                args.porosity, args.prediction_samples,
                mcmc_bundle=None, verbose=False,
                alpha_pred_samples=alpha_pred_cal,
            )
            if cal_eval.get("svi") is None:
                raise ValueError("SVI cal evaluation returned None")

            cal_svi = cal_eval["svi"]
            mu_cal    = cal_svi["vwc_pred"].detach().cpu().numpy()
            sigma_cal = cal_svi["vwc_pred_samples"].std(dim=0).detach().cpu().numpy()
            y_cal     = cal_df_b3["vwc"].to_numpy(dtype=float)

            test_eval_svi = (results[best_model].get("test") or {}).get("svi")
            if test_eval_svi is None:
                raise ValueError("Test SVI results not available for best model")

            mu_test    = test_eval_svi["vwc_pred"].detach().cpu().numpy()
            sigma_test = test_eval_svi["vwc_pred_samples"].std(dim=0).detach().cpu().numpy()
            y_test_b3  = test_df["vwc"].to_numpy(dtype=float)
            y_pred_samps_test = test_eval_svi["vwc_pred_samples"].detach().cpu().numpy()

            b3_report = calibrate_and_report(
                mu_cal, sigma_cal, y_cal,
                mu_test, sigma_test, y_test_b3,
                alpha=0.05,
                label="VWC (%VWC)",
                n_boot=2000,
                seed=args.seed,
                y_pred_samples_test=y_pred_samps_test,
            )
            save_calibration_report(out_dir / "b3_calibration_report_vwc.json", b3_report)

            # Patch recalibrated NLPD (sigma * s_95) into variance.test_metrics
            try:
                import json as _json_b3
                _s95    = float(b3_report["variance"]["s_scale"])
                _eps_nl = 1e-8
                _sig_r  = np.maximum(sigma_test, _eps_nl) * _s95
                _nlpd_r = float(np.mean(
                    0.5 * np.log(2 * np.pi * _sig_r ** 2)
                    + 0.5 * ((y_test_b3 - mu_test) / _sig_r) ** 2
                ))
                _b3_path = out_dir / "b3_calibration_report_vwc.json"
                with open(_b3_path) as _f:
                    _patch = _json_b3.load(_f)
                _patch["variance"]["test_metrics"]["nlpd_recal"] = round(_nlpd_r, 6)
                save_calibration_report(_b3_path, _patch)
            except Exception as _nlpd_err:
                print(f"[B3-VWC] NLPD patch failed ({_nlpd_err}); skipping.")

            raw_picp = b3_report["raw"]["test_metrics"]["picp"]
            var_picp = b3_report["variance"]["test_metrics"]["picp"]
            s_scale  = b3_report["variance"]["s_scale"]
            if verbose:
                print(f"\n[B3-VWC] n_cal={len(y_cal)}  n_test={len(y_test_b3)}")
                print(f"[B3-VWC] Raw PICP@95={raw_picp:.3f}  "
                      f"Variance-recal PICP@95={var_picp:.3f}  s_scale={s_scale:.3f}")
                print(f"[B3-VWC] Report → {out_dir / 'b3_calibration_report_vwc.json'}")

            if not args.skip_plots:
                _plot_vwc_reliability_and_predictions(
                    mu_cal, sigma_cal, y_cal,
                    mu_test, sigma_test, y_test_b3,
                    b3_report, figs_dir, best_model,
                )

                # C3: regenerate the Delta-alpha vs VWC figure with the
                # recalibrated 95 % band overlaid on the existing raw bands.
                try:
                    _bm_res = results.get(best_model, {})
                    _a_svi  = _bm_res.get("svi", {}).get("alpha_pred_samples")
                    _a_mcmc = ((_bm_res.get("mcmc") or {}).get("alpha_pred_samples"))
                    if _a_svi is not None:
                        _recal_dir = figs_dir / best_model
                        _recal_dir.mkdir(parents=True, exist_ok=True)
                        plot_model_fit_comparison(
                            vwc_true_pct,
                            alpha_wet_obs,
                            alpha_pred_svi_samples=_a_svi,
                            alpha_pred_mcmc_samples=_a_mcmc,
                            out_path=_recal_dir / "alpha_fit_recalibrated.pdf",
                            title=fr"{best_model.title()} $\Delta\alpha$ vs VWC — B3 recalibrated",
                            s_scale_recal=float(s_scale),
                            picp_raw=float(raw_picp),
                            picp_recal=float(var_picp),
                        )
                        if verbose:
                            print(f"[C3] Recalibrated alpha-fit → "
                                  f"{_recal_dir / 'alpha_fit_recalibrated.pdf'}")
                except Exception as _c3_err:
                    print(f"[C3] WARNING: recalibrated alpha-fit failed ({_c3_err}); skipping.")

        except Exception as _b3_vwc_err:
            print(f"[B3-VWC] WARNING: VWC recalibration failed ({_b3_vwc_err}); skipping.")

    # Update the verbose output section:

    if verbose and test_df is not None:
        print("\n" + "=" * 60)
        print("VALIDATION RESULTS")
        print("=" * 60)
        for model_name, model_results in results.items():
            if model_results.get("test") is not None:
                print(f"\n{model_name.upper()} TEST RESULTS:")
                
                # SVI results
                if model_results["test"]["svi"] is not None:
                    svi_m = model_results["test"]["svi"]["metrics"]
                    print(f"  SVI Test VWC RMSE: {svi_m['vwc_rmse']:.3f}%")
                    print(f"  SVI Test VWC R²: {svi_m['vwc_r2']:.3f}")
                    if "alpha_rmse" in svi_m:
                        print(f"  SVI Test Alpha RMSE: {svi_m['alpha_rmse']:.4f} Np/m")
                        print(f"  SVI Test Alpha R²: {svi_m['alpha_r2']:.3f}")
                
                # MCMC results
                if model_results["test"]["mcmc"] is not None:
                    mcmc_m = model_results["test"]["mcmc"]["metrics"]
                    print(f"  MCMC Test VWC RMSE: {mcmc_m['vwc_rmse']:.3f}%")
                    print(f"  MCMC Test VWC R²: {mcmc_m['vwc_r2']:.3f}")
                    if "alpha_rmse" in mcmc_m:
                        print(f"  MCMC Test Alpha RMSE: {mcmc_m['alpha_rmse']:.4f} Np/m")
                        print(f"  MCMC Test Alpha R²: {mcmc_m['alpha_r2']:.3f}")

    if verbose:
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        for model_name, model_results in results.items():
            print(f"\n{model_name.upper()} MODEL RESULTS:")
            svi_m = model_results["svi"]["metrics"]
            if "rmse" in svi_m:
                print(f"  SVI VWC RMSE: {svi_m['rmse']:.3f}%")
            if "rmse_alpha" in svi_m:
                print(f"  SVI Alpha RMSE: {svi_m['rmse_alpha']:.4f} Np/m")
            print(f"  SVI Final Loss: {svi_m['final_loss']:.3f}")

            if model_results["mcmc_metrics"] is not None:
                mm = model_results["mcmc_metrics"]
                if "rmse" in mm:
                    print(f"  MCMC VWC RMSE: {mm['rmse']:.3f}%")
                if "rmse_alpha" in mm:
                    print(f"  MCMC Alpha RMSE: {mm['rmse_alpha']:.4f} Np/m")

        print(f"\nResults saved to: {out_dir}")
        print(f"Figures saved to: {figs_dir}")


if __name__ == "__main__":
    main()