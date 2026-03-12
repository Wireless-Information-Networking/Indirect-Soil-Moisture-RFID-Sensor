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
    s = (vwc_fraction / porosity).clamp(min=0.0, max=1.0)
    return (k * torch.pow(s.clamp_min(EPS), p)).clamp_min(EPS)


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

    k = pyro.sample("k", dist.LogNormal(torch.tensor(1.0), torch.tensor(0.6)))
    p_raw = pyro.sample("p_raw", dist.Normal(torch.tensor(0.0), torch.tensor(0.5)))
    p = 1.0 + torch.nn.functional.softplus(p_raw)
    pyro.deterministic("p", p)

    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(0.2)))

    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model_power(vwc_fraction, k, p, porosity)
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2 + (0.05 * pred).clamp_min(0.0) ** 2)
        pyro.sample("alpha_wet", dist.Normal(pred, total_std), obs=alpha_wet_obs)


def model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)

    # Empirical model; priors nudged toward hump-like solutions
    a0 = pyro.sample("a0", dist.Normal(torch.tensor(-1.5), torch.tensor(1.5)))
    a1 = pyro.sample("a1", dist.Normal(torch.tensor(8.0), torch.tensor(4.0)))
    a2 = pyro.sample("a2", dist.Normal(torch.tensor(-2.5), torch.tensor(3.0)))

    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(0.25)))

    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model_quadratic(vwc_fraction, a0, a1, a2, porosity)
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2)
        pyro.sample("alpha_wet", dist.Normal(pred, total_std), obs=alpha_wet_obs)


def build_model_closure(model_name: str, tensors, porosity: float):
    vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors

    if model_name == "power":
        return lambda: model_vwc_attenuation_power(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    if model_name == "quadratic":
        return lambda: model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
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
    verbose: bool,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()

    tensors = prepare_vwc_tensors(df, porosity=porosity, verbose=verbose)
    model_closure = build_model_closure(model_name, tensors, porosity)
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
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()

    effective_samples = max(200, num_samples * max(1, num_chains))
    start = time.time()

    if verbose:
        print(f"\n[MCMC] Starting MCMC inference...\n    Using single chain with {effective_samples} samples")

    kernel = NUTS(model_closure, max_tree_depth=10, jit_compile=False, ignore_jit_warnings=True)
    mcmc = MCMC(
        kernel,
        num_samples=effective_samples,
        warmup_steps=num_warmup,
        num_chains=1,
        mp_context=None,
        disable_progbar=not verbose,
    )
    mcmc.run()
    total = time.time() - start

    samples = mcmc.get_samples()
    timing = {"sampling_time": total, "effective_samples": effective_samples}
    return mcmc, samples, timing


# =============================================================================
# Predictions
# =============================================================================

def predict_vwc_from_alpha_power(alpha_wet, k_samples, p_samples, porosity=DEFAULT_POROSITY):
    alpha_wet = _tensor(alpha_wet).reshape(1, -1)
    k = _tensor(k_samples).reshape(-1, 1).clamp_min(EPS)
    p = _tensor(p_samples).reshape(-1, 1).clamp_min(EPS)
    vwc = porosity * torch.pow((alpha_wet / k).clamp_min(EPS), 1.0 / p)
    return vwc.clamp(min=0.0, max=porosity)


def predict_alpha_from_vwc_power(vwc_true_pct, k_samples, p_samples, porosity=DEFAULT_POROSITY):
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


def predict_vwc_from_alpha_quadratic(alpha_wet, a0_samples, a1_samples, a2_samples, porosity=DEFAULT_POROSITY):
    alpha = _tensor(alpha_wet).reshape(1, -1)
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

    lower = None if vwc_lower is None else _tensor(vwc_lower).detach().cpu().numpy()
    upper = None if vwc_upper is None else _tensor(vwc_upper).detach().cpu().numpy()

    plt.figure(figsize=(6, 6))

    if lower is not None and upper is not None:
        # Enforce monotone bounds around the mean so matplotlib does not crash
        lo = np.minimum(lower, y)
        hi = np.maximum(upper, y)

        yerr_lower = np.maximum(y - lo, 0.0)
        yerr_upper = np.maximum(hi - y, 0.0)
        yerr = np.vstack([yerr_lower, yerr_upper])

        plt.errorbar(x, y, yerr=yerr, fmt="o", capsize=3, alpha=0.8, linewidth=1.2)
    else:
        plt.scatter(x, y, s=60, alpha=0.8, edgecolors="black", linewidth=0.9)

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    plt.plot([lo, hi], [lo, hi], "k--", linewidth=1.5, label="Perfect prediction")

    mae = np.mean(np.abs(y - x))
    rmse = np.sqrt(np.mean((y - x) ** 2))
    denom = np.sum((x - np.mean(x)) ** 2)
    r2 = 1.0 - np.sum((x - y) ** 2) / denom if denom > 0 else np.nan

    plt.xlabel(r"Observed VWC [\%]")
    plt.ylabel(r"Predicted VWC [\%]")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    label = fr"MAE={mae:.2f}\%\nRMSE={rmse:.2f}\%"
    if np.isfinite(r2):
        label += fr"\n$R^2$={r2:.3f}"
    plt.legend(title=label)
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
):
    plt.figure(figsize=(6, 4))

    x = np.asarray(_tensor(vwc_true_pct).detach().cpu().numpy())
    y = np.asarray(_tensor(alpha_wet_obs).detach().cpu().numpy())

    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]

    plt.scatter(x_sorted, y_sorted, s=24, alpha=0.55, label=r"Observed $\alpha_{wet}$")

    if alpha_pred_svi_samples is not None:
        svi = _tensor(alpha_pred_svi_samples).detach().cpu().numpy()
        svi = svi[:, order]
        svi_mean = np.mean(svi, axis=0)
        svi_lo = np.quantile(svi, 0.05, axis=0)
        svi_hi = np.quantile(svi, 0.95, axis=0)
        plt.plot(x_sorted, svi_mean, linewidth=2, label="SVI mean")
        plt.fill_between(x_sorted, svi_lo, svi_hi, alpha=0.20, label=r"SVI 90\% CI")

    if alpha_pred_mcmc_samples is not None:
        mcmc = _tensor(alpha_pred_mcmc_samples).detach().cpu().numpy()
        mcmc = mcmc[:, order]
        mcmc_mean = np.mean(mcmc, axis=0)
        mcmc_lo = np.quantile(mcmc, 0.05, axis=0)
        mcmc_hi = np.quantile(mcmc, 0.95, axis=0)
        plt.plot(x_sorted, mcmc_mean, linewidth=2, linestyle="--", label="MCMC mean")
        plt.fill_between(x_sorted, mcmc_lo, mcmc_hi, alpha=0.18, label=r"MCMC 90\% CI")

    plt.xlabel(r"VWC [\%]")
    plt.ylabel(r"$\alpha_{wet}$ [Np/m]")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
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


# =============================================================================
# Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model", choices=["power", "quadratic", "both"], default="power")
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
    p.add_argument("--quiet", action="store_true")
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

    model_names = ["power", "quadratic"] if args.model == "both" else [args.model]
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
                    _, mcmc_samples, timing = fit_mcmc_model(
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

            if verbose:
                print(f"[POWER] SVI VWC RMSE: {metrics_svi['rmse']:.3f}%")
                if metrics_mcmc is not None:
                    print(f"[POWER] MCMC VWC RMSE: {metrics_mcmc['rmse']:.3f}%")

        elif model_name == "quadratic":
            svi_draws = svi_parameter_samples(
                guide,
                model_closure,
                num_samples=args.prediction_samples,
                return_sites=["a0", "a1", "a2"],
            )
            a0_samples_svi = svi_draws["a0"]
            a1_samples_svi = svi_draws["a1"]
            a2_samples_svi = svi_draws["a2"]

            if verbose:
                print(f"[QUAD-SVI] a0={float(a0_samples_svi.mean()):.4f} ± {float(a0_samples_svi.std()):.4f}")
                print(f"[QUAD-SVI] a1={float(a1_samples_svi.mean()):.3f} ± {float(a1_samples_svi.std()):.3f}")
                print(f"[QUAD-SVI] a2={float(a2_samples_svi.mean()):.3f} ± {float(a2_samples_svi.std()):.3f}")

            alpha_pred_svi_samples = predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples_svi, a1_samples_svi, a2_samples_svi, args.porosity)
            alpha_pred_svi = alpha_pred_svi_samples.mean(dim=0)
            vwc_pred_svi_samples = predict_vwc_from_alpha_quadratic(alpha_wet_obs, a0_samples_svi, a1_samples_svi, a2_samples_svi, args.porosity) * 100.0
            vwc_pred_svi = vwc_pred_svi_samples.mean(dim=0)
            vwc_pred_svi_lower = torch.quantile(vwc_pred_svi_samples, 0.05, dim=0)
            vwc_pred_svi_upper = torch.quantile(vwc_pred_svi_samples, 0.95, dim=0)

            mcmc_bundle = None
            metrics_mcmc = None

            if not args.skip_mcmc:
                try:
                    _, mcmc_samples, timing = fit_mcmc_model(
                        model_closure,
                        num_samples=args.mcmc_samples,
                        num_warmup=args.mcmc_warmup,
                        num_chains=args.mcmc_chains,
                        seed=args.seed,
                        verbose=verbose,
                    )
                    a0_samples_mcmc = mcmc_samples["a0"].detach().cpu()
                    a1_samples_mcmc = mcmc_samples["a1"].detach().cpu()
                    a2_samples_mcmc = mcmc_samples["a2"].detach().cpu()

                    if verbose:
                        print(f"[QUAD-MCMC] a0={float(a0_samples_mcmc.mean()):.4f}, "
                              f"a1={float(a1_samples_mcmc.mean()):.3f}, "
                              f"a2={float(a2_samples_mcmc.mean()):.3f}")

                    alpha_pred_mcmc_samples = predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, args.porosity)
                    alpha_pred_mcmc = alpha_pred_mcmc_samples.mean(dim=0)

                    vwc_pred_mcmc_samples = predict_vwc_from_alpha_quadratic(alpha_wet_obs, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, args.porosity) * 100.0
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

            if verbose:
                print(f"[QUADRATIC] SVI Alpha RMSE: {metrics_svi['rmse_alpha']:.4f} Np/m")
                print(f"[QUADRATIC] SVI VWC RMSE: {metrics_svi['rmse']:.3f}%")
                if metrics_mcmc is not None:
                    print(f"[QUADRATIC] MCMC Alpha RMSE: {metrics_mcmc['rmse_alpha']:.4f} Np/m")
                    print(f"[QUADRATIC] MCMC VWC RMSE: {metrics_mcmc['rmse']:.3f}%")

    # choose best model
    if args.model == "both":
        best_model = min(results.keys(), key=lambda m: results[m]["svi"]["metrics"]["rmse"])
    else:
        best_model = model_names[0]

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
                title=f"{model_name.title()} α_wet fit",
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
    else:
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
            else:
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
        "porosity": args.porosity,
        "models_trained": list(results.keys()),
        "best_model": best_model,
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

    save_json(out_dir / "run_summary_comprehensive.json", summary)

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