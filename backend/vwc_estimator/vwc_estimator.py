from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def load_alpha_wet_data(csv_path: Path, verbose: bool = True) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"vwc", "alpha_wet"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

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
    std_raw = df["alpha_wet_std"].to_numpy(dtype=float) if "alpha_wet_std" in df.columns else np.full_like(alpha_raw, ALPHA_WET_STD_FLOOR)
    std_raw = np.maximum(std_raw, ALPHA_WET_STD_FLOOR)

    vwc_obs = torch.tensor(vwc_raw, dtype=torch.float32)
    alpha_wet_obs = torch.tensor(alpha_raw, dtype=torch.float32)
    alpha_wet_std = torch.tensor(std_raw, dtype=torch.float32)

    vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
    saturation_ratio = (vwc_fraction / porosity).clamp(min=EPS, max=1.0)

    if verbose:
        print(f"[DEBUG] Raw VWC from CSV: {vwc_raw}")
        print(f"[DEBUG] VWC interpreted as {'percentage' if vwc_raw.max() > 1.0 else 'fraction'}: {vwc_obs}")
        print(f"[DEBUG] Alpha_wet: {alpha_wet_obs}")
        print(f"[DEBUG] Saturation ratios: {saturation_ratio}")

    return vwc_obs, alpha_wet_obs, alpha_wet_std, saturation_ratio


# =========================
# Forward models
# =========================

def delta_alpha_vwc_model(vwc_fraction: torch.Tensor, k: torch.Tensor, p: torch.Tensor, porosity: float = DEFAULT_POROSITY) -> torch.Tensor:
    s = (vwc_fraction / porosity).clamp(min=0.0, max=1.0)
    return (k * torch.pow(s.clamp_min(EPS), p)).clamp_min(EPS)


def delta_alpha_vwc_model_quadratic(vwc_fraction: torch.Tensor, a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, porosity: float = DEFAULT_POROSITY) -> torch.Tensor:
    s = (vwc_fraction / porosity).clamp(min=0.0, max=1.0)
    return a0 + a1 * s + a2 * s**2


# =========================
# Pyro models
# =========================

def model_vwc_attenuation_power(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)
    k = pyro.sample("k", dist.LogNormal(torch.tensor(1.0), torch.tensor(0.6)))
    p_raw = pyro.sample("p_raw", dist.Normal(torch.tensor(0.0), torch.tensor(0.5)))
    p = 1.0 + torch.nn.functional.softplus(p_raw)
    pyro.deterministic("p", p)
    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(0.2)))

    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model(vwc_fraction, k, p, porosity)
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2 + (0.05 * pred).clamp_min(0.0) ** 2)
        pyro.sample("alpha_wet", dist.Normal(pred, total_std), obs=alpha_wet_obs)


def model_vwc_attenuation_power_unconditioned(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)
    k = pyro.sample("k", dist.LogNormal(torch.tensor(1.0), torch.tensor(0.6)))
    p_raw = pyro.sample("p_raw", dist.Normal(torch.tensor(0.0), torch.tensor(0.5)))
    p = 1.0 + torch.nn.functional.softplus(p_raw)
    pyro.deterministic("p", p)
    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model(vwc_fraction, k, p, porosity)
        return pyro.sample("alpha_wet_obs", dist.Normal(pred, alpha_wet_std))


def model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)
    # Broad but informative priors matching a hump-shaped empirical curve
    a0 = pyro.sample("a0", dist.Normal(torch.tensor(-1.0), torch.tensor(2.0)))
    a1 = pyro.sample("a1", dist.Normal(torch.tensor(12.0), torch.tensor(8.0)))
    a2 = pyro.sample("a2", dist.Normal(torch.tensor(-4.0), torch.tensor(8.0)))
    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(0.3)))

    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model_quadratic(vwc_fraction, a0, a1, a2, porosity)
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2)
        pyro.sample("alpha_wet", dist.Normal(pred, total_std), obs=alpha_wet_obs)


def model_vwc_attenuation_quadratic_unconditioned(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    n = len(vwc_obs)
    a0 = pyro.sample("a0", dist.Normal(torch.tensor(-1.0), torch.tensor(2.0)))
    a1 = pyro.sample("a1", dist.Normal(torch.tensor(12.0), torch.tensor(8.0)))
    a2 = pyro.sample("a2", dist.Normal(torch.tensor(-4.0), torch.tensor(8.0)))
    with pyro.plate("data", n):
        vwc_fraction = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        pred = delta_alpha_vwc_model_quadratic(vwc_fraction, a0, a1, a2, porosity)
        return pyro.sample("alpha_wet_obs", dist.Normal(pred, alpha_wet_std))


def build_model_closure(model_name: str, tensors, porosity: float):
    vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors

    if model_name == "power":
        return lambda: model_vwc_attenuation_power(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    if model_name == "quadratic":
        return lambda: model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    raise ValueError(f"Unsupported model: {model_name}")


# =========================
# Training helpers
# =========================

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


def fit_svi_model(df: pd.DataFrame, *, model_name: str, total_steps: int, lr: float, seed: int,
                  porosity: float, training_scheme: str, verbose: bool):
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
            phase_losses = _run_svi_phase(svi, steps=phase["steps"], verbose=verbose, phase_name=f"{model_name.upper()}-{phase['name']}")
            losses.extend(phase_losses)
            phase_ranges.append({"name": phase["name"], "start_step": step0 + 1, "end_step": step0 + len(phase_losses), "lr": phase_lr})
            step0 += len(phase_losses)

    timing = {"training_time": time.time() - start}
    train_info = {"losses": losses, "final_loss": losses[-1] if losses else None, "phase_ranges": phase_ranges, "total_steps": len(losses), "timing": timing}
    return guide, tensors, train_info, model_closure


def fit_mcmc_model(model_closure, *, num_samples: int, num_warmup: int, num_chains: int, seed: int, verbose: bool):
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    effective_samples = max(200, num_samples * max(1, num_chains))
    start = time.time()
    if verbose:
        print(f"\n[MCMC] Starting MCMC inference...\n    Using single chain with {effective_samples} samples")
    kernel = NUTS(model_closure, max_tree_depth=10, jit_compile=False, ignore_jit_warnings=True)
    mcmc = MCMC(kernel, num_samples=effective_samples, warmup_steps=num_warmup, num_chains=1, mp_context=None)
    mcmc.run()
    total = time.time() - start
    samples = mcmc.get_samples()
    timing = {"sampling_time": total, "effective_samples": effective_samples}
    return mcmc, samples, timing


# =========================
# Predictions
# =========================

def predict_vwc_from_alpha_power(alpha_wet, k_samples, p_samples, porosity=DEFAULT_POROSITY):
    alpha_wet = torch.as_tensor(alpha_wet, dtype=torch.float32).reshape(1, -1)
    k = torch.as_tensor(k_samples, dtype=torch.float32).reshape(-1, 1).clamp_min(EPS)
    p = torch.as_tensor(p_samples, dtype=torch.float32).reshape(-1, 1).clamp_min(EPS)
    vwc = porosity * torch.pow((alpha_wet / k).clamp_min(EPS), 1.0 / p)
    return vwc.clamp(min=0.0, max=porosity)


def predict_alpha_from_vwc_power(vwc_true_pct, k_samples, p_samples, porosity=DEFAULT_POROSITY):
    vwc_fraction = torch.as_tensor(vwc_true_pct, dtype=torch.float32) / 100.0
    k = torch.as_tensor(k_samples, dtype=torch.float32).reshape(-1, 1)
    p = torch.as_tensor(p_samples, dtype=torch.float32).reshape(-1, 1)
    return delta_alpha_vwc_model(vwc_fraction.reshape(1, -1), k, p, porosity)


def predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples, a1_samples, a2_samples, porosity=DEFAULT_POROSITY):
    vwc_fraction = torch.as_tensor(vwc_true_pct, dtype=torch.float32) / 100.0
    s = (vwc_fraction / porosity).clamp(min=0.0, max=1.0).reshape(1, -1)
    a0 = torch.as_tensor(a0_samples, dtype=torch.float32).reshape(-1, 1)
    a1 = torch.as_tensor(a1_samples, dtype=torch.float32).reshape(-1, 1)
    a2 = torch.as_tensor(a2_samples, dtype=torch.float32).reshape(-1, 1)
    return a0 + a1 * s + a2 * s**2


def predict_vwc_from_alpha_quadratic(alpha_wet, a0_samples, a1_samples, a2_samples, porosity=DEFAULT_POROSITY):
    alpha = torch.as_tensor(alpha_wet, dtype=torch.float32).reshape(1, -1)
    a0 = torch.as_tensor(a0_samples, dtype=torch.float32).reshape(-1, 1)
    a1 = torch.as_tensor(a1_samples, dtype=torch.float32).reshape(-1, 1)
    a2 = torch.as_tensor(a2_samples, dtype=torch.float32).reshape(-1, 1)

    # Solve a2*s^2 + a1*s + (a0-alpha)=0
    disc = a1**2 - 4.0 * a2 * (a0 - alpha)
    disc = torch.clamp(disc, min=0.0)
    sqrt_disc = torch.sqrt(disc)
    denom = 2.0 * torch.where(torch.abs(a2) < EPS, torch.full_like(a2, EPS), a2)
    r1 = (-a1 + sqrt_disc) / denom
    r2 = (-a1 - sqrt_disc) / denom

    def choose(root_a, root_b):
        pred_a = a0 + a1 * root_a + a2 * root_a**2
        pred_b = a0 + a1 * root_b + a2 * root_b**2
        err_a = torch.abs(pred_a - alpha)
        err_b = torch.abs(pred_b - alpha)
        valid_a = (root_a >= 0.0) & (root_a <= 1.0)
        valid_b = (root_b >= 0.0) & (root_b <= 1.0)
        chosen = torch.where(valid_a & ~valid_b, root_a, torch.where(valid_b & ~valid_a, root_b, torch.where(err_a <= err_b, root_a, root_b)))
        return chosen.clamp(min=0.0, max=1.0)

    s = choose(r1, r2)

    # Linear fallback if a2 is near zero
    linear_mask = torch.abs(a2) < 1e-5
    s_linear = ((alpha - a0) / torch.where(torch.abs(a1) < EPS, torch.full_like(a1, EPS), a1)).clamp(min=0.0, max=1.0)
    s = torch.where(linear_mask, s_linear, s)
    return (porosity * s).clamp(min=0.0, max=porosity)


# =========================
# Posterior utilities
# =========================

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


# =========================
# Plots
# =========================

def plot_training_curve(losses: List[float], out_path: Path, phase_ranges: Optional[List[Dict]] = None, title_suffix: str = ""):
    plt.figure(figsize=(8, 4))
    plt.plot(losses, linewidth=1.5)
    if phase_ranges:
        for phase in phase_ranges:
            plt.axvline(phase["end_step"], linestyle="--", alpha=0.3)
    plt.xlabel("Step")
    plt.ylabel("ELBO")
    plt.title(f"Training Curve{title_suffix}")
    plt.grid(True, alpha=0.3)
    _savefig(out_path)


def plot_vwc_predictions_vs_observations(vwc_true, vwc_pred, out_path: Path, vwc_lower=None, vwc_upper=None, title: str = "VWC Predictions vs Observations"):
    x = torch.as_tensor(vwc_true, dtype=torch.float32).detach().cpu().numpy()
    y = torch.as_tensor(vwc_pred, dtype=torch.float32).detach().cpu().numpy()
    lo = None if vwc_lower is None else torch.as_tensor(vwc_lower, dtype=torch.float32).detach().cpu().numpy()
    hi = None if vwc_upper is None else torch.as_tensor(vwc_upper, dtype=torch.float32).detach().cpu().numpy()

    plt.figure(figsize=(6, 6))
    if lo is not None and hi is not None:
        yerr = np.vstack([y - lo, hi - y])
        plt.errorbar(x, y, yerr=yerr, fmt="o", capsize=3, alpha=0.8)
    else:
        plt.scatter(x, y, s=60, alpha=0.8)
    lo_ax = float(min(x.min(), y.min()))
    hi_ax = float(max(x.max(), y.max()))
    plt.plot([lo_ax, hi_ax], [lo_ax, hi_ax], "k--", linewidth=1.5)
    plt.xlabel("Observed VWC [%]")
    plt.ylabel("Predicted VWC [%]")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    _savefig(out_path)


def plot_alpha_fit(vwc_true_pct, alpha_true, svi_alpha_samples, mcmc_alpha_samples, out_path: Path, title: str):
    x = torch.as_tensor(vwc_true_pct, dtype=torch.float32).detach().cpu().numpy()
    alpha_true_np = torch.as_tensor(alpha_true, dtype=torch.float32).detach().cpu().numpy()

    plt.figure(figsize=(8, 5))
    plt.scatter(x, alpha_true_np, s=25, alpha=0.5, label="Observed α_wet")

    svi_mean = svi_alpha_samples.mean(dim=0).detach().cpu().numpy()
    svi_lo = torch.quantile(svi_alpha_samples, 0.05, dim=0).detach().cpu().numpy()
    svi_hi = torch.quantile(svi_alpha_samples, 0.95, dim=0).detach().cpu().numpy()
    order = np.argsort(x)
    plt.plot(x[order], svi_mean[order], linewidth=2, label="SVI mean")
    plt.fill_between(x[order], svi_lo[order], svi_hi[order], alpha=0.2, label="SVI 90% interval")

    if mcmc_alpha_samples is not None:
        m_mean = mcmc_alpha_samples.mean(dim=0).detach().cpu().numpy()
        m_lo = torch.quantile(mcmc_alpha_samples, 0.05, dim=0).detach().cpu().numpy()
        m_hi = torch.quantile(mcmc_alpha_samples, 0.95, dim=0).detach().cpu().numpy()
        plt.plot(x[order], m_mean[order], linewidth=2, linestyle="--", label="MCMC mean")
        plt.fill_between(x[order], m_lo[order], m_hi[order], alpha=0.15, label="MCMC 90% interval")

    plt.xlabel("VWC [%]")
    plt.ylabel("α_wet [Np/m]")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    _savefig(out_path)


def plot_parameter_posteriors(parameter_sets: Dict[str, torch.Tensor], out_path: Path, title: str):
    n = len(parameter_sets)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5))
    if n == 1:
        axes = [axes]
    for ax, (name, vals) in zip(axes, parameter_sets.items()):
        arr = torch.as_tensor(vals, dtype=torch.float32).detach().cpu().numpy().ravel()
        ax.hist(arr, bins=40, density=True, alpha=0.7)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    _savefig(out_path)


# =========================
# Main
# =========================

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
    vwc_true_pct = torch.tensor(df["vwc"].to_numpy(dtype=float), dtype=torch.float32)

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
        vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors

        if model_name == "power":
            svi_draws = svi_parameter_samples(guide, model_closure, num_samples=args.prediction_samples, return_sites=["k", "p", "p_raw"])
            k_samples_svi = svi_draws["k"]
            p_samples_svi = svi_draws.get("p")
            if p_samples_svi is None:
                p_samples_svi = 1.0 + torch.nn.functional.softplus(svi_draws["p_raw"])
            if verbose:
                print(f"[POWER-SVI] k={float(k_samples_svi.mean()):.4f} ± {float(k_samples_svi.std()):.4f}, p={float(p_samples_svi.mean()):.3f} ± {float(p_samples_svi.std()):.3f}")

            vwc_pred_svi_samples = predict_vwc_from_alpha_power(alpha_wet_obs, k_samples_svi, p_samples_svi, args.porosity) * 100.0
            vwc_pred_svi = vwc_pred_svi_samples.mean(dim=0)
            vwc_pred_svi_lower = torch.quantile(vwc_pred_svi_samples, 0.05, dim=0)
            vwc_pred_svi_upper = torch.quantile(vwc_pred_svi_samples, 0.95, dim=0)
            alpha_pred_svi_samples = predict_alpha_from_vwc_power(vwc_true_pct, k_samples_svi, p_samples_svi, args.porosity)

            mcmc_bundle = None
            vwc_pred_mcmc = None
            vwc_pred_mcmc_lower = None
            vwc_pred_mcmc_upper = None
            alpha_pred_mcmc_samples = None
            if not args.skip_mcmc:
                try:
                    mcmc, mcmc_samples, timing = fit_mcmc_model(model_closure, num_samples=args.mcmc_samples, num_warmup=args.mcmc_warmup, num_chains=args.mcmc_chains, seed=args.seed, verbose=verbose)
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
                    mcmc_bundle = {"mcmc": mcmc, "samples": mcmc_samples, "timing": timing, "k_samples": k_samples_mcmc, "p_samples": p_samples_mcmc,
                                   "vwc_pred": vwc_pred_mcmc, "vwc_pred_lower": vwc_pred_mcmc_lower, "vwc_pred_upper": vwc_pred_mcmc_upper}
                except Exception as e:
                    print(f"[WARNING] Power MCMC failed: {e}")

            metrics_svi = {
                "mae": float(torch.mean(torch.abs(vwc_pred_svi - vwc_true_pct))),
                "rmse": float(torch.sqrt(torch.mean((vwc_pred_svi - vwc_true_pct) ** 2))),
                "mean_ci90_width": float(torch.mean(vwc_pred_svi_upper - vwc_pred_svi_lower)),
                "final_loss": train_info["final_loss"],
            }
            metrics_mcmc = None
            if vwc_pred_mcmc is not None:
                metrics_mcmc = {
                    "mae": float(torch.mean(torch.abs(vwc_pred_mcmc - vwc_true_pct))),
                    "rmse": float(torch.sqrt(torch.mean((vwc_pred_mcmc - vwc_true_pct) ** 2))),
                    "mean_ci90_width": float(torch.mean(vwc_pred_mcmc_upper - vwc_pred_mcmc_lower)),
                }

            results[model_name] = {
                "svi": {"guide": guide, "train_info": train_info, "model_closure": model_closure,
                        "k_samples": k_samples_svi, "p_samples": p_samples_svi,
                        "vwc_pred": vwc_pred_svi, "vwc_pred_samples": vwc_pred_svi_samples,
                        "vwc_pred_lower": vwc_pred_svi_lower, "vwc_pred_upper": vwc_pred_svi_upper,
                        "alpha_pred_samples": alpha_pred_svi_samples, "metrics": metrics_svi},
                "mcmc": mcmc_bundle,
                "mcmc_metrics": metrics_mcmc,
            }
            if verbose:
                print(f"[POWER] SVI VWC RMSE: {metrics_svi['rmse']:.3f}%")
                if metrics_mcmc:
                    print(f"[POWER] MCMC VWC RMSE: {metrics_mcmc['rmse']:.3f}%")

        elif model_name == "quadratic":
            svi_draws = svi_parameter_samples(guide, model_closure, num_samples=args.prediction_samples, return_sites=["a0", "a1", "a2"])
            a0_samples_svi = svi_draws["a0"]
            a1_samples_svi = svi_draws["a1"]
            a2_samples_svi = svi_draws["a2"]
            if verbose:
                print(f"[QUAD-SVI] a0={float(a0_samples_svi.mean()):.4f} ± {float(a0_samples_svi.std()):.4f}")
                print(f"[QUAD-SVI] a1={float(a1_samples_svi.mean()):.3f} ± {float(a1_samples_svi.std()):.3f}")
                print(f"[QUAD-SVI] a2={float(a2_samples_svi.mean()):.3f} ± {float(a2_samples_svi.std()):.3f}")

            alpha_pred_svi_samples = predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples_svi, a1_samples_svi, a2_samples_svi, args.porosity)
            alpha_pred_svi = alpha_pred_svi_samples.mean(dim=0)
            alpha_pred_svi_lower = torch.quantile(alpha_pred_svi_samples, 0.05, dim=0)
            alpha_pred_svi_upper = torch.quantile(alpha_pred_svi_samples, 0.95, dim=0)
            vwc_pred_svi_samples = predict_vwc_from_alpha_quadratic(alpha_wet_obs, a0_samples_svi, a1_samples_svi, a2_samples_svi, args.porosity) * 100.0
            vwc_pred_svi = vwc_pred_svi_samples.mean(dim=0)
            vwc_pred_svi_lower = torch.quantile(vwc_pred_svi_samples, 0.05, dim=0)
            vwc_pred_svi_upper = torch.quantile(vwc_pred_svi_samples, 0.95, dim=0)

            mcmc_bundle = None
            metrics_mcmc = None
            alpha_pred_mcmc_samples = None
            if not args.skip_mcmc:
                try:
                    mcmc, mcmc_samples, timing = fit_mcmc_model(model_closure, num_samples=args.mcmc_samples, num_warmup=args.mcmc_warmup, num_chains=args.mcmc_chains, seed=args.seed, verbose=verbose)
                    a0_samples_mcmc = mcmc_samples["a0"].detach().cpu()
                    a1_samples_mcmc = mcmc_samples["a1"].detach().cpu()
                    a2_samples_mcmc = mcmc_samples["a2"].detach().cpu()
                    if verbose:
                        print(f"[QUAD-MCMC] a0={float(a0_samples_mcmc.mean()):.4f}, a1={float(a1_samples_mcmc.mean()):.3f}, a2={float(a2_samples_mcmc.mean()):.3f}")
                    alpha_pred_mcmc_samples = predict_alpha_from_vwc_quadratic(vwc_true_pct, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, args.porosity)
                    vwc_pred_mcmc_samples = predict_vwc_from_alpha_quadratic(alpha_wet_obs, a0_samples_mcmc, a1_samples_mcmc, a2_samples_mcmc, args.porosity) * 100.0
                    vwc_pred_mcmc = vwc_pred_mcmc_samples.mean(dim=0)
                    vwc_pred_mcmc_lower = torch.quantile(vwc_pred_mcmc_samples, 0.05, dim=0)
                    vwc_pred_mcmc_upper = torch.quantile(vwc_pred_mcmc_samples, 0.95, dim=0)
                    metrics_mcmc = {
                        "mae_alpha": float(torch.mean(torch.abs(alpha_pred_mcmc_samples.mean(dim=0) - alpha_wet_obs))),
                        "rmse_alpha": float(torch.sqrt(torch.mean((alpha_pred_mcmc_samples.mean(dim=0) - alpha_wet_obs) ** 2))),
                        "mae": float(torch.mean(torch.abs(vwc_pred_mcmc - vwc_true_pct))),
                        "rmse": float(torch.sqrt(torch.mean((vwc_pred_mcmc - vwc_true_pct) ** 2))),
                        "mean_ci90_width": float(torch.mean(vwc_pred_mcmc_upper - vwc_pred_mcmc_lower)),
                    }
                    mcmc_bundle = {"mcmc": mcmc, "samples": mcmc_samples, "timing": timing,
                                   "a0_samples": a0_samples_mcmc, "a1_samples": a1_samples_mcmc, "a2_samples": a2_samples_mcmc,
                                   "vwc_pred": vwc_pred_mcmc, "vwc_pred_lower": vwc_pred_mcmc_lower, "vwc_pred_upper": vwc_pred_mcmc_upper}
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
            results[model_name] = {
                "svi": {"guide": guide, "train_info": train_info, "model_closure": model_closure,
                        "a0_samples": a0_samples_svi, "a1_samples": a1_samples_svi, "a2_samples": a2_samples_svi,
                        "vwc_pred": vwc_pred_svi, "vwc_pred_samples": vwc_pred_svi_samples,
                        "vwc_pred_lower": vwc_pred_svi_lower, "vwc_pred_upper": vwc_pred_svi_upper,
                        "alpha_pred_samples": alpha_pred_svi_samples, "metrics": metrics_svi},
                "mcmc": mcmc_bundle,
                "mcmc_metrics": metrics_mcmc,
            }
            if verbose:
                print(f"[QUADRATIC] SVI Alpha RMSE: {metrics_svi['rmse_alpha']:.4f} Np/m")
                print(f"[QUADRATIC] SVI VWC RMSE: {metrics_svi['rmse']:.3f}%")
                if metrics_mcmc:
                    print(f"[QUADRATIC] MCMC Alpha RMSE: {metrics_mcmc['rmse_alpha']:.4f} Np/m")
                    print(f"[QUADRATIC] MCMC VWC RMSE: {metrics_mcmc['rmse']:.3f}%")

    # choose best model
    if args.model == "both":
        # prefer lower SVI VWC RMSE
        best_model = min(results.keys(), key=lambda m: results[m]["svi"]["metrics"]["rmse"])
    else:
        best_model = model_names[0]

    if not args.skip_plots:
        if verbose:
            print("\n[PLOTS] Generating comprehensive plots...")
        for model_name, model_results in results.items():
            model_dir = figs_dir / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            plot_training_curve(model_results["svi"]["train_info"]["losses"], model_dir / f"training_curve_{model_name}.pdf", model_results["svi"]["train_info"].get("phase_ranges"), f" ({model_name.title()} Model)")
            plot_vwc_predictions_vs_observations(vwc_true_pct, model_results["svi"]["vwc_pred"], model_dir / "vwc_predictions_vs_observations_svi.pdf", model_results["svi"].get("vwc_pred_lower"), model_results["svi"].get("vwc_pred_upper"), title=f"{model_name.title()} SVI")
            if model_results["mcmc"] is not None:
                plot_vwc_predictions_vs_observations(vwc_true_pct, model_results["mcmc"]["vwc_pred"], model_dir / "vwc_predictions_vs_observations_mcmc.pdf", model_results["mcmc"].get("vwc_pred_lower"), model_results["mcmc"].get("vwc_pred_upper"), title=f"{model_name.title()} MCMC")

            plot_alpha_fit(vwc_true_pct, alpha_wet_obs, model_results["svi"]["alpha_pred_samples"], None if model_results["mcmc"] is None else (predict_alpha_from_vwc_power(vwc_true_pct, model_results['mcmc']['k_samples'], model_results['mcmc']['p_samples'], args.porosity) if model_name == 'power' else predict_alpha_from_vwc_quadratic(vwc_true_pct, model_results['mcmc']['a0_samples'], model_results['mcmc']['a1_samples'], model_results['mcmc']['a2_samples'], args.porosity)), model_dir / "alpha_fit_svi_mcmc.pdf", title=f"{model_name.title()} α_wet fit")

            if model_name == "power":
                plot_parameter_posteriors({"k (SVI)": model_results["svi"]["k_samples"], "p (SVI)": model_results["svi"]["p_samples"]}, model_dir / "parameter_posteriors_svi.pdf", f"{model_name.title()} SVI posteriors")
                if model_results["mcmc"] is not None:
                    plot_parameter_posteriors({"k (MCMC)": model_results["mcmc"]["k_samples"], "p (MCMC)": model_results["mcmc"]["p_samples"]}, model_dir / "parameter_posteriors_mcmc.pdf", f"{model_name.title()} MCMC posteriors")
            else:
                plot_parameter_posteriors({"a0 (SVI)": model_results["svi"]["a0_samples"], "a1 (SVI)": model_results["svi"]["a1_samples"], "a2 (SVI)": model_results["svi"]["a2_samples"]}, model_dir / "parameter_posteriors_svi.pdf", f"{model_name.title()} SVI posteriors")
                if model_results["mcmc"] is not None:
                    plot_parameter_posteriors({"a0 (MCMC)": model_results["mcmc"]["a0_samples"], "a1 (MCMC)": model_results["mcmc"]["a1_samples"], "a2 (MCMC)": model_results["mcmc"]["a2_samples"]}, model_dir / "parameter_posteriors_mcmc.pdf", f"{model_name.title()} MCMC posteriors")
        if verbose:
            print(f"[PLOTS] Generated comprehensive plots in: {figs_dir}")

    # save payloads
    best = results[best_model]
    if best_model == "power":
        best_params = {"k": {"mean": float(best["svi"]["k_samples"].mean()), "std": float(best["svi"]["k_samples"].std())}, "p": {"mean": float(best["svi"]["p_samples"].mean()), "std": float(best["svi"]["p_samples"].std())}}
        best_post = {"k": best["svi"]["k_samples"], "p": best["svi"]["p_samples"]}
    else:
        best_params = {"a0": {"mean": float(best["svi"]["a0_samples"].mean()), "std": float(best["svi"]["a0_samples"].std())}, "a1": {"mean": float(best["svi"]["a1_samples"].mean()), "std": float(best["svi"]["a1_samples"].std())}, "a2": {"mean": float(best["svi"]["a2_samples"].mean()), "std": float(best["svi"]["a2_samples"].std())}}
        best_post = {"a0": best["svi"]["a0_samples"], "a1": best["svi"]["a1_samples"], "a2": best["svi"]["a2_samples"]}
    save_estimator_payload(out_dir / "vwc_estimator.pt", model_name=best_model, parameters=best_params, posterior=best_post, metrics=best["svi"]["metrics"], porosity=args.porosity)
    save_estimator_payload(out_dir / "posterior_vwc_model_best.pt", model_name=best_model, parameters=best_params, posterior=best_post, metrics=best["svi"]["metrics"], porosity=args.porosity)

    for model_name, model_results in results.items():
        if model_name == "power":
            params = {"k": {"mean": float(model_results["svi"]["k_samples"].mean()), "std": float(model_results["svi"]["k_samples"].std())}, "p": {"mean": float(model_results["svi"]["p_samples"].mean()), "std": float(model_results["svi"]["p_samples"].std())}}
            posterior = {"k": model_results["svi"]["k_samples"], "p": model_results["svi"]["p_samples"]}
        else:
            params = {"a0": {"mean": float(model_results["svi"]["a0_samples"].mean()), "std": float(model_results["svi"]["a0_samples"].std())}, "a1": {"mean": float(model_results["svi"]["a1_samples"].mean()), "std": float(model_results["svi"]["a1_samples"].std())}, "a2": {"mean": float(model_results["svi"]["a2_samples"].mean()), "std": float(model_results["svi"]["a2_samples"].std())}}
            posterior = {"a0": model_results["svi"]["a0_samples"], "a1": model_results["svi"]["a1_samples"], "a2": model_results["svi"]["a2_samples"]}
        save_estimator_payload(out_dir / f"posterior_vwc_model_{model_name}.pt", model_name=model_name, parameters=params, posterior=posterior, metrics=model_results["svi"]["metrics"], porosity=args.porosity)
        if model_results["mcmc"] is not None:
            if model_name == "power":
                mcmc_payload = {"samples": model_results["mcmc"]["samples"], "timing": model_results["mcmc"]["timing"], "parameters": {"k_mean": float(model_results["mcmc"]["k_samples"].mean()), "k_std": float(model_results["mcmc"]["k_samples"].std()), "p_mean": float(model_results["mcmc"]["p_samples"].mean()), "p_std": float(model_results["mcmc"]["p_samples"].std())}}
            else:
                mcmc_payload = {"samples": model_results["mcmc"]["samples"], "timing": model_results["mcmc"]["timing"], "parameters": {"a0_mean": float(model_results["mcmc"]["a0_samples"].mean()), "a0_std": float(model_results["mcmc"]["a0_samples"].std()), "a1_mean": float(model_results["mcmc"]["a1_samples"].mean()), "a1_std": float(model_results["mcmc"]["a1_samples"].std()), "a2_mean": float(model_results["mcmc"]["a2_samples"].mean()), "a2_std": float(model_results["mcmc"]["a2_samples"].std())}}
            torch.save(mcmc_payload, out_dir / f"mcmc_posterior_vwc_{model_name}.pt")

    summary = {"experiment": "vwc_attenuation_estimator", "data_points": len(df), "porosity": args.porosity, "models_trained": list(results.keys()), "best_model": best_model, "results": {}, "files_generated": {"best_model": "posterior_vwc_model_best.pt", "estimator": "vwc_estimator.pt", "summary": "run_summary_comprehensive.json", "figures": str(figs_dir.relative_to(out_dir))}}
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
