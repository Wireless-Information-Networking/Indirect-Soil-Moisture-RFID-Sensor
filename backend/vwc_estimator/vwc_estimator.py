# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Stage 3: VWC Estimation from Moisture-Induced Attenuation                                                                          #
#                                                                                                                                     #
# Implements the parametric VWC-attenuation relationship from Equation (7):                                                          #
# Δα(VWC) = k × (VWC/φ)^p                                                                                                           #
#                                                                                                                                     #
# Where:                                                                                                                              #
#   - k > 0   : attenuation scale [Np/m]                                                                                            #
#   - p ≥ 1   : curvature exponent (captures nonlinearity)                                                                          #
#   - φ = 0.45: soil porosity (known constant for agricultural soils)                                                                #
#   - VWC/φ  : dimensionless saturation ratio ∈ [0,1]                                                                              #
#                                                                                                                                     #
# Input: alpha_wet estimates from Stage 2 (differential or full regression)                                                          #
# Output: Calibrated VWC estimator for deployment                                                                                    #
#                                                                                                                                     #
# Author: Nedal M. Benelmekki                                                                                                         #
# =================================================================================================================================== #

import argparse
import json
import time
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO, Predictive, MCMC, NUTS
from pyro.optim import ClippedAdam
from pyro.infer.autoguide import AutoNormal
import matplotlib.pyplot as plt
from scipy.stats import norm, gaussian_kde, kstest
from scipy.optimize import minimize_scalar

import sys
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from style import style

# =================================================================================================================================== #
# CONFIGURATION
# =================================================================================================================================== #
EPS = 1e-6
DEFAULT_POROSITY = 0.45  # Typical agricultural soil porosity
DEFAULT_RSSI_RESOLUTION_DB = 1.0

# =================================================================================================================================== #
# DATA LOADING & PROCESSING
# =================================================================================================================================== #
def load_alpha_wet_data(csv_path, verbose=True):
    """
    Load Stage 2 results containing alpha_wet estimates and VWC observations.
    
    Expected columns:
    - vwc: VWC observations [%] or [fraction]
    - alpha_wet: moisture-induced attenuation estimates [Np/m] 
    - alpha_wet_std: uncertainty in alpha_wet estimates [Np/m]
    - other metadata columns
    """
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"[INFO] Loaded {len(df)} alpha_wet - VWC pairs from {csv_path}")
        print(f"[INFO] Columns: {list(df.columns)}")
        
        if 'vwc' in df.columns:
            vwc_vals = df['vwc'].values
            print(f"[INFO] VWC range: {vwc_vals.min():.3f} - {vwc_vals.max():.3f}")
            print(f"[INFO] VWC units: {'%' if vwc_vals.max() > 1.0 else 'fraction'}")
        
        if 'alpha_wet' in df.columns:
            alpha_vals = df['alpha_wet'].values
            print(f"[INFO] Alpha_wet range: {alpha_vals.min():.4f} - {alpha_vals.max():.4f} Np/m")
    
    return df

# In prepare_vwc_tensors() function, add better debugging:

def prepare_vwc_tensors(df, porosity=DEFAULT_POROSITY):
    """Convert VWC estimation data to tensors."""
    # VWC processing
    vwc_raw = df['vwc'].values
    print(f"[DEBUG] Raw VWC from CSV: {vwc_raw}")
    
    # **FIX: Don't convert if already in correct range**
    if vwc_raw.max() > 1.0:
        # Values like 4.0, 8.0, 12.0, 16.0, 20.0 - keep as percentage, convert for model
        vwc_obs = torch.tensor(vwc_raw, dtype=torch.float32)  # Keep original values
        print(f"[DEBUG] VWC interpreted as percentage: {vwc_obs}")
    else:
        # Values like 0.04, 0.08 - already fractional
        vwc_obs = torch.tensor(vwc_raw, dtype=torch.float32)
        print(f"[DEBUG] VWC interpreted as fractional: {vwc_obs}")
    
    # Alpha_wet observations  
    alpha_wet_obs = torch.tensor(df['alpha_wet'].values, dtype=torch.float32)
    print(f"[DEBUG] Alpha_wet: {alpha_wet_obs}")
    
    # Alpha_wet uncertainties
    if 'alpha_wet_std' in df.columns:
        alpha_wet_std = torch.tensor(df['alpha_wet_std'].values, dtype=torch.float32).clamp_min(1e-6)
    else:
        alpha_wet_std = torch.full_like(alpha_wet_obs, 0.01)
        print("[WARNING] No alpha_wet_std found, using default uncertainty of 0.01 Np/m")
    
    # **FIX: Saturation ratio calculation**
    if vwc_obs.max() > 1.0:
        # VWC is percentage, convert to fractional for saturation ratio
        vwc_fractional = vwc_obs / 100.0
    else:
        # VWC is already fractional
        vwc_fractional = vwc_obs
    
    saturation_ratio = vwc_fractional / porosity
    saturation_ratio = saturation_ratio.clamp(min=EPS, max=1.0)
    
    print(f"[DEBUG] Saturation ratios: {saturation_ratio}")
    
    return vwc_obs, alpha_wet_obs, alpha_wet_std, saturation_ratio

# =================================================================================================================================== #
# VWC-ATTENUATION MODEL (Equation 7)
# =================================================================================================================================== #
def delta_alpha_vwc_model(vwc_fraction, k, p, porosity=DEFAULT_POROSITY):
    """
    VWC-attenuation relationship: Δα(VWC) = k × (VWC/φ)^p
    
    Args:
        vwc_fraction: VWC as fraction [0,1]
        k: attenuation scale [Np/m] 
        p: curvature exponent [≥1]
        porosity: soil porosity φ [dimensionless]
    
    Returns:
        delta_alpha: moisture-induced attenuation [Np/m]
    """
    saturation_ratio = (vwc_fraction / porosity).clamp(min=EPS, max=1.0)
    return k * torch.pow(saturation_ratio, p)

# Fix the model_vwc_attenuation function:

def model_vwc_attenuation(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    """Bayesian model for VWC-attenuation relationship."""
    N = len(vwc_obs)
    
    # **CRITICAL FIX: Priors that match your data range**
    # Your max alpha_wet = 4.46, so k should be in that range
    k = pyro.sample("k", dist.LogNormal(torch.tensor(1.0), torch.tensor(1.0)))  # LogNormal for positive scale
    
    # **FIX: Better p prior - your data shows strong nonlinearity**
    # p should be around 0.5-2.0 to handle the sharp rise then plateau
    p_raw = pyro.sample("p_raw", dist.Normal(torch.tensor(0.0), torch.tensor(0.5)))
    p = 1.0 + torch.nn.functional.softplus(p_raw)  # Ensures p > 1.0
    pyro.deterministic("p", p)

    # **FIX: Adaptive noise scaling based on data magnitude**
    # Your uncertainties are ~0.04-0.13, so noise should be similar scale
    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(0.2)))
    
    with pyro.plate("data_plate", N):
        # Ensure VWC is fractional for model
        vwc_fractional = vwc_obs / 100.0 if vwc_obs.max() > 1.0 else vwc_obs
        
        # **DEBUG: Print what goes into the model**
        if hasattr(vwc_fractional, 'shape'):
            print(f"[DEBUG-MODEL] VWC fractional: {vwc_fractional}")
            print(f"[DEBUG-MODEL] k sample: {k}, p sample: {p}")
        
        # VWC-attenuation relationship
        alpha_wet_pred = delta_alpha_vwc_model(vwc_fractional, k, p, porosity)
        
        # **DEBUG: Check predictions**
        if hasattr(alpha_wet_pred, 'shape'):
            print(f"[DEBUG-MODEL] Alpha predicted: {alpha_wet_pred}")
            print(f"[DEBUG-MODEL] Alpha observed: {alpha_wet_obs}")

        # **FIX: Heteroskedastic noise - larger uncertainties for larger values**
        # Your data shows larger std for larger alpha_wet values
        relative_noise = 0.05  # 5% relative uncertainty
        total_std = torch.sqrt(alpha_wet_std**2 + obs_noise_scale**2 + (relative_noise * alpha_wet_pred)**2)
        
        # Likelihood
        pyro.sample("alpha_wet", dist.Normal(alpha_wet_pred, total_std), obs=alpha_wet_obs)

def model_vwc_attenuation_unconditioned(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    """Unconditioned version for posterior predictive sampling."""
    N = len(vwc_obs)
    
    # Same priors
    k = pyro.sample("k", dist.HalfNormal(torch.tensor(0.1)))
    p_unconstrained = pyro.sample("p_unconstrained", dist.Normal(torch.tensor(2.0), torch.tensor(1.0)))
    p = torch.nn.functional.softplus(p_unconstrained) + 1.0
    pyro.deterministic("p", p)
    
    with pyro.plate("data_plate", N):
        # VWC-attenuation relationship
        alpha_wet_pred = delta_alpha_vwc_model(vwc_obs, k, p, porosity)
        
        # Sample synthetic observations
        alpha_wet_synthetic = pyro.sample("alpha_wet_obs", dist.Normal(alpha_wet_pred, alpha_wet_std))
        
        return alpha_wet_synthetic

# =================================================================================================================================== #
# TRAINING FUNCTIONS
# =================================================================================================================================== #
def _build_vwc_model_closure(tensors, *, porosity=DEFAULT_POROSITY):
    """Build model closure for VWC estimation."""
    vwc_obs, alpha_wet_obs, alpha_wet_std, saturation_ratio = tensors
    
    def _model():
        return model_vwc_attenuation(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    
    return _model

def _build_vwc_model_unconditioned(tensors, *, porosity=DEFAULT_POROSITY):
    """Build unconditioned model for posterior predictive sampling."""
    vwc_obs, alpha_wet_obs, alpha_wet_std, saturation_ratio = tensors
    
    def _model():
        return model_vwc_attenuation_unconditioned(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    
    return _model

def _run_svi_phase(model_closure, guide, *, steps, lr, clip_norm=5.0, verbose=True, phase_name="phase"):
    """Run one SVI training phase."""

    # **WITH ENHANCED CLIPPED OPTIMIZER:**
    optimizer = pyro.optim.ClippedAdam({
        "lr": lr,
        "clip_norm": clip_norm,
        "weight_decay": 1e-4,      # L2 regularization
        "betas": (0.9, 0.999),     # Adam momentum
        "eps": 1e-8                # Numerical stability
    })

    svi = SVI(model_closure, guide, optimizer, Trace_ELBO())
    
    losses = []
    for step in range(int(steps)):
        loss = svi.step()
        losses.append(float(loss))
        
        if verbose and ((step % 250) == 0 or step == steps - 1):
            window = min(100, len(losses))
            avg_loss = float(np.mean(losses[-window:]))
            print(f"[{phase_name}] step {step+1:>5d}/{steps:<5d} | ELBO: {loss:>12.3f} | Avg(100): {avg_loss:>12.3f}")
    
    return losses

def default_training_scheme(total_steps=4000):
    """Default training schedule for VWC estimation."""
    total_steps = int(total_steps)
    s1 = max(300, int(0.25 * total_steps))
    s2 = max(800, int(0.60 * total_steps))
    s3 = max(200, total_steps - s1 - s2)
    s3 += total_steps - (s1 + s2 + s3)  # Adjust for rounding
    
    return [
        {"name": "warmup",     "steps": s1, "lr": 1e-2, "clip_norm": 5.0},   # Tight clipping for exploration
        {"name": "main_fit",   "steps": s2, "lr": 5e-3, "clip_norm": 10.0},  # Standard clipping
        {"name": "fine_tune",  "steps": s3, "lr": 2e-3, "clip_norm": 2.0},   # Very tight for precision
    ]

def fit_vwc_estimator(df, *, total_steps=4000, lr=5e-3, seed=0, porosity=DEFAULT_POROSITY,
                     training_scheme="three_phase", verbose=True):
    """
    Fit VWC estimator using Stage 2 alpha_wet estimates.
    
    Args:
        df: DataFrame with columns vwc, alpha_wet, alpha_wet_std
        total_steps: Total SVI training steps
        lr: Base learning rate
        seed: Random seed
        porosity: Soil porosity φ
        training_scheme: "single" or "three_phase"
        verbose: Print training progress
    
    Returns:
        guide: Trained variational guide
        mapping: Model configuration
        tensors: Input data tensors
        train_info: Training diagnostics
        model_closure: Model closure function
    """
    start_time = time.time()
    
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    
    # Prepare data
    tensors = prepare_vwc_tensors(df, porosity=porosity)
    model_closure = _build_vwc_model_closure(tensors, porosity=porosity)
    
    guide = AutoNormal(model_closure)
    
    # Training schedule
    if training_scheme == "single":
        schedule = [{"name": "single", "steps": int(total_steps), "lr": float(lr)}]
    elif training_scheme == "three_phase":
        schedule = default_training_scheme(total_steps)
        if lr is not None:
            schedule = [
                {"name": "warmup",    "steps": schedule[0]["steps"], "lr": float(2.0 * lr)},
                {"name": "main_fit",  "steps": schedule[1]["steps"], "lr": float(lr)},
                {"name": "fine_tune", "steps": schedule[2]["steps"], "lr": float(0.4 * lr)},
            ]
    
    # Training
    training_start = time.time()
    all_losses = []
    phase_ranges = []
    global_step = 0
    
    for phase in schedule:
        if verbose:
            print(f"\n[VWC-EST] Starting phase: {phase['name']} | steps={phase['steps']} | lr={phase['lr']}")
        
        # **ADD: Get clip_norm from phase or use default**
        clip_norm = phase.get('clip_norm', 10.0)
        
        phase_losses = _run_svi_phase(
            model_closure, guide, 
            steps=phase["steps"], 
            lr=phase["lr"], 
            clip_norm=clip_norm,  # **ADD THIS PARAMETER**
            verbose=verbose, 
            phase_name=f"VWC-{phase['name']}"
        )
        
        all_losses.extend(phase_losses)
        phase_ranges.append({
            "name": phase["name"],
            "start_step": global_step + 1,
            "end_step": global_step + len(phase_losses),
            "lr": phase["lr"]
        })
        global_step += len(phase_losses)
    
    end_time = time.time()
    
    # Training info
    train_info = {
        "losses": all_losses,
        "schedule": schedule,
        "phase_ranges": phase_ranges,
        "total_steps": len(all_losses),
        "final_loss": all_losses[-1] if all_losses else None,
        "timing": {
            "total_time": end_time - start_time,
            "training_time": end_time - training_start,
            "setup_time": training_start - start_time,
            "samples_per_second": len(all_losses) / (end_time - training_start)
        }
    }
    
    mapping = {
        "model": "vwc_attenuation_estimator",
        "porosity": float(porosity),
        "training_scheme": training_scheme,
        "data_points": len(df)
    }
    
    return guide, mapping, tensors, train_info, model_closure

# =================================================================================================================================== #
# MCMC TRAINING
# =================================================================================================================================== #
def fit_mcmc_vwc_estimator(tensors, model_closure, *, num_samples=2000, num_warmup=1000, 
                          num_chains=2, max_tree_depth=10, seed=0, verbose=True):
    """MCMC training for VWC estimator."""
    if verbose:
        print(f"\n[MCMC-VWC] Starting MCMC inference...")
        print(f"    Using single chain with {num_samples * num_chains} samples")
    
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    
    start_time = time.time()
    
    # Force single chain
    effective_samples = num_samples * num_chains
    
    nuts_kernel = NUTS(model_closure, 
                      max_tree_depth=max_tree_depth,
                      jit_compile=False,
                      ignore_jit_warnings=True)
    
    mcmc = MCMC(nuts_kernel,
               num_samples=effective_samples,
               warmup_steps=num_warmup,
               num_chains=1,
               mp_context=None)
    
    warmup_start = time.time()
    if verbose:
        print(f"[MCMC-VWC] Running sampling...")
    
    mcmc.run()
    
    end_time = time.time()
    samples = mcmc.get_samples()
    
    # FIX: Ensure 'p' parameter is available by computing it from p_unconstrained
    if 'p' not in samples and 'p_unconstrained' in samples:
        samples['p'] = torch.nn.functional.softplus(samples['p_unconstrained']) + 1.0
        if verbose:
            print("[MCMC-VWC] Computed 'p' from 'p_unconstrained'")
    
    timing_info = {
        "total_time": end_time - start_time,
        "setup_time": warmup_start - start_time,
        "sampling_time": end_time - warmup_start,
        "samples_per_second": effective_samples / (end_time - warmup_start),
        "effective_samples": effective_samples
    }
    
    if verbose:
        print(f"[MCMC-VWC] Completed in {timing_info['total_time']:.1f}s")
        if 'k' in samples and 'p' in samples:
            print(f"[MCMC-VWC] Parameter means: k={samples['k'].mean():.4f}, p={samples['p'].mean():.3f}")
    
    return mcmc, samples, timing_info

# =================================================================================================================================== #
# POSTERIOR ANALYSIS & METRICS  
# =================================================================================================================================== #
def posterior_summary(guide, model_closure, *, num_samples=3000, site_names=None):
    """Generate posterior summary statistics."""
    predictive = Predictive(model_closure, guide=guide, num_samples=num_samples, return_sites=site_names)
    samples = predictive()
    
    out = {}
    for k, v in samples.items():
        if site_names and k not in site_names:
            continue
        v = v.detach().cpu()
        out[k] = {
            "mean": v.mean(dim=0),
            "sd": v.std(dim=0).clamp_min(1e-6),
            "q025": v.quantile(0.025, dim=0),
            "q975": v.quantile(0.975, dim=0)
        }
    return out

def compute_vwc_metrics(vwc_true, alpha_wet_true, alpha_wet_pred_samples, vwc_pred_samples=None, 
                       confidence_levels=[0.5, 0.8, 0.9, 0.95]):
    """Compute comprehensive metrics for VWC estimation."""
    
    # Convert to numpy
    vwc_true = vwc_true.detach().cpu().numpy() if torch.is_tensor(vwc_true) else np.array(vwc_true)
    alpha_wet_true = alpha_wet_true.detach().cpu().numpy() if torch.is_tensor(alpha_wet_true) else np.array(alpha_wet_true)
    alpha_wet_pred_samples = alpha_wet_pred_samples.detach().cpu().numpy() if torch.is_tensor(alpha_wet_pred_samples) else np.array(alpha_wet_pred_samples)
    
    # Alpha_wet prediction metrics
    alpha_wet_mean = np.mean(alpha_wet_pred_samples, axis=0)
    alpha_residuals = alpha_wet_true - alpha_wet_mean
    
    alpha_mae = np.mean(np.abs(alpha_residuals))
    alpha_rmse = np.sqrt(np.mean(alpha_residuals**2))
    
    # R-squared for alpha_wet
    alpha_ss_res = np.sum(alpha_residuals**2)
    alpha_ss_tot = np.sum((alpha_wet_true - np.mean(alpha_wet_true))**2)
    alpha_r2 = 1 - (alpha_ss_res / alpha_ss_tot) if alpha_ss_tot > 0 else 0.0
    
    metrics = {
        'alpha_wet_MAE': float(alpha_mae),
        'alpha_wet_RMSE': float(alpha_rmse),
        'alpha_wet_R2': float(alpha_r2),
        'n_samples': int(len(vwc_true)),
        'n_posterior_samples': int(alpha_wet_pred_samples.shape[0])
    }
    
    # VWC prediction metrics (if VWC predictions provided)
    if vwc_pred_samples is not None:
        vwc_pred_samples = vwc_pred_samples.detach().cpu().numpy() if torch.is_tensor(vwc_pred_samples) else np.array(vwc_pred_samples)
        vwc_mean = np.mean(vwc_pred_samples, axis=0)
        vwc_residuals = vwc_true - vwc_mean
        
        vwc_mae = np.mean(np.abs(vwc_residuals))
        vwc_rmse = np.sqrt(np.mean(vwc_residuals**2))
        
        # R-squared for VWC
        vwc_ss_res = np.sum(vwc_residuals**2)
        vwc_ss_tot = np.sum((vwc_true - np.mean(vwc_true))**2)
        vwc_r2 = 1 - (vwc_ss_res / vwc_ss_tot) if vwc_ss_tot > 0 else 0.0
        
        metrics.update({
            'vwc_MAE': float(vwc_mae),
            'vwc_RMSE': float(vwc_rmse),
            'vwc_R2': float(vwc_r2)
        })
        
        # Coverage probabilities for VWC
        for conf_level in confidence_levels:
            alpha = 1 - conf_level
            lower_q = alpha / 2
            upper_q = 1 - alpha / 2
            
            vwc_lower = np.quantile(vwc_pred_samples, lower_q, axis=0)
            vwc_upper = np.quantile(vwc_pred_samples, upper_q, axis=0)
            
            coverage = np.mean((vwc_true >= vwc_lower) & (vwc_true <= vwc_upper))
            width = np.mean(vwc_upper - vwc_lower)
            
            metrics[f'vwc_PICP_{int(conf_level*100)}'] = float(coverage)
            metrics[f'vwc_Width_{int(conf_level*100)}'] = float(width)
    
    return metrics

# =================================================================================================================================== #
# VWC PREDICTION FUNCTIONS
# =================================================================================================================================== #
def predict_vwc_from_alpha_wet(alpha_wet_values, k_samples, p_samples, porosity=DEFAULT_POROSITY, 
                               method="numerical"):
    """
    Predict VWC from alpha_wet using the inverse of Δα(VWC) = k × (VWC/φ)^p
    
    Args:
        alpha_wet_values: Observed alpha_wet values [Np/m]
        k_samples: Posterior samples of k parameter
        p_samples: Posterior samples of p parameter  
        porosity: Soil porosity φ
        method: "numerical" or "analytical" (if p=2)
    
    Returns:
        vwc_pred_samples: VWC predictions [n_posterior_samples, n_observations]
    """
    alpha_wet_values = torch.tensor(alpha_wet_values) if not torch.is_tensor(alpha_wet_values) else alpha_wet_values
    k_samples = torch.tensor(k_samples) if not torch.is_tensor(k_samples) else k_samples
    p_samples = torch.tensor(p_samples) if not torch.is_tensor(p_samples) else p_samples
    
    n_posterior = len(k_samples)
    n_obs = len(alpha_wet_values)
    
    vwc_predictions = torch.zeros(n_posterior, n_obs)
    
    for i in range(n_posterior):
        k_i = k_samples[i]
        p_i = p_samples[i]
        
        for j in range(n_obs):
            alpha_wet_j = alpha_wet_values[j]
            
            if method == "analytical" and torch.abs(p_i - 2.0) < 1e-3:
                # Analytical solution for p ≈ 2: VWC = φ × √(alpha_wet / k)
                saturation_ratio = torch.sqrt(torch.clamp(alpha_wet_j / k_i, min=0.0, max=1.0))
                vwc_pred = porosity * saturation_ratio
            else:
                # Numerical solution: solve VWC such that k × (VWC/φ)^p = alpha_wet
                def objective(vwc_candidate):
                    if vwc_candidate <= 0:
                        return float('inf')
                    if vwc_candidate >= porosity:
                        vwc_candidate = porosity - 1e-6
                    
                    sat_ratio = vwc_candidate / porosity
                    predicted_alpha = float(k_i) * (sat_ratio ** float(p_i))
                    return (predicted_alpha - float(alpha_wet_j))**2
                
                # Numerical optimization
                from scipy.optimize import minimize_scalar
                result = minimize_scalar(objective, bounds=(1e-6, porosity - 1e-6), method='bounded')
                vwc_pred = torch.tensor(result.x)
            
            vwc_predictions[i, j] = vwc_pred.clamp(min=0.0, max=porosity)
    
    return vwc_predictions


# Add this function after the model definition:

def predict_vwc_from_alpha(alpha_wet, k, p, porosity):
    """
    Solve inverse problem: VWC = φ × (Δα/k)^(1/p)
    
    Args:
        alpha_wet: Observed attenuation [Np/m]
        k: Scale parameter [Np/m] 
        p: Curvature parameter
        porosity: Soil porosity
    
    Returns:
        vwc_pred: Predicted VWC
    """
    # Ensure positive values
    alpha_wet = torch.clamp(alpha_wet, min=1e-6)
    k = torch.clamp(k, min=1e-6)
    p = torch.clamp(p, min=1e-6)
    
    # Inverse relationship: VWC = φ × (Δα/k)^(1/p)
    vwc_pred = porosity * torch.pow(alpha_wet / k, 1.0 / p)
    
    # Clamp to physical limits
    vwc_pred = torch.clamp(vwc_pred, min=0.0, max=porosity)
    
    return vwc_pred

# =================================================================================================================================== #
# PLOTTING FUNCTIONS
# =================================================================================================================================== #
def _savefig(path, dpi=600):
    """Save figure with consistent formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()

def plot_training_curve(losses, out_path, phase_ranges=None, title_suffix="", smoothing_window=100):
    """Plot VWC estimator training curve."""
    if not losses:
        return
    
    x = np.arange(1, len(losses) + 1)
    y = np.asarray(losses, dtype=float)
    
    plt.figure(figsize=(6, 4))
    plt.plot(x, y, linewidth=1.0, alpha=0.4, label="ELBO loss (raw)")
    
    # Moving average
    w = max(1, int(smoothing_window))
    if w > 1 and len(y) >= w:
        y_smooth = np.convolve(y, np.ones(w) / w, mode="valid")
        x_smooth = np.arange(w, len(y) + 1)
        plt.plot(x_smooth, y_smooth, linewidth=2.0, label=f"Moving average (w={w})")
    
    # Phase markers
    if phase_ranges:
        for phase in phase_ranges:
            if phase["start_step"] > 1:
                plt.axvline(phase["start_step"], linestyle="--", linewidth=1.0, alpha=0.5)
            plt.text(phase["start_step"], np.nanmin(y), phase["name"], 
                    rotation=90, va="bottom", ha="left", fontsize=8)
    
    plt.xlabel("SVI step")
    plt.ylabel("ELBO loss")
    plt.title(f"VWC Estimator Training Curve{title_suffix}")
    plt.legend()
    plt.grid(True, alpha=0.25)
    _savefig(out_path)

def plot_vwc_attenuation_relationship(vwc_obs, alpha_wet_obs, k_samples, p_samples, 
                                     porosity=DEFAULT_POROSITY, out_path=None, 
                                     title="VWC-Attenuation Relationship"):
    """Plot the fitted VWC-attenuation model."""
    # Convert to numpy
    vwc_obs = vwc_obs.detach().cpu().numpy() if torch.is_tensor(vwc_obs) else np.array(vwc_obs)
    alpha_wet_obs = alpha_wet_obs.detach().cpu().numpy() if torch.is_tensor(alpha_wet_obs) else np.array(alpha_wet_obs)
    k_samples = k_samples.detach().cpu().numpy() if torch.is_tensor(k_samples) else np.array(k_samples)
    p_samples = p_samples.detach().cpu().numpy() if torch.is_tensor(p_samples) else np.array(p_samples)
    
    # Create fine VWC grid for model curves
    vwc_grid = np.linspace(0.001, min(0.4, porosity), 200)
    
    plt.figure(figsize=(6, 4))
    
    # Plot observations
    plt.scatter(vwc_obs, alpha_wet_obs, s=40, alpha=0.7, color='red', 
               label=r'Observed $\Delta \alpha (VWC)$', zorder=3, edgecolors='darkred')
    
    # Plot model posterior uncertainty
    n_curves = min(200, len(k_samples))
    indices = np.random.choice(len(k_samples), n_curves, replace=False)
    
    for i in indices:
        k_i = k_samples[i]
        p_i = p_samples[i]
        
        alpha_grid = k_i * np.power(vwc_grid / porosity, p_i)
        plt.plot(vwc_grid, alpha_grid, color='blue', alpha=0.02, linewidth=0.8)
    
    # Plot posterior mean curve
    k_mean = np.mean(k_samples)
    p_mean = np.mean(p_samples)
    alpha_mean = k_mean * np.power(vwc_grid / porosity, p_mean)
    plt.plot(vwc_grid, alpha_mean, color='blue', linewidth=3.0, 
            label=f'Model: k={k_mean:.3f}, p={p_mean:.2f}', zorder=2)
    
    plt.xlabel('VWC')
    plt.ylabel(r'$\Delta \alpha (VWC)$ [Np/m]')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if out_path:
        _savefig(out_path)
    else:
        plt.show()

def plot_parameter_posteriors(k_samples, p_samples, out_path):
    """Plot posterior distributions of k and p parameters."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # k parameter
    k_vals = k_samples.detach().cpu().numpy() if torch.is_tensor(k_samples) else np.array(k_samples)
    axes[0].hist(k_vals, bins=50, density=True, alpha=0.7, color='green', edgecolor='darkgreen')
    axes[0].set_xlabel('k [Np/m]')
    axes[0].set_ylabel('Density')
    axes[0].set_title(f'Posterior: k (scale)\nMean = {np.mean(k_vals):.4f} ± {np.std(k_vals):.4f}')
    axes[0].grid(True, alpha=0.3)
    
    k_mean = np.mean(k_vals)
    axes[0].axvline(k_mean, color='red', linestyle='--', linewidth=2, label=f'Mean = {k_mean:.4f}')
    axes[0].legend()
    
    # p parameter  
    p_vals = p_samples.detach().cpu().numpy() if torch.is_tensor(p_samples) else np.array(p_samples)
    axes[1].hist(p_vals, bins=50, density=True, alpha=0.7, color='orange', edgecolor='darkorange')
    axes[1].set_xlabel('p [dimensionless]')
    axes[1].set_ylabel('Density')
    axes[1].set_title(f'Posterior: p (curvature)\nMean = {np.mean(p_vals):.3f} ± {np.std(p_vals):.3f}')
    axes[1].grid(True, alpha=0.3)
    
    p_mean = np.mean(p_vals)
    axes[1].axvline(p_mean, color='red', linestyle='--', linewidth=2, label=f'Mean = {p_mean:.3f}')
    axes[1].legend()
    
    plt.suptitle('VWC-Attenuation Model Parameters')
    _savefig(out_path)


# Add this plotting function:

def plot_vwc_predictions_vs_observations(vwc_true, vwc_pred, out_path):
    """Plot predicted vs observed VWC with perfect prediction line."""
    # Convert to numpy
    vwc_true = vwc_true.detach().cpu().numpy() if torch.is_tensor(vwc_true) else np.array(vwc_true)
    vwc_pred = vwc_pred.detach().cpu().numpy() if torch.is_tensor(vwc_pred) else np.array(vwc_pred)
    
    plt.figure(figsize=(6, 6))
    
    # Scatter plot
    plt.scatter(vwc_true, vwc_pred, s=80, alpha=0.8, color='blue', 
               edgecolors='darkblue', linewidth=1.5, zorder=3)
    
    # Perfect prediction line (y = x)
    min_vwc = min(vwc_true.min(), vwc_pred.min())
    max_vwc = max(vwc_true.max(), vwc_pred.max())
    plt.plot([min_vwc, max_vwc], [min_vwc, max_vwc], 'k--', alpha=0.8, 
             linewidth=2, label='Perfect Prediction')
    
    # Add point labels
    for i, (true_val, pred_val) in enumerate(zip(vwc_true, vwc_pred)):
        plt.annotate(rf'{true_val:.0f}\%', (true_val, pred_val), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    # Calculate and display metrics
    mae = np.mean(np.abs(vwc_pred - vwc_true))
    rmse = np.sqrt(np.mean((vwc_pred - vwc_true)**2))
    r2 = 1 - np.sum((vwc_true - vwc_pred)**2) / np.sum((vwc_true - np.mean(vwc_true))**2)
    
    plt.xlabel(r'Observed VWC [\%]')
    plt.ylabel(r'Predicted VWC [\%]')
    plt.title('VWC Predictions vs Observations')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Equal aspect ratio
    plt.axis('equal')
    plt.tight_layout()
    _savefig(out_path)

# =================================================================================================================================== #
# I/O HELPERS
# =================================================================================================================================== #
def _tensor_to_jsonable(obj):
    """Convert tensors to JSON-serializable format."""
    if isinstance(obj, torch.Tensor):
        x = obj.detach().cpu().numpy()
        return float(x) if x.ndim == 0 else x.tolist()
    if isinstance(obj, np.ndarray):
        return float(obj) if obj.ndim == 0 else obj.tolist()
    if isinstance(obj, dict):
        return {k: _tensor_to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tensor_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj

def save_json(path, payload):
    """Save JSON with pretty formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_tensor_to_jsonable(payload), f, indent=2, ensure_ascii=False)

def save_vwc_estimator(path, *, guide, mapping, model_closure, num_samples=5000):
    """Save trained VWC estimator for deployment."""
    summary = posterior_summary(guide, model_closure, num_samples=num_samples, site_names=["k", "p"])
    
    payload = {
        "model_type": "vwc_attenuation_estimator",
        "equation": "delta_alpha = k * (VWC/phi)^p",
        "parameters": summary,
        "mapping": mapping,
        "num_samples": num_samples,
        "porosity": mapping.get("porosity", DEFAULT_POROSITY)
    }
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)

# =================================================================================================================================== #
# CLI
# =================================================================================================================================== #
def _parse_args():
    p = argparse.ArgumentParser(description="VWC-Attenuation Estimator (Stage 3)")
    
    # Data
    p.add_argument("--csv", type=str, required=True, 
                   help="Path to CSV with alpha_wet estimates and VWC observations")
    p.add_argument("--out_dir", type=str, default="artifacts_vwc_estimator", 
                   help="Output directory")
    
    # Training
    p.add_argument("--steps", type=int, default=4000, help="Total SVI steps")
    p.add_argument("--lr", type=float, default=5e-3, help="Base learning rate")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--training_scheme", choices=["single", "three_phase"], default="three_phase")
    p.add_argument("--quiet", action="store_true", help="Reduce output")
    
    # Model parameters
    p.add_argument("--porosity", type=float, default=DEFAULT_POROSITY, 
                   help=f"Soil porosity φ [default: {DEFAULT_POROSITY}]")
    
    # Sampling
    p.add_argument("--posterior_samples", type=int, default=5000)
    p.add_argument("--prediction_samples", type=int, default=1000)
    
    # MCMC
    p.add_argument("--skip_mcmc", action="store_true", help="Skip MCMC training")
    p.add_argument("--mcmc_samples", type=int, default=1500)
    p.add_argument("--mcmc_warmup", type=int, default=800)
    p.add_argument("--mcmc_chains", type=int, default=2)
    p.add_argument("--mcmc_tree_depth", type=int, default=10)
    
    # Plotting
    p.add_argument("--skip_plots", action="store_true", help="Skip figure generation")
    
    return p.parse_args()

# =================================================================================================================================== #
# MAIN
# =================================================================================================================================== #
def main():
    args = _parse_args()
    verbose = not args.quiet
    
    out_dir = Path(args.out_dir)
    figs_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print("\n" + "="*60)
        print("VWC-ATTENUATION ESTIMATOR (STAGE 3)")
        print("="*60)
        print(f"Model: Δα(VWC) = k × (VWC/φ)^p")
        print(f"Porosity φ = {args.porosity}")
    
   # Load data
    df = load_alpha_wet_data(args.csv, verbose=verbose)
    
    if verbose:
        print(f"\n[VWC-EST] Starting VWC estimation training...")
        print(f"[VWC-EST] Data: {len(df)} alpha_wet observations")
    
    # SVI Training
    guide, mapping, tensors, train_info, model_closure = fit_vwc_estimator(
        df, total_steps=args.steps, lr=args.lr, seed=args.seed,
        porosity=args.porosity, training_scheme=args.training_scheme,
        verbose=verbose
    )
    
    # Posterior analysis
    posterior_sites = ['k', 'p', 'p_unconstrained']  # Include both p versions
    samples_svi = posterior_summary(guide, model_closure, num_samples=args.posterior_samples, site_names=posterior_sites)
    
    # Fix: Extract p correctly from samples
    if 'p' in samples_svi:
        p_samples_svi = samples_svi['p']['mean']
        k_samples_svi = samples_svi['k']['mean']
    else:
        # Fallback: compute p from p_unconstrained
        p_unconstrained = samples_svi.get('p_unconstrained', {}).get('mean', torch.tensor(2.0))
        p_samples_svi = torch.nn.functional.softplus(p_unconstrained) + 1.0
        k_samples_svi = samples_svi['k']['mean']
    
    if verbose:
        print(f"[VWC-EST] SVI Results: k={float(k_samples_svi):.4f}, p={float(p_samples_svi):.3f}")
    
    # MCMC Training (if enabled)
    mcmc_results = None
    if not args.skip_mcmc:
        try:
            mcmc, mcmc_samples, mcmc_timing = fit_mcmc_vwc_estimator(
                tensors, model_closure, 
                num_samples=args.mcmc_samples, num_warmup=args.mcmc_warmup,
                num_chains=args.mcmc_chains, seed=args.seed, verbose=verbose
            )
            
            # Fix: Safely extract parameters
            k_mcmc = mcmc_samples['k'] if 'k' in mcmc_samples else torch.tensor([0.1])
            p_mcmc = mcmc_samples['p'] if 'p' in mcmc_samples else torch.tensor([2.0])
            
            if verbose:
                print(f"[VWC-EST] MCMC Results: k={float(k_mcmc.mean()):.4f}, p={float(p_mcmc.mean()):.3f}")
            
            mcmc_results = {
                'mcmc': mcmc,
                'samples': mcmc_samples,
                'timing': mcmc_timing,
                'k_samples': k_mcmc,
                'p_samples': p_mcmc
            }

            # **ADD: Save MCMC results to disk**
            mcmc_save_path = out_dir / "mcmc_posterior_vwc.pt"
            torch.save({
                'samples': mcmc_samples,
                'timing': mcmc_timing,
                'parameters': {
                    'k_mean': float(k_mcmc.mean()),
                    'k_std': float(k_mcmc.std()),
                    'p_mean': float(p_mcmc.mean()),
                    'p_std': float(p_mcmc.std())
                }
            }, mcmc_save_path)
            
            if verbose:
                print(f"[VWC-EST] MCMC results saved to: {mcmc_save_path}")
            
        except Exception as e:
            print(f"[WARNING] MCMC training failed: {e}")
            if verbose:
                import traceback
                traceback.print_exc()
    
    # Generate predictions and plots
    vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors
    
    # VWC predictions using SVI results
    try:
        # Expand samples for prediction 
        k_expanded = k_samples_svi.repeat(args.prediction_samples)
        p_expanded = p_samples_svi.repeat(args.prediction_samples)
        
        vwc_pred_svi = predict_vwc_from_alpha_wet(
            alpha_wet_obs, k_expanded, p_expanded, 
            porosity=args.porosity
        )
        
        # Compute metrics
        metrics_svi = compute_vwc_metrics(
            vwc_obs, alpha_wet_obs, 
            alpha_wet_obs.unsqueeze(0).repeat(args.prediction_samples, 1),  # Dummy pred samples
            vwc_pred_svi
        )
        
        if verbose:
            print(f"[VWC-EST] SVI VWC RMSE: {metrics_svi.get('vwc_RMSE', 'N/A'):.4f}")
        
    except Exception as e:
        print(f"[WARNING] SVI prediction failed: {e}")
        metrics_svi = {}

# In main(), after the posterior analysis, add VWC prediction:

# CRITICAL FIX in the VWC prediction section (around line 950):

    # **FIXED: VWC Prediction & Validation**
    if verbose:
        print(f"[VWC-EST] Computing VWC predictions...")
    
    # **CRITICAL DEBUG: Check VWC values**
    if verbose:
        print(f"[DEBUG] Raw VWC from tensors: {vwc_obs}")
        print(f"[DEBUG] VWC range: {vwc_obs.min():.3f} to {vwc_obs.max():.3f}")
    
    # **FIX: VWC units handling**
    if vwc_obs.max() < 1.0:
        # VWC is already fractional (0.04, 0.08, 0.12, 0.16, 0.20)
        vwc_true_pct = vwc_obs * 100.0  # Convert to percentage (4, 8, 12, 16, 20)
        vwc_obs_frac = vwc_obs          # Keep fractional for model
    else:
        # VWC is already percentage (4, 8, 12, 16, 20) - SHOULD BE THIS CASE
        vwc_true_pct = vwc_obs          # Keep as percentage 
        vwc_obs_frac = vwc_obs / 100.0  # Convert to fractional for model
    
    if verbose:
        print(f"[DEBUG] VWC true (pct): {vwc_true_pct}")
        print(f"[DEBUG] VWC frac for model: {vwc_obs_frac}")
    
    # SVI VWC Predictions
    with torch.no_grad():
        k_mean = k_samples_svi if torch.is_tensor(k_samples_svi) else torch.tensor(k_samples_svi)
        p_mean = p_samples_svi if torch.is_tensor(p_samples_svi) else torch.tensor(p_samples_svi)
        
        if verbose:
            print(f"[DEBUG] Model parameters: k={k_mean.item():.4f}, p={p_mean.item():.3f}")
            print(f"[DEBUG] Alpha_wet obs: {alpha_wet_obs}")
        
        # Predict VWC from observed alpha_wet (returns fractional VWC)
        vwc_pred_frac = predict_vwc_from_alpha(alpha_wet_obs, k_mean, p_mean, args.porosity)
        
        # Convert to percentage for comparison
        vwc_pred_svi_pct = vwc_pred_frac * 100.0
        
        if verbose:
            print(f"[DEBUG] VWC pred (frac): {vwc_pred_frac}")
            print(f"[DEBUG] VWC pred (pct): {vwc_pred_svi_pct}")
    
    # **Correct VWC Metrics**
    vwc_mae = torch.mean(torch.abs(vwc_pred_svi_pct - vwc_true_pct)).item()
    vwc_rmse = torch.sqrt(torch.mean((vwc_pred_svi_pct - vwc_true_pct)**2)).item()
    
    # R² for VWC predictions
    vwc_true_np = vwc_true_pct.detach().cpu().numpy()
    vwc_pred_np = vwc_pred_svi_pct.detach().cpu().numpy()
    
    # **FIX: Ensure proper R² calculation**
    ss_res = np.sum((vwc_true_np - vwc_pred_np)**2)
    ss_tot = np.sum((vwc_true_np - np.mean(vwc_true_np))**2)
    vwc_r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else float('nan')
    
    if verbose:
        print(f"[VWC-EST] VWC Prediction Performance:")
        print(f"  MAE: {vwc_mae:.3f}% VWC")
        print(f"  RMSE: {vwc_rmse:.3f}% VWC") 
        print(f"  R²: {vwc_r2:.3f}")
        
        print(f"\n[VWC-EST] VWC Predictions vs Observations:")
        for i, (true_vwc, pred_vwc) in enumerate(zip(vwc_true_pct, vwc_pred_svi_pct)):
            print(f"  Point {i+1}: True={true_vwc:.1f}%, Pred={pred_vwc:.1f}%, Error={abs(true_vwc-pred_vwc):.1f}%")

    # **ADD: Generate plots (if not skipped)**
    if not args.skip_plots:
        try:
            if verbose:
                print(f"[VWC-EST] Generating plots...")
            
            # 1. Training curve
            plot_training_curve(
                train_info["losses"], 
                figs_dir / "training_curve_vwc.pdf",
                train_info.get("phase_ranges"),
                " (VWC Estimation)"
            )
            
            # 2. VWC-attenuation relationship 
            plot_vwc_attenuation_relationship(
                vwc_obs, alpha_wet_obs, 
                k_expanded, p_expanded,  # Use expanded samples for uncertainty
                porosity=args.porosity,
                out_path=figs_dir / "vwc_attenuation_relationship.pdf"
            )
            
            # 3. Parameter posteriors (SVI)
            plot_parameter_posteriors(
                k_expanded, p_expanded,
                figs_dir / "parameter_posteriors_svi.pdf"
            )
            
            # 4. VWC predictions vs observations
            plot_vwc_predictions_vs_observations(
                vwc_true_pct, vwc_pred_svi_pct,
                figs_dir / "vwc_predictions_vs_observations.pdf"
            )
            
            # 5. MCMC parameter posteriors (if available)
            if mcmc_results is not None:
                plot_parameter_posteriors(
                    mcmc_results['k_samples'], mcmc_results['p_samples'],
                    figs_dir / "parameter_posteriors_mcmc.pdf"
                )
                
                # 6. SVI vs MCMC comparison
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                
                # k comparison
                k_svi_vals = k_expanded.detach().cpu().numpy()
                k_mcmc_vals = mcmc_results['k_samples'].detach().cpu().numpy()
                
                axes[0].hist(k_svi_vals, bins=30, alpha=0.6, label='SVI', density=True, color='blue')
                axes[0].hist(k_mcmc_vals, bins=30, alpha=0.6, label='MCMC', density=True, color='orange')
                axes[0].set_xlabel('k [Np/m]')
                axes[0].set_ylabel('Density')
                axes[0].set_title('k Parameter Comparison')
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)
                
                # p comparison
                p_svi_vals = p_expanded.detach().cpu().numpy()
                p_mcmc_vals = mcmc_results['p_samples'].detach().cpu().numpy()
                
                axes[1].hist(p_svi_vals, bins=30, alpha=0.6, label='SVI', density=True, color='blue')
                axes[1].hist(p_mcmc_vals, bins=30, alpha=0.6, label='MCMC', density=True, color='orange')
                axes[1].set_xlabel('p [dimensionless]')
                axes[1].set_ylabel('Density')
                axes[1].set_title('p Parameter Comparison')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
                
                plt.suptitle('SVI vs MCMC Parameter Posteriors')
                _savefig(figs_dir / "svi_vs_mcmc_comparison.pdf")
            
            if verbose:
                print(f"[VWC-EST] Generated plots in: {figs_dir}")
                
        except Exception as e:
            print(f"[WARNING] Plot generation failed: {e}")
            if verbose:
                import traceback
                traceback.print_exc()
    
    # Save results
    save_vwc_estimator(
        out_dir / "posterior_vwc_model.pt",
        guide=guide, mapping=mapping, model_closure=model_closure
    )
    
 # Enhanced summary
    summary = {
        "model": "vwc_attenuation_estimator",
        "equation": "delta_alpha = k * (VWC/phi)^p",
        "data_points": len(df),
        "porosity": args.porosity,
        "svi_metrics": metrics_svi,
        "training_info": {
            "total_steps": train_info["total_steps"],
            "final_loss": train_info["final_loss"],
            "training_time_sec": train_info["timing"]["training_time"],
            "training_scheme": args.training_scheme
        },
        "parameters": {
            "svi": {
                "k_mean": float(k_samples_svi),
                "p_mean": float(p_samples_svi)
            }
        },
        "files_generated": {
            "posterior": "posterior_vwc_model.pt",
            "summary": "run_summary.json",
            "figures": str(figs_dir.relative_to(out_dir))
        }
    }
    
    # Add MCMC results if available
    if mcmc_results:
        summary["parameters"]["mcmc"] = {
            "k_mean": float(mcmc_results['k_samples'].mean()),
            "k_std": float(mcmc_results['k_samples'].std()),
            "p_mean": float(mcmc_results['p_samples'].mean()),
            "p_std": float(mcmc_results['p_samples'].std())
        }
        summary["mcmc_timing"] = mcmc_results['timing']
        summary["files_generated"]["mcmc_posterior"] = "mcmc_posterior_vwc.pt"
    
    save_json(out_dir / "run_summary.json", summary)
    
    if verbose:
        print(f"\n[VWC-EST] Training completed successfully!")
        print(f"[VWC-EST] Results saved to: {out_dir}")
        if not args.skip_plots:
            print(f"[VWC-EST] Figures saved to: {figs_dir}")
        if mcmc_results:
            print(f"[VWC-EST] MCMC posterior saved")

if __name__ == "__main__":
    main()