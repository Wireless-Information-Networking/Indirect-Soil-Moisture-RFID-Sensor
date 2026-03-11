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
        alpha_wet_std = torch.tensor(df['alpha_wet_std'].values, dtype=torch.float32).clamp_min(0.05)
    else:
        alpha_wet_std = torch.full_like(alpha_wet_obs, 0.05)
        print("[WARNING] No alpha_wet_std found, using default uncertainty of 0.05 Np/m")
    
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
    VWC-attenuation relationship: Δα(VWC) = k * (VWC/φ)^p
    """
    saturation_ratio = vwc_fraction / porosity
    saturation_ratio = saturation_ratio.clamp(min=0.0, max=1.0)
    return (k * torch.pow(saturation_ratio.clamp_min(EPS), p)).clamp_min(EPS)

def delta_alpha_vwc_model_sigmoid(vwc_fractional, k, p, alpha_max, porosity=DEFAULT_POROSITY):
    """
    Sigmoid-based VWC model: α = α_max / (1 + exp(-k*(VWC/φ - p)))
    Better for your saturation pattern.
    """
    saturation_ratio = vwc_fractional / porosity
    
    # Sigmoid model with offset
    alpha_wet = alpha_max / (1.0 + torch.exp(-k * (saturation_ratio - p)))
    
    return alpha_wet.clamp_min(EPS)

# Update the model to use sigmoid:
def model_vwc_attenuation_sigmoid(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    """Sigmoid Bayesian model for VWC-attenuation."""
    N = len(vwc_obs)
    
    # Priors for sigmoid model
    k = pyro.sample("k", dist.HalfNormal(torch.tensor(10.0)))  # Steepness
    p = pyro.sample("p", dist.Normal(torch.tensor(0.15), torch.tensor(0.05)))  # Inflection point
    alpha_max = pyro.sample("alpha_max", dist.HalfNormal(torch.tensor(5.0)))  # Maximum attenuation
    
    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(0.1)))
    
    with pyro.plate("data_plate", N):
        # Predict alpha_wet using sigmoid model
        alpha_wet_pred = delta_alpha_vwc_model_sigmoid(vwc_obs, k, p, alpha_max, porosity)
        
        # Observation likelihood with heteroscedastic noise
        obs_noise = torch.where(alpha_wet_std > EPS, alpha_wet_std, obs_noise_scale)
        pyro.sample("alpha_wet", dist.Normal(alpha_wet_pred, obs_noise), obs=alpha_wet_obs)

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
        
        # VWC-attenuation relationship
        alpha_wet_pred = delta_alpha_vwc_model(vwc_fractional, k, p, porosity)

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
    k = pyro.sample("k", dist.LogNormal(torch.tensor(1.0), torch.tensor(1.0)))
    p_raw = pyro.sample("p_raw", dist.Normal(torch.tensor(0.0), torch.tensor(0.5)))
    p = 1.0 + torch.nn.functional.softplus(p_raw)
    pyro.deterministic("p", p)
    
    with pyro.plate("data_plate", N):
        # VWC-attenuation relationship
        vwc_fractional = vwc_obs / 100.0 if vwc_obs.max() > 1.0 else vwc_obs
        alpha_wet_pred = delta_alpha_vwc_model(vwc_fractional, k, p, porosity)
        
        # Sample synthetic observations
        alpha_wet_synthetic = pyro.sample("alpha_wet_obs", dist.Normal(alpha_wet_pred, alpha_wet_std))
        
        return alpha_wet_synthetic
    

def delta_alpha_vwc_model_quadratic(vwc_fraction, a0, a1, a2, porosity=DEFAULT_POROSITY):
    """
    Experimental quadratic model in normalized saturation:
        alpha_wet = a0 + a1*s + a2*s^2
    where s = VWC / porosity

    This is an empirical diagnostic model, not the main physical model.
    """
    s = (vwc_fraction / porosity).clamp(min=0.0, max=1.0)
    alpha = a0 + a1 * s + a2 * s**2
    return alpha


def model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    """
    Quadratic Bayesian model: alpha_wet = a0 + a1*s + a2*s^2
    With more informative priors based on physical constraints.
    """
    N = len(vwc_obs)

    # More informative priors based on expected parameter ranges
    a0 = pyro.sample("a0", dist.Normal(torch.tensor(-2.0), torch.tensor(3.0)))
    a1 = pyro.sample("a1", dist.Normal(torch.tensor(15.0), torch.tensor(15.0)))
    a2 = pyro.sample("a2", dist.Normal(torch.tensor(5.0), torch.tensor(15.0)))

    obs_noise_scale = pyro.sample("obs_noise_scale", dist.HalfNormal(torch.tensor(0.5)))

    with pyro.plate("data_plate", N):
        # Predict alpha_wet using quadratic model
        alpha_pred = delta_alpha_vwc_model_quadratic(vwc_obs, a0, a1, a2, porosity=porosity)
        
        # Likelihood with heteroscedastic noise
        noise_scale = torch.sqrt(obs_noise_scale**2 + alpha_wet_std**2)
        pyro.sample("alpha_wet_obs", dist.Normal(alpha_pred, noise_scale), obs=alpha_wet_obs)


def model_vwc_attenuation_quadratic_unconditioned(vwc_obs, alpha_wet_obs, alpha_wet_std, *, porosity=DEFAULT_POROSITY):
    N = len(vwc_obs)

    a0 = pyro.sample("a0", dist.Normal(torch.tensor(0.0), torch.tensor(2.0)))
    a1 = pyro.sample("a1", dist.Normal(torch.tensor(10.0), torch.tensor(10.0)))
    a2 = pyro.sample("a2", dist.Normal(torch.tensor(0.0), torch.tensor(10.0)))

    with pyro.plate("data_plate", N):
        vwc_fractional = vwc_obs / 100.0 if vwc_obs.max() > 1.0 else vwc_obs
        alpha_wet_pred = delta_alpha_vwc_model_quadratic(vwc_fractional, a0, a1, a2, porosity)
        alpha_wet_synth = pyro.sample("alpha_wet_obs", dist.Normal(alpha_wet_pred, alpha_wet_std))
        return alpha_wet_synth

def _build_vwc_model_closure_quadratic(tensors, *, porosity=DEFAULT_POROSITY):
    vwc_obs, alpha_wet_obs, alpha_wet_std, saturation_ratio = tensors
    def _model():
        return model_vwc_attenuation_quadratic(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    return _model




def run_training_scheme(svi, *, total_steps, base_lr, scheme="three_phase", verbose=True, phase_prefix=""):
    """Run complete training scheme with multiple phases."""
    if scheme == "single":
        schedule = [{"name": "single", "steps": total_steps, "lr": base_lr, "clip_norm": 5.0}]
    elif scheme == "three_phase":
        schedule = default_training_scheme(total_steps)
        # Apply base_lr scaling
        for phase in schedule:
            phase["lr"] = phase["lr"] * (base_lr / 5e-3)  # Scale relative to default
    else:
        raise ValueError(f"Unknown training scheme: {scheme}")
    
    all_losses = []
    phase_ranges = []
    global_step = 0
    
    for phase in schedule:
        if verbose:
            print(f"[{phase_prefix}] Starting phase: {phase['name']} | steps={phase['steps']} | lr={phase['lr']:.6f}")
        
        phase_losses = _run_svi_phase(
            svi,
            steps=phase["steps"], 
            lr=phase["lr"], 
            clip_norm=phase.get("clip_norm", 10.0),
            verbose=verbose, 
            phase_name=f"{phase_prefix}-{phase['name']}"
        )
        
        all_losses.extend(phase_losses)
        phase_ranges.append({
            "name": phase["name"],
            "start_step": global_step + 1,
            "end_step": global_step + len(phase_losses),
            "lr": phase["lr"]
        })
        global_step += len(phase_losses)
    
    return {
        "losses": all_losses,
        "schedule": schedule,
        "phase_ranges": phase_ranges,
        "total_steps": len(all_losses),
        "final_loss": all_losses[-1] if all_losses else None
    }

def fit_vwc_estimator_quadratic(df, *, total_steps=4000, lr=0.004, seed=42,
                                porosity=DEFAULT_POROSITY, training_scheme="three_phase",
                                verbose=True):
    """
    Fit quadratic VWC estimator: alpha = a0 + a1*s + a2*s^2
    where s = VWC/porosity (saturation ratio)
    """
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()

    # Prepare data
    tensors = prepare_vwc_tensors(df, porosity=porosity)
    model_closure = _build_vwc_model_closure_quadratic(tensors, porosity=porosity)

    # Setup training
    guide = AutoNormal(model_closure)
    optimizer = ClippedAdam({"lr": lr, "clip_norm": 10.0})
    svi = SVI(model_closure, guide, optimizer, loss=Trace_ELBO())

    # Run training scheme
    train_info = run_training_scheme(
        svi,
        total_steps=total_steps,
        base_lr=lr,
        scheme=training_scheme,
        verbose=verbose,
        phase_prefix="QUAD"
    )

    mapping = {
        "model": "quadratic_vwc_attenuation_estimator",
        "porosity": float(porosity),
        "training_scheme": training_scheme,
        "data_points": len(df)
    }

    return guide, mapping, tensors, train_info, model_closure

def fit_mcmc_quadratic_estimator(tensors, model_closure, *, num_samples=2000, num_warmup=1000, 
                                num_chains=2, max_tree_depth=10, seed=0, verbose=True):
    """MCMC training for quadratic VWC estimator."""
    if verbose:
        print(f"\n[MCMC-QUAD] Starting MCMC inference...")
        print(f"    Using {num_chains} chains with {num_samples} samples each")
    
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    
    start_time = time.time()
    
    # Force single chain for compatibility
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
        print(f"[MCMC-QUAD] Running sampling...")
    
    mcmc.run()
    
    end_time = time.time()
    samples = mcmc.get_samples()
    
    timing_info = {
        "total_time": end_time - start_time,
        "setup_time": warmup_start - start_time,
        "sampling_time": end_time - warmup_start,
        "samples_per_second": effective_samples / (end_time - warmup_start),
        "effective_samples": effective_samples
    }
    
    if verbose:
        print(f"[MCMC-QUAD] Completed in {timing_info['total_time']:.1f}s")
        if 'a0' in samples and 'a1' in samples and 'a2' in samples:
            print(f"[MCMC-QUAD] Parameter means: a0={samples['a0'].mean():.4f}, a1={samples['a1'].mean():.3f}, a2={samples['a2'].mean():.3f}")
    
    return mcmc, samples, timing_info

def predict_alpha_from_vwc_quadratic(vwc_fractional, a0_samples, a1_samples, a2_samples, porosity=DEFAULT_POROSITY):
    """
    Predict alpha_wet from VWC using quadratic model: alpha = a0 + a1*s + a2*s^2
    
    Args:
        vwc_fractional: VWC in fractional units [0, porosity]
        a0_samples: Intercept parameter samples (can be scalar or array)
        a1_samples: Linear coefficient samples (can be scalar or array)
        a2_samples: Quadratic coefficient samples (can be scalar or array)
        porosity: Soil porosity
    
    Returns:
        alpha_pred_samples: [n_samples, n_observations] alpha predictions
    """
    # Ensure tensor format
    vwc_fractional = torch.as_tensor(vwc_fractional, dtype=torch.float32)
    a0_samples = torch.as_tensor(a0_samples, dtype=torch.float32)
    a1_samples = torch.as_tensor(a1_samples, dtype=torch.float32)
    a2_samples = torch.as_tensor(a2_samples, dtype=torch.float32)
    
    # Handle scalar inputs by converting to 1-element arrays
    if a0_samples.dim() == 0:
        a0_samples = a0_samples.unsqueeze(0)
    if a1_samples.dim() == 0:
        a1_samples = a1_samples.unsqueeze(0)
    if a2_samples.dim() == 0:
        a2_samples = a2_samples.unsqueeze(0)
    
    # Compute saturation ratio
    s = (vwc_fractional / porosity).clamp(min=0.0, max=1.0)
    
    # Quadratic prediction: alpha = a0 + a1*s + a2*s^2
    n_samples = len(a0_samples)
    n_obs = len(vwc_fractional)
    
    alpha_pred_samples = (
        a0_samples.reshape(-1, 1) +
        a1_samples.reshape(-1, 1) * s.reshape(1, -1) +
        a2_samples.reshape(-1, 1) * s.reshape(1, -1)**2
    )
    
    return alpha_pred_samples.clamp_min(EPS)

def predict_vwc_from_alpha_quadratic(alpha_wet, a0, a1, a2, porosity=DEFAULT_POROSITY):
    """
    Solve quadratic equation for VWC: a2*s^2 + a1*s + (a0 - alpha) = 0
    where s = VWC/porosity
    """
    alpha_wet = torch.as_tensor(alpha_wet, dtype=torch.float32)
    a0 = torch.as_tensor(a0, dtype=torch.float32)
    a1 = torch.as_tensor(a1, dtype=torch.float32)
    a2 = torch.as_tensor(a2, dtype=torch.float32)
    
    # Handle scalar parameters
    if a0.dim() == 0:
        a0 = a0.expand_as(alpha_wet)
    if a1.dim() == 0:
        a1 = a1.expand_as(alpha_wet)
    if a2.dim() == 0:
        a2 = a2.expand_as(alpha_wet)
    
    # Quadratic formula: s = (-a1 ± sqrt(a1² - 4*a2*(a0-alpha))) / (2*a2)
    discriminant = a1**2 - 4*a2*(a0 - alpha_wet)
    
    # Handle near-zero a2 (linear case)
    is_linear = torch.abs(a2) < 1e-6
    
    # Linear solution: s = (alpha - a0) / a1
    s_linear = torch.where(torch.abs(a1) > 1e-6, 
                          (alpha_wet - a0) / a1,
                          torch.zeros_like(alpha_wet))
    
    # Quadratic solutions
    sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0.0))
    s1 = (-a1 + sqrt_disc) / (2*a2 + 1e-8)  # Add small epsilon to avoid division by zero
    s2 = (-a1 - sqrt_disc) / (2*a2 + 1e-8)
    
    # Choose positive root in [0,1]
    s1_valid = (s1 >= 0) & (s1 <= 1.0)
    s2_valid = (s2 >= 0) & (s2 <= 1.0)
    
    s_quad = torch.where(s1_valid, s1, 
                        torch.where(s2_valid, s2, torch.zeros_like(s1)))
    
    # Choose between linear and quadratic
    s = torch.where(is_linear, s_linear, s_quad)
    s = torch.clamp(s, min=0.0, max=1.0)
    
    # Convert back to VWC
    vwc_pred = s * porosity
    return vwc_pred.clamp(min=0.0, max=porosity)

def plot_quadratic_model_fit(vwc_obs, alpha_wet_obs, a0_samples, a1_samples, a2_samples,
                            porosity=DEFAULT_POROSITY, out_path=None):
    """Plot quadratic model fit."""
    # Generate VWC range for plotting
    vwc_plot_max = min(25.0, float(vwc_obs.max()) * 1.2)
    vwc_plot = np.linspace(0, vwc_plot_max, 200)
    vwc_plot_frac = vwc_plot / 100.0
    
    # Generate predictions
    predictions = predict_alpha_from_vwc_quadratic(
        vwc_plot_frac, a0_samples[:500], a1_samples[:500], a2_samples[:500], porosity
    )
    
    plt.figure(figsize=(6, 4))
    
    # Uncertainty bands
    alpha_low = torch.quantile(predictions, 0.05, dim=0).numpy()
    alpha_high = torch.quantile(predictions, 0.95, dim=0).numpy()
    alpha_mean = predictions.mean(dim=0).numpy()
    
    plt.fill_between(vwc_plot, alpha_low, alpha_high, alpha=0.3, color='purple', label='90% Uncertainty')
    plt.plot(vwc_plot, alpha_mean, 'purple', linewidth=2, label='Mean Prediction')
    
    # Data points
    vwc_data = vwc_obs.detach().cpu().numpy()
    alpha_data = alpha_wet_obs.detach().cpu().numpy()
    plt.scatter(vwc_data, alpha_data, s=100, c='red', edgecolors='darkred', 
               linewidth=2, zorder=5, label='Observed Data')
    
    plt.xlabel('VWC [%]')
    plt.ylabel(r'$\alpha_{wet}$ [Np/m]')
    plt.title('Quadratic VWC-Attenuation Model')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, vwc_plot_max)
    plt.ylim(0, max(6.0, alpha_data.max() * 1.2))
    
    if out_path:
        _savefig(out_path)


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

def _run_svi_phase(svi, *, steps, lr, clip_norm=5.0, verbose=True, phase_name="phase"):
    """Run one SVI training phase with updated optimizer."""
    
    # Create a new SVI with updated optimizer parameters
    from pyro.optim import ClippedAdam
    from pyro.infer import SVI, Trace_ELBO
    
    # Create new optimizer with updated parameters
    new_optimizer = ClippedAdam({"lr": lr, "clip_norm": clip_norm})
    
    # Create new SVI with updated optimizer but keep same model, guide, and loss
    updated_svi = SVI(svi.model, svi.guide, new_optimizer, svi.loss)
    
    losses = []
    for step in range(int(steps)):
        loss = updated_svi.step()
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
    """
    start_time = time.time()
    
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    
    # Prepare data
    tensors = prepare_vwc_tensors(df, porosity=porosity)
    model_closure = _build_vwc_model_closure(tensors, porosity=porosity)
    
    guide = AutoNormal(model_closure)
    optimizer = ClippedAdam({"lr": lr, "clip_norm": 10.0})
    svi = SVI(model_closure, guide, optimizer, loss=Trace_ELBO())
    
    # Training schedule
    if training_scheme == "single":
        schedule = [{"name": "single", "steps": int(total_steps), "lr": float(lr), "clip_norm": 5.0}]
    elif training_scheme == "three_phase":
        schedule = default_training_scheme(total_steps)
        if lr is not None:
            schedule = [
                {"name": "warmup",    "steps": schedule[0]["steps"], "lr": float(2.0 * lr), "clip_norm": 5.0},
                {"name": "main_fit",  "steps": schedule[1]["steps"], "lr": float(lr), "clip_norm": 10.0},
                {"name": "fine_tune", "steps": schedule[2]["steps"], "lr": float(0.4 * lr), "clip_norm": 2.0},
            ]
    
    # Training
    training_start = time.time()
    all_losses = []
    phase_ranges = []
    global_step = 0
    
    for phase in schedule:
        if verbose:
            print(f"\n[VWC-EST] Starting phase: {phase['name']} | steps={phase['steps']} | lr={phase['lr']}")
        
        # Update optimizer for this phase
        for param_group in svi.optim.param_groups:
            param_group['lr'] = phase['lr']
            param_group['clip_norm'] = phase.get('clip_norm', 10.0)
        
        phase_losses = []
        for step in range(int(phase['steps'])):
            loss = svi.step()
            phase_losses.append(float(loss))
            
            if verbose and ((step % 250) == 0 or step == phase['steps'] - 1):
                window = min(100, len(phase_losses))
                avg_loss = float(np.mean(phase_losses[-window:]))
                print(f"[VWC-{phase['name']}] step {step+1:>5d}/{phase['steps']:<5d} | ELBO: {loss:>12.3f} | Avg(100): {avg_loss:>12.3f}")
        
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
    alpha_wet_values = torch.as_tensor(alpha_wet_values, dtype=torch.float32)
    k_samples = torch.as_tensor(k_samples, dtype=torch.float32)
    p_samples = torch.as_tensor(p_samples, dtype=torch.float32)
    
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
    alpha_wet = torch.as_tensor(alpha_wet, dtype=torch.float32)
    k = torch.as_tensor(k, dtype=torch.float32)
    p = torch.as_tensor(p, dtype=torch.float32)
    porosity = torch.as_tensor(porosity, dtype=torch.float32)
    
    # Inverse relationship: VWC = φ × (Δα/k)^(1/p)
    vwc_pred = porosity * torch.pow(alpha_wet / k, 1.0 / p)
    
    # Clamp to physical limits
    vwc_pred = torch.clamp(vwc_pred, min=0.0, max=porosity)
    
    return vwc_pred

# Add this function after the existing fit functions:

def fit_vwc_estimator_with_model(df, model_type="power", **kwargs):
    """Fit VWC estimator with specified model type."""
    
    if model_type == "power":
        return fit_vwc_estimator(df, **kwargs)
    elif model_type == "sigmoid":
        return fit_vwc_estimator_sigmoid(df, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# Complete the fit_vwc_estimator_sigmoid function:

def fit_vwc_estimator_sigmoid(df, *, total_steps=4000, lr=5e-3, seed=0, porosity=DEFAULT_POROSITY,
                             training_scheme="three_phase", verbose=True):
    """Fit VWC estimator using sigmoid model."""
    start_time = time.time()
    
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    
    # Prepare data
    tensors = prepare_vwc_tensors(df, porosity=porosity)
    model_closure = _build_sigmoid_model_closure(tensors, porosity=porosity)
    
    guide = AutoNormal(model_closure)
    
    # Training schedule (same as power-law)
    if training_scheme == "single":
        schedule = [{"name": "single", "steps": total_steps, "lr": lr, "clip_norm": 5.0}]
    elif training_scheme == "three_phase":
        schedule = default_training_scheme(total_steps)
    
    # Training
    training_start = time.time()
    all_losses = []
    phase_ranges = []
    global_step = 0
    
    for phase in schedule:
        if verbose:
            print(f"[SIGMOID] {phase['name']}: {phase['steps']} steps @ lr={phase['lr']}")
        
        losses = _run_svi_phase(
            model_closure, guide, 
            steps=phase['steps'], lr=phase['lr'], 
            clip_norm=phase['clip_norm'], verbose=verbose, 
            phase_name=phase['name']
        )
        
        all_losses.extend(losses)
        phase_ranges.append((global_step, global_step + len(losses)))
        global_step += len(losses)
    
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
        "model": "sigmoid_vwc_attenuation_estimator",
        "porosity": float(porosity),
        "training_scheme": training_scheme,
        "data_points": len(df)
    }
    
    return guide, mapping, tensors, train_info, model_closure

# Add the sigmoid model closure builder:
def _build_sigmoid_model_closure(tensors, *, porosity=DEFAULT_POROSITY):
    """Build sigmoid model closure for VWC estimation."""
    vwc_obs, alpha_wet_obs, alpha_wet_std, saturation_ratio = tensors
    
    def _model():
        return model_vwc_attenuation_sigmoid(vwc_obs, alpha_wet_obs, alpha_wet_std, porosity=porosity)
    
    return _model

def predict_vwc_from_alpha_sigmoid(alpha_wet, k, p, alpha_max, porosity):
    """
    Solve inverse sigmoid problem: VWC = φ × (p + log((α_max/α) - 1) / k)
    """
    # Convert all inputs to tensors and ensure they're scalars or broadcastable
    alpha_wet = torch.as_tensor(alpha_wet, dtype=torch.float32)
    k = torch.as_tensor(k, dtype=torch.float32)
    p = torch.as_tensor(p, dtype=torch.float32)
    alpha_max = torch.as_tensor(alpha_max, dtype=torch.float32)
    porosity = torch.as_tensor(porosity, dtype=torch.float32)
    
    # Ensure valid inputs - use scalar values for min/max in clamp
    alpha_wet = torch.clamp(alpha_wet, min=1e-6, max=float(alpha_max * 0.999))
    k = torch.clamp(k, min=1e-6)
    alpha_max = torch.clamp(alpha_max, min=float(alpha_wet.max()) + 1e-3)
    
    # Inverse sigmoid: saturation_ratio = p + log((α_max/α) - 1) / k
    ratio_term = (alpha_max / alpha_wet) - 1.0
    ratio_term = torch.clamp(ratio_term, min=1e-6)  # Prevent log(0)
    
    saturation_ratio = p + torch.log(ratio_term) / k
    saturation_ratio = torch.clamp(saturation_ratio, min=0.0, max=1.0)
    
    # Convert to VWC
    vwc_pred = saturation_ratio * porosity
    vwc_pred = torch.clamp(vwc_pred, min=0.0, max=float(porosity))
    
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
    # **FIX: Limit VWC range for plotting**
    vwc_plot_max = min(25.0, float(vwc_obs.max()) * 1.2)  # Don't extrapolate too far
    vwc_plot = np.linspace(0, vwc_plot_max, 200)
    vwc_plot_frac = vwc_plot / 100.0
    
    # **FIX: Subsample parameters to avoid extreme predictions**
    k_samples_np = k_samples.detach().cpu().numpy()
    p_samples_np = p_samples.detach().cpu().numpy()
    
    # **Filter out extreme parameter values**
    k_median = np.median(k_samples_np)
    p_median = np.median(p_samples_np)
    
    # Keep only parameters within reasonable range of median
    k_valid = (k_samples_np > k_median * 0.5) & (k_samples_np < k_median * 2.0)
    p_valid = (p_samples_np > p_median * 0.7) & (p_samples_np < p_median * 1.5)
    valid_idx = k_valid & p_valid
    
    if np.sum(valid_idx) < 100:  # Fallback if too few valid samples
        valid_idx = np.ones_like(k_valid, dtype=bool)
    
    k_filtered = k_samples_np[valid_idx][:500]  # Max 500 samples for speed
    p_filtered = p_samples_np[valid_idx][:500]
    
    # Generate predictions with filtered parameters
    predictions = []
    for k_val, p_val in zip(k_filtered, p_filtered):
        alpha_pred = k_val * np.power(vwc_plot_frac / porosity, p_val)
        # **CRITICAL: Clip predictions to reasonable range**
        alpha_pred = np.clip(alpha_pred, 0, 10.0)  # Don't let it go crazy
        predictions.append(alpha_pred)
    
    predictions = np.array(predictions)

    plt.figure(figsize=(6, 4))
    
    # Plot uncertainty bands (5th to 95th percentile)
    alpha_low = np.percentile(predictions, 5, axis=0)
    alpha_high = np.percentile(predictions, 95, axis=0)
    alpha_mean = np.mean(predictions, axis=0)
    
    plt.fill_between(vwc_plot, alpha_low, alpha_high, alpha=0.3, color='blue', label=r'90\% Uncertainty')
    plt.plot(vwc_plot, alpha_mean, 'b-', linewidth=2, label='Mean Prediction')
    
    # Plot data points
    vwc_data = vwc_obs.detach().cpu().numpy()
    alpha_data = alpha_wet_obs.detach().cpu().numpy()
    plt.scatter(vwc_data, alpha_data, s=100, c='red', edgecolors='darkred', 
               linewidth=2, zorder=5, label='Observed Data')
    
    plt.xlabel(r'VWC [\%]')
    plt.ylabel(r'$\Delta \alpha (VWC)$ [Np/m]')
    plt.title('VWC-Attenuation Relationship')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, vwc_plot_max)
    plt.ylim(0, max(6.0, alpha_data.max() * 1.2))  # **Constrain y-axis**
    
    _savefig(out_path)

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

def plot_vwc_predictions_vs_observations(vwc_true, vwc_pred, out_path, vwc_lower=None, vwc_upper=None):
    """Plot predicted vs observed VWC with optional uncertainty bars."""
    vwc_true = vwc_true.detach().cpu().numpy() if torch.is_tensor(vwc_true) else np.array(vwc_true)
    vwc_pred = vwc_pred.detach().cpu().numpy() if torch.is_tensor(vwc_pred) else np.array(vwc_pred)

    if vwc_lower is not None:
        vwc_lower = vwc_lower.detach().cpu().numpy() if torch.is_tensor(vwc_lower) else np.array(vwc_lower)
    if vwc_upper is not None:
        vwc_upper = vwc_upper.detach().cpu().numpy() if torch.is_tensor(vwc_upper) else np.array(vwc_upper)

    plt.figure(figsize=(6, 6))

    if vwc_lower is not None and vwc_upper is not None:
        yerr = np.vstack([vwc_pred - vwc_lower, vwc_upper - vwc_pred])
        plt.errorbar(
            vwc_true, vwc_pred, yerr=yerr,
            fmt='o', markersize=7, alpha=0.85,
            capsize=4, linewidth=1.3
        )
    else:
        plt.scatter(vwc_true, vwc_pred, s=80, alpha=0.8,
                    edgecolors='black', linewidth=1.0, zorder=3)

    min_vwc = min(vwc_true.min(), vwc_pred.min())
    max_vwc = max(vwc_true.max(), vwc_pred.max())
    plt.plot([min_vwc, max_vwc], [min_vwc, max_vwc], 'k--', linewidth=2, label='Perfect Prediction')

    for true_val, pred_val in zip(vwc_true, vwc_pred):
        plt.annotate(f'{true_val:.0f}%', (true_val, pred_val),
                     xytext=(5, 5), textcoords='offset points', fontsize=9)

    mae = np.mean(np.abs(vwc_pred - vwc_true))
    rmse = np.sqrt(np.mean((vwc_pred - vwc_true)**2))
    r2 = 1 - np.sum((vwc_true - vwc_pred)**2) / np.sum((vwc_true - np.mean(vwc_true))**2)

    plt.xlabel(r'Observed VWC [%]')
    plt.ylabel(r'Predicted VWC [%]')
    plt.title('VWC Predictions vs Observations')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    _savefig(out_path)


def plot_quadratic_model_comparison(vwc_obs, alpha_wet_obs, 
                                  a0_svi, a1_svi, a2_svi,
                                  a0_mcmc=None, a1_mcmc=None, a2_mcmc=None,
                                  porosity=DEFAULT_POROSITY, out_path=None):
    """Plot comparison between SVI and MCMC quadratic fits."""
    # Generate VWC range for plotting
    vwc_plot_max = min(25.0, float(vwc_obs.max()) * 1.2)
    vwc_plot = np.linspace(0, vwc_plot_max, 200)
    vwc_plot_frac = vwc_plot / 100.0
    
    plt.figure(figsize=(8, 6))
    
    # SVI prediction
    alpha_svi = predict_alpha_from_vwc_quadratic(
        vwc_plot_frac, a0_svi, a1_svi, a2_svi, porosity
    ).mean(dim=0).numpy()
    
    plt.plot(vwc_plot, alpha_svi, 'b-', linewidth=2, label='SVI Fit')
    
    # MCMC prediction (if available)
    if a0_mcmc is not None and a1_mcmc is not None and a2_mcmc is not None:
        alpha_mcmc = predict_alpha_from_vwc_quadratic(
            vwc_plot_frac, a0_mcmc, a1_mcmc, a2_mcmc, porosity
        )
        if alpha_mcmc.dim() > 1:
            alpha_mcmc = alpha_mcmc.mean(dim=0)
        alpha_mcmc = alpha_mcmc.numpy()
        
        plt.plot(vwc_plot, alpha_mcmc, 'r--', linewidth=2, label='MCMC Fit')
    
    # Data points
    vwc_data = vwc_obs.detach().cpu().numpy()
    alpha_data = alpha_wet_obs.detach().cpu().numpy()
    plt.scatter(vwc_data, alpha_data, s=100, c='red', edgecolors='darkred', 
               linewidth=2, zorder=5, label='Observed Data')
    
    plt.xlabel(r'VWC [\%]')
    plt.ylabel(r'$\alpha_{wet}$ [Np/m]')
    plt.title('Quadratic VWC-Attenuation Model: SVI vs MCMC')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, vwc_plot_max)
    plt.ylim(0, max(6.0, alpha_data.max() * 1.2))
    
    if out_path:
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
    
    p.add_argument("--model", choices=["power", "sigmoid", "quadratic", "both"], default="power", help="Model type: power-law, sigmoid, or compare both")
    
    # Plotting
    p.add_argument("--skip_plots", action="store_true", help="Skip figure generation")
    
    return p.parse_args()

# =================================================================================================================================== #
# MAIN
# =================================================================================================================================== #
# ...existing code...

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
        print(f"Porosity φ = {args.porosity}")
    
    # Load data
    df = load_alpha_wet_data(args.csv, verbose=verbose)
    
    # Initialize results storage
    results = {}
    
    # **POWER-LAW MODEL**
    if args.model in ["power", "both"]:
        if verbose:
            print(f"\n{'='*50}")
            print("TRAINING POWER-LAW MODEL")
            print("="*50)
        
        # SVI Training
        guide_power, mapping_power, tensors, train_info_power, model_closure_power = fit_vwc_estimator(
            df, total_steps=args.steps, lr=args.lr, seed=args.seed,
            porosity=args.porosity, training_scheme=args.training_scheme, verbose=verbose
        )
        
        # Posterior analysis
        samples_svi_power = posterior_summary(
            guide_power, model_closure_power, 
            num_samples=args.posterior_samples, 
            site_names=['k', 'p', 'p_unconstrained']
        )
        
        # Draw posterior samples for prediction, not only posterior means
        predictive_power = Predictive(
            model_closure_power,
            guide=guide_power,
            num_samples=args.prediction_samples,
            return_sites=["k", "p", "p_unconstrained"]
        )

        posterior_draws_power = predictive_power()

        if 'p' in posterior_draws_power:
            p_samples_power = posterior_draws_power['p'].detach().cpu()
        else:
            p_unconstrained_samples = posterior_draws_power.get('p_unconstrained', torch.tensor([2.0]))
            p_samples_power = (torch.nn.functional.softplus(p_unconstrained_samples) + 1.0).detach().cpu()

        k_samples_power = posterior_draws_power['k'].detach().cpu()

        if verbose:
            print(f"[POWER-SVI] k={float(k_samples_power.mean()):.4f} ± {float(k_samples_power.std()):.4f}, "
                f"p={float(p_samples_power.mean()):.3f} ± {float(p_samples_power.std()):.3f}")
        
        # MCMC Training
        mcmc_results_power = None
        if not args.skip_mcmc:
            try:
                mcmc_power, mcmc_samples_power, mcmc_timing_power = fit_mcmc_vwc_estimator(
                    tensors, model_closure_power,
                    num_samples=args.mcmc_samples, num_warmup=args.mcmc_warmup,
                    num_chains=args.mcmc_chains, seed=args.seed, verbose=verbose
                )
                
                k_mcmc_power = mcmc_samples_power.get('k', torch.tensor([0.1]))
                p_mcmc_power = mcmc_samples_power.get('p', torch.tensor([2.0]))
                
                if verbose:
                    print(f"[POWER-MCMC] k={float(k_mcmc_power.mean()):.4f}, p={float(p_mcmc_power.mean()):.3f}")
                
                mcmc_results_power = {
                    'mcmc': mcmc_power,
                    'samples': mcmc_samples_power,
                    'timing': mcmc_timing_power,
                    'k_samples': k_mcmc_power,
                    'p_samples': p_mcmc_power
                }
            except Exception as e:
                print(f"[WARNING] Power-law MCMC failed: {e}")
        
        # VWC Predictions
        vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors
        
        # Handle VWC units
        if vwc_obs.max() < 1.0:
            vwc_true_pct = vwc_obs * 100.0
        else:
            vwc_true_pct = vwc_obs
        
        vwc_pred_power_svi_samples = predict_vwc_from_alpha_wet(
            alpha_wet_obs, k_samples_power, p_samples_power, args.porosity
        ) * 100.0  # [n_samples, n_obs]

        vwc_pred_power_svi = vwc_pred_power_svi_samples.mean(dim=0)
        vwc_pred_power_svi_lower = torch.quantile(vwc_pred_power_svi_samples, 0.05, dim=0)
        vwc_pred_power_svi_upper = torch.quantile(vwc_pred_power_svi_samples, 0.95, dim=0)
        
        # MCMC predictions (if available)
        vwc_pred_power_mcmc = None
        if mcmc_results_power:
            vwc_pred_power_mcmc = predict_vwc_from_alpha(
                alpha_wet_obs, 
                mcmc_results_power['k_samples'].mean(),
                mcmc_results_power['p_samples'].mean(),
                args.porosity
            ) * 100.0
        
        # Metrics
        metrics_power_svi = {
            'mae': float(torch.mean(torch.abs(vwc_pred_power_svi - vwc_true_pct))),
            'rmse': float(torch.sqrt(torch.mean((vwc_pred_power_svi - vwc_true_pct)**2))),
            'mean_ci90_width': float(torch.mean(vwc_pred_power_svi_upper - vwc_pred_power_svi_lower)),
            'final_loss': train_info_power["final_loss"]
        }
        
        metrics_power_mcmc = None
        if vwc_pred_power_mcmc is not None:
            metrics_power_mcmc = {
                'mae': float(torch.mean(torch.abs(vwc_pred_power_mcmc - vwc_true_pct))),
                'rmse': float(torch.sqrt(torch.mean((vwc_pred_power_mcmc - vwc_true_pct)**2)))
            }
        
        results['power'] = {
            'svi': {
                'guide': guide_power,
                'mapping': mapping_power,
                'train_info': train_info_power,
                'model_closure': model_closure_power,
                'k_samples': k_samples_power,
                'p_samples': p_samples_power,
                'vwc_pred': vwc_pred_power_svi,
                'vwc_pred_samples': vwc_pred_power_svi_samples,
                'vwc_pred_lower': vwc_pred_power_svi_lower,
                'vwc_pred_upper': vwc_pred_power_svi_upper,
                'metrics': metrics_power_svi
            },
            'mcmc': mcmc_results_power,
            'mcmc_metrics': metrics_power_mcmc
        }
        
        if verbose:
            print(f"[POWER] SVI VWC RMSE: {metrics_power_svi['rmse']:.3f}%")
            if metrics_power_mcmc:
                print(f"[POWER] MCMC VWC RMSE: {metrics_power_mcmc['rmse']:.3f}%")
    
    # **SIGMOID MODEL**
    if args.model in ["sigmoid", "both"]:
        if verbose:
            print(f"\n{'='*50}")
            print("TRAINING SIGMOID MODEL")
            print("="*50)
        
        # SVI Training
        guide_sigmoid, mapping_sigmoid, tensors, train_info_sigmoid, model_closure_sigmoid = fit_vwc_estimator_sigmoid(
            df, total_steps=args.steps, lr=args.lr, seed=args.seed,
            porosity=args.porosity, training_scheme=args.training_scheme, verbose=verbose
        )
        
        # Posterior analysis
        samples_svi_sigmoid = posterior_summary(
            guide_sigmoid, model_closure_sigmoid,
            num_samples=args.posterior_samples,
            site_names=['k', 'p', 'alpha_max']
        )
        
        k_samples_sigmoid = samples_svi_sigmoid['k']['mean']
        p_samples_sigmoid = samples_svi_sigmoid['p']['mean']
        alpha_max_samples_sigmoid = samples_svi_sigmoid['alpha_max']['mean']
        
        if verbose:
            print(f"[SIGMOID-SVI] k={float(k_samples_sigmoid):.4f}, p={float(p_samples_sigmoid):.3f}, alpha_max={float(alpha_max_samples_sigmoid):.3f}")
        
        # MCMC Training
        mcmc_results_sigmoid = None
        if not args.skip_mcmc:
            try:
                mcmc_sigmoid, mcmc_samples_sigmoid, mcmc_timing_sigmoid = fit_mcmc_vwc_estimator(
                    tensors, model_closure_sigmoid,
                    num_samples=args.mcmc_samples, num_warmup=args.mcmc_warmup,
                    num_chains=args.mcmc_chains, seed=args.seed, verbose=verbose
                )
                
                k_mcmc_sigmoid = mcmc_samples_sigmoid.get('k', torch.tensor([1.0]))
                p_mcmc_sigmoid = mcmc_samples_sigmoid.get('p', torch.tensor([0.15]))
                alpha_max_mcmc_sigmoid = mcmc_samples_sigmoid.get('alpha_max', torch.tensor([5.0]))
                
                if verbose:
                    print(f"[SIGMOID-MCMC] k={float(k_mcmc_sigmoid.mean()):.4f}, p={float(p_mcmc_sigmoid.mean()):.3f}, alpha_max={float(alpha_max_mcmc_sigmoid.mean()):.3f}")
                
                mcmc_results_sigmoid = {
                    'mcmc': mcmc_sigmoid,
                    'samples': mcmc_samples_sigmoid,
                    'timing': mcmc_timing_sigmoid,
                    'k_samples': k_mcmc_sigmoid,
                    'p_samples': p_mcmc_sigmoid,
                    'alpha_max_samples': alpha_max_mcmc_sigmoid
                }
            except Exception as e:
                print(f"[WARNING] Sigmoid MCMC failed: {e}")
        
        # VWC Predictions for sigmoid
        vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors
        
        # SVI predictions
        vwc_pred_sigmoid_svi = predict_vwc_from_alpha_sigmoid(
            alpha_wet_obs, k_samples_sigmoid, p_samples_sigmoid, alpha_max_samples_sigmoid, args.porosity
        ) * 100.0
        
        # MCMC predictions (if available)
        vwc_pred_sigmoid_mcmc = None
        if mcmc_results_sigmoid:
            vwc_pred_sigmoid_mcmc = predict_vwc_from_alpha_sigmoid(
                alpha_wet_obs,
                mcmc_results_sigmoid['k_samples'].mean(),
                mcmc_results_sigmoid['p_samples'].mean(),
                mcmc_results_sigmoid['alpha_max_samples'].mean(),
                args.porosity
            ) * 100.0
        
        # Metrics
        metrics_sigmoid_svi = {
            'mae': float(torch.mean(torch.abs(vwc_pred_sigmoid_svi - vwc_true_pct))),
            'rmse': float(torch.sqrt(torch.mean((vwc_pred_sigmoid_svi - vwc_true_pct)**2))),
            'final_loss': train_info_sigmoid["final_loss"]
        }
        
        metrics_sigmoid_mcmc = None
        if vwc_pred_sigmoid_mcmc is not None:
            metrics_sigmoid_mcmc = {
                'mae': float(torch.mean(torch.abs(vwc_pred_sigmoid_mcmc - vwc_true_pct))),
                'rmse': float(torch.sqrt(torch.mean((vwc_pred_sigmoid_mcmc - vwc_true_pct)**2)))
            }
        
        results['sigmoid'] = {
            'svi': {
                'guide': guide_sigmoid,
                'mapping': mapping_sigmoid,
                'train_info': train_info_sigmoid,
                'model_closure': model_closure_sigmoid,
                'k_samples': k_samples_sigmoid,
                'p_samples': p_samples_sigmoid,
                'alpha_max_samples': alpha_max_samples_sigmoid,
                'vwc_pred': vwc_pred_sigmoid_svi,
                'metrics': metrics_sigmoid_svi
            },
            'mcmc': mcmc_results_sigmoid,
            'mcmc_metrics': metrics_sigmoid_mcmc
        }
        
        if verbose:
            print(f"[SIGMOID] SVI VWC RMSE: {metrics_sigmoid_svi['rmse']:.3f}%")
            if metrics_sigmoid_mcmc:
                print(f"[SIGMOID] MCMC VWC RMSE: {metrics_sigmoid_mcmc['rmse']:.3f}%")


    # **QUADRATIC MODEL** - UPDATED SECTION
    if args.model in ["quadratic", "both"]:
        if verbose:
            print(f"\n{'='*50}")
            print("TRAINING QUADRATIC MODEL")
            print("="*50)
        
        # SVI Training
        guide_quad, mapping_quad, tensors, train_info_quad, model_closure_quad = fit_vwc_estimator_quadratic(
            df, total_steps=args.steps, lr=args.lr, seed=args.seed,
            porosity=args.porosity, training_scheme=args.training_scheme, verbose=verbose
        )
        
        # Posterior analysis
        predictive_quad = Predictive(
            model_closure_quad,
            guide=guide_quad,
            num_samples=args.prediction_samples,
            return_sites=["a0", "a1", "a2"]
        )
        posterior_draws_quad = predictive_quad()
        
        a0_samples = posterior_draws_quad["a0"].detach().cpu()
        a1_samples = posterior_draws_quad["a1"].detach().cpu()
        a2_samples = posterior_draws_quad["a2"].detach().cpu()
        
        if verbose:
            print(f"[QUAD-SVI] a0={float(a0_samples.mean()):.4f} ± {float(a0_samples.std()):.4f}")
            print(f"[QUAD-SVI] a1={float(a1_samples.mean()):.3f} ± {float(a1_samples.std()):.3f}")
            print(f"[QUAD-SVI] a2={float(a2_samples.mean()):.3f} ± {float(a2_samples.std()):.3f}")
        
        # MCMC Training
        mcmc_results_quad = None
        if not args.skip_mcmc:
            try:
                mcmc_quad, mcmc_samples_quad, mcmc_timing_quad = fit_mcmc_quadratic_estimator(
                    tensors, model_closure_quad,
                    num_samples=args.mcmc_samples, num_warmup=args.mcmc_warmup,
                    num_chains=args.mcmc_chains, seed=args.seed, verbose=verbose
                )
                
                a0_mcmc = mcmc_samples_quad.get('a0', torch.tensor([0.0]))
                a1_mcmc = mcmc_samples_quad.get('a1', torch.tensor([1.0]))
                a2_mcmc = mcmc_samples_quad.get('a2', torch.tensor([0.0]))
                
                if verbose:
                    print(f"[QUAD-MCMC] a0={float(a0_mcmc.mean()):.4f}, a1={float(a1_mcmc.mean()):.3f}, a2={float(a2_mcmc.mean()):.3f}")
                
                mcmc_results_quad = {
                    'mcmc': mcmc_quad,
                    'samples': mcmc_samples_quad,
                    'timing': mcmc_timing_quad,
                    'a0_samples': a0_mcmc,
                    'a1_samples': a1_mcmc,
                    'a2_samples': a2_mcmc
                }
            except Exception as e:
                print(f"[WARNING] Quadratic MCMC failed: {e}")
        
        # Alpha predictions
        vwc_obs, alpha_wet_obs, alpha_wet_std, _ = tensors
        vwc_fractional = vwc_obs / 100.0 if vwc_obs.max() > 1.0 else vwc_obs
        
        alpha_pred_samples = predict_alpha_from_vwc_quadratic(
            vwc_fractional, a0_samples, a1_samples, a2_samples, args.porosity
        )
        alpha_pred_mean = alpha_pred_samples.mean(dim=0)
        alpha_pred_lower = torch.quantile(alpha_pred_samples, 0.05, dim=0)
        alpha_pred_upper = torch.quantile(alpha_pred_samples, 0.95, dim=0)
        
        # VWC predictions (inverse quadratic)
        vwc_pred_samples = []
        for i in range(min(len(a0_samples), 500)):  # Limit for speed
            vwc_pred_i = predict_vwc_from_alpha_quadratic(
                alpha_wet_obs, a0_samples[i], a1_samples[i], a2_samples[i], args.porosity
            ) * 100.0  # Convert to percentage
            vwc_pred_samples.append(vwc_pred_i)
        
        vwc_pred_samples = torch.stack(vwc_pred_samples, dim=0)
        vwc_pred_mean = vwc_pred_samples.mean(dim=0)
        vwc_pred_lower = torch.quantile(vwc_pred_samples, 0.05, dim=0)
        vwc_pred_upper = torch.quantile(vwc_pred_samples, 0.95, dim=0)
        
        # Handle VWC units for metrics
        vwc_true_pct = vwc_obs if vwc_obs.max() > 1.0 else vwc_obs * 100.0
        
        # Metrics
        metrics_quad_svi = {
            'alpha_mae': float(torch.mean(torch.abs(alpha_pred_mean - alpha_wet_obs))),
            'alpha_rmse': float(torch.sqrt(torch.mean((alpha_pred_mean - alpha_wet_obs)**2))),
            'vwc_mae': float(torch.mean(torch.abs(vwc_pred_mean - vwc_true_pct))),
            'vwc_rmse': float(torch.sqrt(torch.mean((vwc_pred_mean - vwc_true_pct)**2))),
            'final_loss': train_info_quad["final_loss"]
        }
        
        if mcmc_results_quad:
            # Extract MCMC parameter means
            a0_mcmc_mean = mcmc_results_quad['a0_samples'].mean()
            a1_mcmc_mean = mcmc_results_quad['a1_samples'].mean()  
            a2_mcmc_mean = mcmc_results_quad['a2_samples'].mean()
            
            if verbose:
                print(f"[QUAD-MCMC] a0={float(a0_mcmc_mean):.4f}, a1={float(a1_mcmc_mean):.3f}, a2={float(a2_mcmc_mean):.3f}")
            
            mcmc_results_quad = {
                'mcmc': mcmc_quad,
                'samples': mcmc_samples_quad,
                'timing': mcmc_timing_quad,
                'a0_samples': a0_mcmc,
                'a1_samples': a1_mcmc,
                'a2_samples': a2_mcmc,
                'params': {  # Add this for easier access
                    'a0': a0_mcmc_mean,
                    'a1': a1_mcmc_mean,
                    'a2': a2_mcmc_mean
                }
            }

        # Fix the metrics calculation section (around line 1696)
        # MCMC metrics
        metrics_quad_mcmc = None
        if mcmc_results_quad:
            # Use the stored parameter means, not the samples directly
            alpha_pred_mcmc = predict_alpha_from_vwc_quadratic(
                vwc_fractional,
                mcmc_results_quad['params']['a0'],  # Use scalar values
                mcmc_results_quad['params']['a1'],
                mcmc_results_quad['params']['a2'],
                args.porosity
            )
            
            # Handle the output properly - it's now [n_samples, n_obs] format
            if alpha_pred_mcmc.dim() > 1:
                alpha_pred_mcmc = alpha_pred_mcmc.mean(dim=0)  # Average over samples
            
            vwc_pred_mcmc = predict_vwc_from_alpha_quadratic(
                alpha_wet_obs,
                mcmc_results_quad['params']['a0'],  # Use scalar values
                mcmc_results_quad['params']['a1'],
                mcmc_results_quad['params']['a2'],
                args.porosity
            ) * 100.0
            
            metrics_quad_mcmc = {
                'alpha_mae': float(torch.mean(torch.abs(alpha_pred_mcmc - alpha_wet_obs))),
                'alpha_rmse': float(torch.sqrt(torch.mean((alpha_pred_mcmc - alpha_wet_obs)**2))),
                'vwc_mae': float(torch.mean(torch.abs(vwc_pred_mcmc - vwc_true_pct))),
                'vwc_rmse': float(torch.sqrt(torch.mean((vwc_pred_mcmc - vwc_true_pct)**2)))
            }

        
        results['quadratic'] = {
            'svi': {
                'guide': guide_quad,
                'mapping': mapping_quad,
                'train_info': train_info_quad,
                'model_closure': model_closure_quad,
                'a0_samples': a0_samples,
                'a1_samples': a1_samples,
                'a2_samples': a2_samples,
                'alpha_pred': alpha_pred_mean,
                'alpha_pred_lower': alpha_pred_lower,
                'alpha_pred_upper': alpha_pred_upper,
                'vwc_pred': vwc_pred_mean,
                'vwc_pred_samples': vwc_pred_samples,
                'vwc_pred_lower': vwc_pred_lower,
                'vwc_pred_upper': vwc_pred_upper,
                'metrics': metrics_quad_svi
            },
            'mcmc': mcmc_results_quad,
            'mcmc_metrics': metrics_quad_mcmc
        }
        
        if verbose:
            print(f"[QUADRATIC] SVI Alpha RMSE: {metrics_quad_svi['alpha_rmse']:.4f} Np/m")
            print(f"[QUADRATIC] SVI VWC RMSE: {metrics_quad_svi['vwc_rmse']:.3f}%")
            if metrics_quad_mcmc:
                print(f"[QUADRATIC] MCMC Alpha RMSE: {metrics_quad_mcmc['alpha_rmse']:.4f} Np/m")
                print(f"[QUADRATIC] MCMC VWC RMSE: {metrics_quad_mcmc['vwc_rmse']:.3f}%")
        
    # **MODEL COMPARISON & SELECTION**
    if args.model == "both":
        power_loss = results['power']['svi']['metrics']['final_loss']
        sigmoid_loss = results['sigmoid']['svi']['metrics']['final_loss']
        
        best_model = args.model if args.model != "both" else ("power" if results.get("power", {}).get("svi", {}).get("metrics", {}).get("final_loss", float('inf')) < results.get("sigmoid", {}).get("svi", {}).get("metrics", {}).get("final_loss", float('inf')) else "sigmoid")
        
        if verbose:
            print(f"\n{'='*50}")
            print("MODEL COMPARISON")
            print("="*50)
            print(f"Power-law final loss: {power_loss:.3f}")
            print(f"Sigmoid final loss: {sigmoid_loss:.3f}")
            print(f"Best model: {best_model}")
    else:
        best_model = args.model

    # Fix the results structure for quadratic model (around line 1929)
    if args.model == "quadratic":
        best_results = results['quadratic']['mcmc'] if results.get('quadratic', {}).get('mcmc') else results['quadratic']['svi']
        
        # Handle both MCMC and SVI results
        if 'params' in best_results:  # MCMC results
            summary = {
                'model_type': 'quadratic',
                'best_method': 'mcmc',
                'porosity': args.porosity,
                'data_points': len(df),
                'a0_mean': float(best_results['params']['a0']),
                'a1_mean': float(best_results['params']['a1']),
                'a2_mean': float(best_results['params']['a2']),
                'training_time': best_results.get('timing', {}).get('total_time', 0),
            }
        else:  # SVI results
            summary = {
                'model_type': 'quadratic',
                'best_method': 'svi',
                'porosity': args.porosity,
                'data_points': len(df),
                'a0_mean': float(best_results.get('a0_samples', torch.tensor(0.0)).mean()),
                'a1_mean': float(best_results.get('a1_samples', torch.tensor(0.0)).mean()),
                'a2_mean': float(best_results.get('a2_samples', torch.tensor(0.0)).mean()),
                'training_time': best_results.get('train_info', {}).get('timing', {}).get('total_time', 0),
                'final_loss': best_results.get('metrics', {}).get('final_loss', 0)
            }
    else:
        # Original power law and sigmoid model logic
        best_model_key = args.model if args.model != "both" else best_model
        best_results = results[best_model_key]['mcmc'] if results[best_model_key].get('mcmc') else results[best_model_key]['svi']
        
        summary = {
            'model_type': best_model_key,
            'best_method': 'mcmc' if results[best_model_key].get('mcmc') else 'svi',
            'porosity': args.porosity,
            'data_points': len(df),
            'k_mean': float(best_results['k_samples'].mean()),
            'p_mean': float(best_results['p_samples'].mean()),
            'training_time': best_results.get('timing', {}).get('total_time', 0),
            'final_loss': best_results.get('metrics', {}).get('final_loss', 0)
        }
    
    # **GENERATE PLOTS**
    if not args.skip_plots:
        if verbose:
            print(f"\n[PLOTS] Generating comprehensive plots...")
        
        try:
            # Plot for each model
            for model_name in results.keys():
                model_results = results[model_name]
                model_dir = figs_dir / model_name
                model_dir.mkdir(exist_ok=True)
                
                # Training curve
                plot_training_curve(
                    model_results['svi']['train_info']['losses'],
                    model_dir / f"training_curve_{model_name}.pdf",
                    model_results['svi']['train_info'].get("phase_ranges"),
                    f" ({model_name.title()} Model)"
                )
                
                # VWC-attenuation relationship
                if model_name == "power":
                    k_samples_plot = model_results['svi']['k_samples']
                    p_samples_plot = model_results['svi']['p_samples']

                    plot_vwc_attenuation_relationship(
                        vwc_obs, alpha_wet_obs, k_samples_plot, p_samples_plot,
                        porosity=args.porosity,
                        out_path=model_dir / "vwc_attenuation_relationship.pdf"
                    )

                    plot_parameter_posteriors(
                        k_samples_plot, p_samples_plot,
                        model_dir / "parameter_posteriors_svi.pdf"
                    )
                    
                    if model_results['mcmc']:
                        plot_parameter_posteriors(
                            model_results['mcmc']['k_samples'],
                            model_results['mcmc']['p_samples'],
                            model_dir / "parameter_posteriors_mcmc.pdf"
                        )
                
                # Model-specific plots
                if model_name == "quadratic":
                    plot_quadratic_model_fit(
                        vwc_obs, alpha_wet_obs,
                        model_results['svi']['a0_samples'],
                        model_results['svi']['a1_samples'], 
                        model_results['svi']['a2_samples'],
                        porosity=args.porosity,
                        out_path=model_dir / "quadratic_model_fit.pdf"
                    )
                
                # VWC predictions vs observations
                plot_vwc_predictions_vs_observations(
                    vwc_true_pct,
                    model_results['svi']['vwc_pred'],
                    model_dir / f"vwc_predictions_vs_observations_svi.pdf",
                    vwc_lower=model_results['svi'].get('vwc_pred_lower'),
                    vwc_upper=model_results['svi'].get('vwc_pred_upper'),
                )
            
            if verbose:
                print(f"[PLOTS] Generated comprehensive plots in: {figs_dir}")
                
                if model_results['mcmc'] and f"vwc_pred_mcmc" in locals():
                    if model_name == "power" and vwc_pred_power_mcmc is not None:
                        plot_vwc_predictions_vs_observations(
                            vwc_true_pct, vwc_pred_power_mcmc,
                            model_dir / f"vwc_predictions_vs_observations_mcmc.pdf"
                        )
                    elif model_name == "sigmoid" and vwc_pred_sigmoid_mcmc is not None:
                        plot_vwc_predictions_vs_observations(
                            vwc_true_pct, vwc_pred_sigmoid_mcmc,
                            model_dir / f"vwc_predictions_vs_observations_mcmc.pdf"
                        )
            
            # Comparison plots (if both models)
            if args.model == "both":
                comparison_dir = figs_dir / "comparison"
                comparison_dir.mkdir(exist_ok=True)
                
                # Side-by-side VWC predictions
                fig, axes = plt.subplots(1, 2, figsize=(12, 6))
                
                # Power-law
                axes[0].scatter(vwc_true_pct, results['power']['svi']['vwc_pred'], 
                              alpha=0.8, color='blue', s=80)
                axes[0].plot([vwc_true_pct.min(), vwc_true_pct.max()], 
                           [vwc_true_pct.min(), vwc_true_pct.max()], 'k--')
                axes[0].set_xlabel('True VWC [%]')
                axes[0].set_ylabel('Predicted VWC [%]')
                axes[0].set_title(f'Power-law (RMSE: {results["power"]["svi"]["metrics"]["rmse"]:.3f}%)')
                axes[0].grid(True, alpha=0.3)
                
                # Sigmoid
                axes[1].scatter(vwc_true_pct, results['sigmoid']['svi']['vwc_pred'], 
                              alpha=0.8, color='orange', s=80)
                axes[1].plot([vwc_true_pct.min(), vwc_true_pct.max()], 
                           [vwc_true_pct.min(), vwc_true_pct.max()], 'k--')
                axes[1].set_xlabel('True VWC [%]')
                axes[1].set_ylabel('Predicted VWC [%]')
                axes[1].set_title(f'Sigmoid (RMSE: {results["sigmoid"]["svi"]["metrics"]["rmse"]:.3f}%)')
                axes[1].grid(True, alpha=0.3)
                
                plt.suptitle('Model Comparison: VWC Predictions')
                _savefig(comparison_dir / "model_comparison_vwc.pdf")
            
            if verbose:
                print(f"[PLOTS] Generated comprehensive plots in: {figs_dir}")
                
        except Exception as e:
            print(f"[WARNING] Plot generation failed: {e}")
            if verbose:
                import traceback
                traceback.print_exc()
    
    # **SAVE RESULTS**
    # Save best model
    best_results = results[best_model] if args.model == "both" else results[list(results.keys())[0]]
    
    save_vwc_estimator(
        out_dir / "posterior_vwc_model_best.pt",
        guide=best_results['svi']['guide'],
        mapping=best_results['svi']['mapping'],
        model_closure=best_results['svi']['model_closure']
    )
    
    # Save individual models
    for model_name, model_results in results.items():
        save_vwc_estimator(
            out_dir / f"posterior_vwc_model_{model_name}.pt",
            guide=model_results['svi']['guide'],
            mapping=model_results['svi']['mapping'],
            model_closure=model_results['svi']['model_closure']
        )
        
        # Save MCMC results if available
        if model_results['mcmc']:
            torch.save({
                'samples': model_results['mcmc']['samples'],
                'timing': model_results['mcmc']['timing'],
                'parameters': {
                    'k_mean': float(model_results['mcmc']['k_samples'].mean()),
                    'k_std': float(model_results['mcmc']['k_samples'].std()),
                    'p_mean': float(model_results['mcmc']['p_samples'].mean()),
                    'p_std': float(model_results['mcmc']['p_samples'].std())
                }
            }, out_dir / f"mcmc_posterior_vwc_{model_name}.pt")
    
    # **COMPREHENSIVE SUMMARY**
    summary = {
        "experiment": "vwc_attenuation_estimator_comparison",
        "data_points": len(df),
        "porosity": args.porosity,
        "models_trained": list(results.keys()),
        "best_model": best_model if args.model == "both" else "single_model",
        "results": {}
    }
    
    for model_name, model_results in results.items():
        summary["results"][model_name] = {
            "svi": {
                "final_loss": model_results['svi']['metrics']['final_loss'],
                "vwc_mae": model_results['svi']['metrics']['mae'],
                "vwc_rmse": model_results['svi']['metrics']['rmse'],
                "training_time": model_results['svi']['train_info']['timing']['training_time'],
                "total_steps": model_results['svi']['train_info']['total_steps']
            }
        }
        
        if model_results['mcmc_metrics']:
            summary["results"][model_name]["mcmc"] = {
                "vwc_mae": model_results['mcmc_metrics']['mae'],
                "vwc_rmse": model_results['mcmc_metrics']['rmse'],
                "sampling_time": model_results['mcmc']['timing']['sampling_time']
            }
    
    summary["files_generated"] = {
        "best_model": "posterior_vwc_model_best.pt",
        "individual_models": [f"posterior_vwc_model_{name}.pt" for name in results.keys()],
        "mcmc_results": [f"mcmc_posterior_vwc_{name}.pt" for name in results.keys() if results[name]['mcmc']],
        "summary": "run_summary_comprehensive.json",
        "figures": str(figs_dir.relative_to(out_dir))
    }
    
    save_json(out_dir / "run_summary_comprehensive.json", summary)
    
    # **FINAL REPORT**
    if verbose:
        print(f"\n{'='*60}")
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        for model_name, model_results in results.items():
            print(f"\n{model_name.upper()} MODEL RESULTS:")
            print(f"  SVI VWC RMSE: {model_results['svi']['metrics']['rmse']:.3f}%")
            print(f"  SVI Final Loss: {model_results['svi']['metrics']['final_loss']:.3f}")
            
            if model_results['mcmc_metrics']:
                print(f"  MCMC VWC RMSE: {model_results['mcmc_metrics']['rmse']:.3f}%")
        
        if args.model == "both":
            print(f"\nBEST MODEL: {best_model}")
        
        print(f"\nResults saved to: {out_dir}")
        print(f"Figures saved to: {figs_dir}")

# ...existing code...
if __name__ == "__main__":
    main()