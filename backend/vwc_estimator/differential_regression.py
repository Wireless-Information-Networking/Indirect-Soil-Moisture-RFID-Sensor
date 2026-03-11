# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Differential RSSI Regression for Moisture Estimation                                                                               #
#                                                                                                                                     #
# Stage 1: Estimate alpha_dry from differential dry soil measurements                                                                #
# Stage 2: Estimate alpha_wet (moisture-induced attenuation) using sequential Bayesian updating                                    #
#                                                                                                                                     #
# Physics: Δ_RSSI = -17.372 * (alpha_dry + alpha_wet) * (d1 - d2)                                                                  #
# Noise: σ_diff = sqrt(σ_rx1² + σ_rx2²) where each σ_rx follows the same model as baseline                                        #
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
from scipy.stats import norm, halfnorm, gaussian_kde, kstest

import sys
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from style import style

# =================================================================================================================================== #
# CONFIGURATION
# =================================================================================================================================== #
EPS = 1e-6
DEFAULT_RSSI_RESOLUTION_DB = 1.0

# =================================================================================================================================== #
# DATA LOADING & HELPERS
# =================================================================================================================================== #
def load_differential_data(csv_path, verbose=True):
    """Load preprocessed differential data."""
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"[INFO] Loaded {len(df)} differential measurements from {csv_path}")
        print(f"[INFO] Columns: {list(df.columns)}")
    return df

def make_differential_tensors_dry(df):
    """Convert dry soil differential data to tensors."""
    delta_rssi = torch.tensor(df["delta_rssi"].values, dtype=torch.float32)
    depth_diff = torch.tensor(df["depth_diff"].values, dtype=torch.float32)
    
    # Individual tag noise (for proper differential noise calculation)
    sigma_diff_emp = None
    if "sigma_diff_emp" in df.columns:
        sigma_diff_emp = torch.tensor(df["sigma_diff_emp"].values, dtype=torch.float32).clamp_min(1e-4)
    
    return delta_rssi, depth_diff, sigma_diff_emp

def make_differential_tensors_wet(df):
    """Convert wet soil differential data to tensors."""
    delta_rssi = torch.tensor(df["delta_rssi"].values, dtype=torch.float32)
    depth_diff = torch.tensor(df["depth_diff"].values, dtype=torch.float32)
    vwc_obs = torch.tensor(df["vwc"].values, dtype=torch.float32).clamp_min(0.0)
    distance_obs = None
    if "distance" in df.columns:
        distance_obs = torch.tensor(df["distance"].values, dtype=torch.float32)

    sigma_diff_emp = None
    if "sigma_diff_emp" in df.columns:
        sigma_diff_emp = torch.tensor(df["sigma_diff_emp"].values, dtype=torch.float32).clamp_min(1e-4)

    return delta_rssi, depth_diff, vwc_obs, sigma_diff_emp, distance_obs

# =================================================================================================================================== #
# STAGE 1: DRY SOIL MODEL
# =================================================================================================================================== #
def model_differential_stage1_dry(delta_rssi, depth_diff, sigma_diff_emp=None, *, 
                                 rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, 
                                 replica_M=1):
    """
    Stage 1: Differential model for dry soil calibration.
    
    Physics: Δ_RSSI = -17.372 * alpha_dry * (d1 - d2)
    Noise: σ_diff = sqrt(σ_rx1² + σ_rx2²) = σ_rx * sqrt(2) (assuming identical rx chains)
    """
    N = len(delta_rssi)
    
    # Prior for dry soil attenuation (same as baseline model)
    alpha_dry = pyro.sample("alpha_dry", dist.HalfNormal(torch.tensor(0.2)))
    
    # Noise model (matches baseline regression noise model)
    sigma0 = float(rssi_resolution_db) / np.sqrt(12.0 * max(int(replica_M), 1))
    sigma_rx = pyro.sample("sigma_rx", dist.HalfNormal(torch.tensor(sigma0)))
    
    # Differential noise: sqrt(σ_rx1² + σ_rx2²) = σ_rx * sqrt(2) assuming identical chains
    sigma_diff_model = sigma_rx * np.sqrt(2.0)
    
    with pyro.plate("data_plate", N):
        # Physics: differential attenuation (note the negative sign for dB loss)
        mu_diff = 17.372 * alpha_dry * depth_diff
        
        # Combined noise model
        if sigma_diff_emp is not None:
            sigma_total = torch.sqrt(sigma_diff_model**2 + sigma_diff_emp**2)
        else:
            sigma_total = sigma_diff_model

        pyro.deterministic("mu_delta", mu_diff)
        pyro.deterministic("sigma_total", sigma_total)
        pyro.sample("delta_obs", dist.Normal(mu_diff, sigma_total), obs=delta_rssi)

# =================================================================================================================================== #
# STAGE 2: WET SOIL MODEL WITH SEQUENTIAL PRIORS
# =================================================================================================================================== #
def _extract_site_stats(stage1_payload, site):
    """Extract mean/std from Stage 1 posterior for sequential priors."""
    if 'posterior' not in stage1_payload or site not in stage1_payload['posterior']:
        return None
    d = stage1_payload['posterior'][site]
    mean = d['mean'] if isinstance(d['mean'], torch.Tensor) else torch.tensor(d['mean'], dtype=torch.float32)
    sd = d['sd'] if isinstance(d['sd'], torch.Tensor) else torch.tensor(d['sd'], dtype=torch.float32)
    return mean, sd

def _sample_seq_halfnormal(name, scale_fallback, stage1_payload):
    """Sample from sequential HalfNormal prior using Stage 1 posterior."""
    stats = _extract_site_stats(stage1_payload, name)
    if stats is None:
        scale = scale_fallback
    else:
        mean, sd = stats
        # For HalfNormal, use the posterior std as the scale (conservative)
        scale = sd.clamp_min(1e-6)
    return pyro.sample(name, dist.HalfNormal(scale))

def _sample_seq_positive(name, fallback_scale, stage1_payload):
    """
    Sequential prior for positive parameters.
    Uses a LogNormal moment-matched approximately to the Stage-1 posterior.
    Falls back to HalfNormal if Stage-1 stats are unavailable.
    """
    stats = _extract_site_stats(stage1_payload, name)

    if stats is None:
        return pyro.sample(name, dist.HalfNormal(fallback_scale))

    mean, sd = stats
    mean = mean.clamp_min(1e-6)
    sd = sd.clamp_min(1e-6)

    # Moment-matched LogNormal:
    # sigma_log^2 = log(1 + (sd^2 / mean^2))
    # mu_log = log(mean) - 0.5 * sigma_log^2
    sigma2_log = torch.log1p((sd / mean) ** 2)
    sigma_log = torch.sqrt(sigma2_log).clamp_min(1e-6)
    mu_log = torch.log(mean) - 0.5 * sigma2_log

    return pyro.sample(name, dist.LogNormal(mu_log, sigma_log))

def model_differential_stage2_wet(delta_rssi, depth_diff, vwc_obs, sigma_diff_emp=None, distance_obs=None, *,
                                 stage1_posterior,
                                 porosity=0.45,
                                 rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB,
                                 replica_M=1):
    """Joint differential wet model: Stage 2 + Stage 3 merged.

    The model is still trained in observation space (delta_rssi), but the moisture-induced
    attenuation is constrained through a monotone calibration law:
        alpha_wet(VWC) = k * (VWC/phi)^p
    This keeps the differential path physically interpretable and avoids learning one free
    attenuation parameter per VWC level.
    """
    N = len(delta_rssi)

    # Sequential priors from Stage 1
    alpha_dry = _sample_seq_positive("alpha_dry", torch.tensor(0.2), stage1_posterior)
    sigma_rx = _sample_seq_positive("sigma_rx", torch.tensor(0.5), stage1_posterior)

    # Calibration-law parameters (merged Stage 3)
    k = pyro.sample("k", dist.LogNormal(torch.tensor(0.0), torch.tensor(0.75)))
    p_raw = pyro.sample("p_raw", dist.Normal(torch.tensor(0.0), torch.tensor(0.5)))
    p = 1.0 + torch.nn.functional.softplus(p_raw)
    pyro.deterministic("p", p)

    vwc_fraction = torch.where(vwc_obs.max() > 1.0, vwc_obs / 100.0, vwc_obs)
    saturation_ratio = (vwc_fraction / float(porosity)).clamp(min=0.0, max=1.0)
    alpha_wet = (k * torch.pow(saturation_ratio.clamp_min(EPS), p)).clamp_min(EPS)
    pyro.deterministic("alpha_wet_mapped", alpha_wet)

    sigma_diff_model = sigma_rx * np.sqrt(2.0)

    with pyro.plate("data_plate", N):
        total_alpha = alpha_dry + alpha_wet
        mu_diff = 17.372 * total_alpha * depth_diff
        if sigma_diff_emp is not None:
            sigma_total = torch.sqrt(sigma_diff_model**2 + sigma_diff_emp**2)
        else:
            sigma_total = sigma_diff_model
        pyro.deterministic("mu_delta", mu_diff)
        pyro.deterministic("sigma_total", sigma_total)
        pyro.sample("delta_obs", dist.Normal(mu_diff, sigma_total), obs=delta_rssi)

# =================================================================================================================================== #
# TRAINING HELPERS
# =================================================================================================================================== #
def _build_stage1_model_closure(tensors, *, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1):
    """Build closure for Stage 1 dry model."""
    delta_rssi, depth_diff, sigma_diff_emp = tensors
    
    def _model():
        return model_differential_stage1_dry(
            delta_rssi, depth_diff, sigma_diff_emp,
            rssi_resolution_db=rssi_resolution_db,
            replica_M=replica_M
        )
    return _model

def _build_stage2_model_closure(tensors, *, stage1_posterior, porosity=0.45, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1):
    """Build closure for Stage 2 wet model."""
    delta_rssi, depth_diff, vwc_obs, sigma_diff_emp, distance_obs = tensors

    def _model():
        return model_differential_stage2_wet(
            delta_rssi, depth_diff, vwc_obs, sigma_diff_emp, distance_obs,
            stage1_posterior=stage1_posterior,
            porosity=porosity,
            rssi_resolution_db=rssi_resolution_db,
            replica_M=replica_M
        )
    return _model

def _run_svi_phase(model_closure, guide, *, steps, lr, clip_norm=5.0, verbose=True, phase_name="phase"):
    """Run one SVI training phase."""
    svi = SVI(model_closure, guide, ClippedAdam({"lr": lr, "clip_norm": clip_norm}), Trace_ELBO())
    
    losses = []
    for step in range(int(steps)):
        loss = svi.step()
        losses.append(float(loss))
        
        if verbose and ((step % 250) == 0 or step == steps - 1):
            window = min(100, len(losses))
            avg_loss = float(np.mean(losses[-window:]))
            print(f"[{phase_name}] step {step+1:>5d}/{steps:<5d} | ELBO: {loss:>12.3f} | Avg(100): {avg_loss:>12.3f}")
    
    return losses

def default_training_scheme(total_steps=6000):
    """Default three-phase training schedule."""
    total_steps = int(total_steps)
    s1 = max(500, int(0.25 * total_steps))
    s2 = max(1000, int(0.50 * total_steps))
    s3 = max(500, total_steps - s1 - s2)
    s3 += total_steps - (s1 + s2 + s3)  # Adjust for rounding
    
    return [
        {"name": "warmup",     "steps": s1, "lr": 1e-2},
        {"name": "main_fit",   "steps": s2, "lr": 5e-3},
        {"name": "fine_tune",  "steps": s3, "lr": 2e-3},
    ]

# =================================================================================================================================== #
# MAIN TRAINING FUNCTIONS
# =================================================================================================================================== #
def fit_differential_stage1_dry(df, *, total_steps=6000, lr=5e-3, seed=0, 
                                rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1,
                                training_scheme="three_phase", verbose=True):
    """Complete Stage 1 training"""
    start_time = time.time()
    
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    
    # Prepare data
    tensors = make_differential_tensors_dry(df)
    model_closure = _build_stage1_model_closure(tensors, rssi_resolution_db=rssi_resolution_db, replica_M=replica_M)
    
    guide = AutoNormal(model_closure)
    
    # Training schedule
    if training_scheme == "single":
        schedule = [{"name": "single", "steps": total_steps, "lr": lr}]
    elif training_scheme == "three_phase":
        schedule = default_training_scheme(total_steps)
    
    # Training
    training_start = time.time()
    all_losses = []
    phase_ranges = []
    global_step = 0
    
    for phase in schedule:
        if verbose:
            print(f"[INFO] Phase '{phase['name']}': {phase['steps']} steps at lr={phase['lr']}")
        
        phase_losses = _run_svi_phase(
            model_closure, guide, 
            steps=phase['steps'], lr=phase['lr'], 
            verbose=verbose, phase_name=phase['name']
        )
        
        phase_ranges.append((global_step, global_step + len(phase_losses)))
        all_losses.extend(phase_losses)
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
        "model": "differential_stage1_dry",
        "rssi_resolution_db": float(rssi_resolution_db),
        "replica_M": int(replica_M),
        "training_scheme": training_scheme
    }
    
    return guide, mapping, tensors, train_info, model_closure

def fit_differential_stage2_wet(df, *, stage1_posterior, total_steps=6000, lr=5e-3, seed=0,
                               porosity=0.45,
                               rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1,
                               training_scheme="three_phase", verbose=True):
    """Complete Stage 2 training"""
    start_time = time.time()
    
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    
    # Prepare data
    tensors = make_differential_tensors_wet(df)
    model_closure = _build_stage2_model_closure(
        tensors, stage1_posterior=stage1_posterior,
        porosity=porosity,
        rssi_resolution_db=rssi_resolution_db, replica_M=replica_M
    )
    
    guide = AutoNormal(model_closure)
    
    # Training schedule (same as Stage 1)
    if training_scheme == "single":
        schedule = [{"name": "single", "steps": total_steps, "lr": lr}]
    elif training_scheme == "three_phase":
        schedule = default_training_scheme(total_steps)
    
    # Training
    training_start = time.time()
    all_losses = []
    phase_ranges = []
    global_step = 0
    
    for phase in schedule:
        if verbose:
            print(f"[INFO] Phase '{phase['name']}': {phase['steps']} steps at lr={phase['lr']}")
        
        phase_losses = _run_svi_phase(
            model_closure, guide, 
            steps=phase['steps'], lr=phase['lr'], 
            verbose=verbose, phase_name=phase['name']
        )
        
        phase_ranges.append((global_step, global_step + len(phase_losses)))
        all_losses.extend(phase_losses)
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
        "model": "differential_stage2_wet_joint_calibration",
        "porosity": float(porosity),
        "rssi_resolution_db": float(rssi_resolution_db),
        "replica_M": int(replica_M),
        "training_scheme": training_scheme
    }
    
    return guide, mapping, tensors, train_info, model_closure

# =================================================================================================================================== #
# MCMC TRAINING
# =================================================================================================================================== #
def fit_mcmc_alternative(tensors, model_closure, *, num_samples=2000, num_warmup=1000, 
                        num_chains=2, max_tree_depth=10, seed=0, verbose=True, stage_name="differential"):
    """MCMC training using NUTS sampler (single chain to avoid Windows pickling issues)."""
    if verbose:
        print(f"\n[MCMC-{stage_name.upper()}] Starting MCMC inference...")
        print(f"    Using single chain with {num_samples * num_chains} samples to avoid multiprocessing issues")
    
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
        print(f"[MCMC-{stage_name.upper()}] Running sampling...")
    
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
        print(f"[MCMC-{stage_name.upper()}] Completed in {timing_info['total_time']:.1f}s")
    
    return mcmc, samples, timing_info

# =================================================================================================================================== #
# POSTERIOR TOOLS & METRICS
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
        }
    return out

def compute_comprehensive_metrics(delta_true, delta_samples, delta_mean=None, confidence_levels=[0.5, 0.8, 0.9, 0.95]):
    """Compute comprehensive metrics for differential predictions."""
    delta_true = delta_true.detach().cpu().numpy() if torch.is_tensor(delta_true) else np.array(delta_true)
    delta_samples = delta_samples.detach().cpu().numpy() if torch.is_tensor(delta_samples) else np.array(delta_samples)
    
    if delta_mean is None:
        delta_mean = np.mean(delta_samples, axis=0)
    else:
        delta_mean = delta_mean.detach().cpu().numpy() if torch.is_tensor(delta_mean) else np.array(delta_mean)
    
    # Basic metrics
    residuals = delta_true - delta_mean
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    
    # R-squared
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((delta_true - np.mean(delta_true))**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    # Prediction intervals
    picp_metrics = {}
    interval_widths = {}
    
    for conf_level in confidence_levels:
        alpha = 1 - conf_level
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        
        delta_lower = np.quantile(delta_samples, lower_q, axis=0)
        delta_upper = np.quantile(delta_samples, upper_q, axis=0)
        
        coverage = np.mean((delta_true >= delta_lower) & (delta_true <= delta_upper))
        width = np.mean(delta_upper - delta_lower)
        
        picp_metrics[f'PICP_{int(conf_level*100)}'] = coverage
        interval_widths[f'Width_{int(conf_level*100)}'] = width
    
    return {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'R2': float(r2),
        **picp_metrics,
        **interval_widths,
        'n_samples': int(len(delta_true)),
        'n_posterior_samples': int(delta_samples.shape[0])
    }

def generate_alpha_wet_csv_from_differential(stage2_posterior_path: Path, wet_data_path: Path,
                                           output_csv_path: Path, verbose=True):
    """
    Generate alpha_wet CSV file from differential Stage 2 results.

    Preferred behavior:
    - If alpha_wet_mapped is available and matches the number of wet observations,
      export one row per wet-data row.
    - Otherwise, if alpha_wet is available per VWC level, map it back to each wet-data row by VWC.
    - Otherwise, fall back to a grouped-per-VWC CSV.

    Output columns are compatible with vwc_estimator.py:
    - vwc
    - alpha_wet
    - alpha_wet_std
    Optional metadata columns are preserved when available.
    """
    if verbose:
        print(f"[CSV-GEN] Loading Stage 2 differential posterior from: {stage2_posterior_path}")
        print(f"[CSV-GEN] Loading wet data from: {wet_data_path}")

    # Load Stage 2 posterior
    posterior_payload = torch.load(stage2_posterior_path, map_location='cpu')

    if 'posterior' not in posterior_payload:
        raise ValueError("No posterior found in Stage 2 results")

    posterior = posterior_payload['posterior']

    # Load wet data
    wet_df = pd.read_csv(wet_data_path)

    if 'vwc' not in wet_df.columns:
        raise ValueError("wet_data CSV must contain a 'vwc' column")

    # --------------------------------------------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------------------------------------------
    def _extract_mean_sd(site_data, default_sd=0.05):
        """
        Accept either:
        - dict with {'mean', 'sd'}
        - tensor of samples
        - tensor/vector of deterministic values
        Returns numpy mean, numpy sd
        """
        if isinstance(site_data, dict):
            if 'mean' not in site_data:
                raise ValueError(f"Posterior dict missing 'mean'. Keys: {list(site_data.keys())}")

            mean_val = site_data['mean']
            sd_val = site_data.get('sd', None)

            if torch.is_tensor(mean_val):
                mean_val = mean_val.detach().cpu().numpy()

            if sd_val is None:
                if np.isscalar(mean_val):
                    sd_val = float(default_sd)
                else:
                    sd_val = np.full(len(np.atleast_1d(mean_val)), default_sd, dtype=float)
            else:
                if torch.is_tensor(sd_val):
                    sd_val = sd_val.detach().cpu().numpy()

            return mean_val, sd_val

        # Tensor / array-like case
        if torch.is_tensor(site_data):
            arr = site_data.detach().cpu()
            if arr.ndim == 0:
                return float(arr.item()), float(default_sd)
            elif arr.ndim == 1:
                return arr.numpy(), np.full(arr.numel(), default_sd, dtype=float)
            else:
                return arr.mean(dim=0).numpy(), arr.std(dim=0).numpy()

        arr = np.asarray(site_data)
        if arr.ndim == 0:
            return float(arr.item()), float(default_sd)
        elif arr.ndim == 1:
            return arr, np.full(arr.size, default_sd, dtype=float)
        else:
            return arr.mean(axis=0), arr.std(axis=0)

    def _to_1d_numpy(x):
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        return np.ravel(x)

    # --------------------------------------------------------------------------------------------------
    # 1) Preferred path: use alpha_wet_mapped if available
    # --------------------------------------------------------------------------------------------------
    if 'alpha_wet_mapped' in posterior:
        if verbose:
            print("[CSV-GEN] Found 'alpha_wet_mapped' in posterior. Trying per-observation export.")

        mapped_mean, mapped_sd = _extract_mean_sd(posterior['alpha_wet_mapped'], default_sd=0.05)
        mapped_mean = _to_1d_numpy(mapped_mean)
        mapped_sd = _to_1d_numpy(mapped_sd)

        if len(mapped_mean) == len(wet_df):
            if len(mapped_sd) == 1:
                mapped_sd = np.full(len(wet_df), float(mapped_sd[0]), dtype=float)
            elif len(mapped_sd) != len(wet_df):
                mapped_sd = np.full(len(wet_df), 0.05, dtype=float)

            output_df = wet_df.copy()
            output_df['alpha_wet'] = mapped_mean
            output_df['alpha_wet_std'] = mapped_sd

            # Keep only relevant columns if present
            preferred_cols = ['vwc', 'distance', 'power_dbm', 'tag_pair', 'alpha_wet', 'alpha_wet_std']
            keep_cols = [c for c in preferred_cols if c in output_df.columns]
            if 'alpha_wet' not in keep_cols:
                keep_cols.append('alpha_wet')
            if 'alpha_wet_std' not in keep_cols:
                keep_cols.append('alpha_wet_std')
            if 'vwc' not in keep_cols:
                keep_cols.insert(0, 'vwc')

            output_df = output_df[keep_cols]
            output_df['method'] = 'differential_regression'
            output_df['source'] = 'stage2_differential_mapped'

            output_csv_path.parent.mkdir(parents=True, exist_ok=True)
            output_df.to_csv(output_csv_path, index=False)

            if verbose:
                print(f"[CSV-GEN] Saved per-observation alpha_wet CSV to: {output_csv_path}")
                print(f"[CSV-GEN] Generated {len(output_df)} rows")
                print(output_df.head())

            return output_df

        else:
            if verbose:
                print(f"[CSV-GEN] 'alpha_wet_mapped' length ({len(mapped_mean)}) does not match wet data length ({len(wet_df)}). Falling back.")

    # --------------------------------------------------------------------------------------------------
    # 2) Fallback: use alpha_wet per VWC level and map back to each row
    # --------------------------------------------------------------------------------------------------
    alpha_wet_key = None
    for key in ['alpha_wet', 'delta_alpha_per_vwc', 'delta_alpha']:
        if key in posterior:
            alpha_wet_key = key
            break

    if alpha_wet_key is None:
        raise ValueError(f"No alpha_wet-like parameter found. Available keys: {list(posterior.keys())}")

    if verbose:
        print(f"[CSV-GEN] Using fallback parameter: {alpha_wet_key}")

    alpha_mean, alpha_sd = _extract_mean_sd(posterior[alpha_wet_key], default_sd=0.05)
    alpha_mean = _to_1d_numpy(alpha_mean)
    alpha_sd = _to_1d_numpy(alpha_sd)

    vwc_levels = np.sort(wet_df['vwc'].unique())

    if verbose:
        print(f"[CSV-GEN] Unique VWC levels in wet data: {vwc_levels.tolist()}")
        print(f"[CSV-GEN] alpha_mean length: {len(alpha_mean)}")
        print(f"[CSV-GEN] alpha_sd length: {len(alpha_sd)}")

    # Case A: one alpha per unique VWC level -> map to each row by VWC
    if len(alpha_mean) == len(vwc_levels):
        if len(alpha_sd) == 1:
            alpha_sd = np.full(len(vwc_levels), float(alpha_sd[0]), dtype=float)
        elif len(alpha_sd) != len(vwc_levels):
            alpha_sd = np.full(len(vwc_levels), 0.05, dtype=float)

        alpha_map = {float(v): float(a) for v, a in zip(vwc_levels, alpha_mean)}
        alpha_sd_map = {float(v): float(s) for v, s in zip(vwc_levels, alpha_sd)}

        output_df = wet_df.copy()
        output_df['alpha_wet'] = output_df['vwc'].map(alpha_map)
        output_df['alpha_wet_std'] = output_df['vwc'].map(alpha_sd_map)

        preferred_cols = ['vwc', 'distance', 'power_dbm', 'tag_pair', 'alpha_wet', 'alpha_wet_std']
        keep_cols = [c for c in preferred_cols if c in output_df.columns]
        if 'alpha_wet' not in keep_cols:
            keep_cols.append('alpha_wet')
        if 'alpha_wet_std' not in keep_cols:
            keep_cols.append('alpha_wet_std')
        if 'vwc' not in keep_cols:
            keep_cols.insert(0, 'vwc')

        output_df = output_df[keep_cols]
        output_df['method'] = 'differential_regression'
        output_df['source'] = 'stage2_differential_vwc_mapped'

        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        output_df.to_csv(output_csv_path, index=False)

        if verbose:
            print(f"[CSV-GEN] Saved per-row VWC-mapped alpha_wet CSV to: {output_csv_path}")
            print(f"[CSV-GEN] Generated {len(output_df)} rows")
            print(output_df.head())

        return output_df

    # Case B: single global alpha_wet -> replicate to all rows
    elif len(alpha_mean) == 1:
        global_mean = float(alpha_mean[0])
        global_sd = float(alpha_sd[0]) if len(alpha_sd) > 0 else 0.05

        output_df = wet_df.copy()
        output_df['alpha_wet'] = global_mean
        output_df['alpha_wet_std'] = global_sd

        preferred_cols = ['vwc', 'distance', 'power_dbm', 'tag_pair', 'alpha_wet', 'alpha_wet_std']
        keep_cols = [c for c in preferred_cols if c in output_df.columns]
        if 'alpha_wet' not in keep_cols:
            keep_cols.append('alpha_wet')
        if 'alpha_wet_std' not in keep_cols:
            keep_cols.append('alpha_wet_std')
        if 'vwc' not in keep_cols:
            keep_cols.insert(0, 'vwc')

        output_df = output_df[keep_cols]
        output_df['method'] = 'differential_regression'
        output_df['source'] = 'stage2_differential_global'

        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        output_df.to_csv(output_csv_path, index=False)

        if verbose:
            print(f"[CSV-GEN] Saved global alpha_wet CSV to: {output_csv_path}")
            print(f"[CSV-GEN] Generated {len(output_df)} rows")
            print(output_df.head())

        return output_df

    # Case C: incompatible shape -> fall back to grouped-per-VWC CSV
    else:
        if verbose:
            print("[CSV-GEN] Could not map alpha_wet cleanly to rows. Falling back to grouped-per-VWC CSV.")

        n = min(len(vwc_levels), len(alpha_mean))
        alpha_sd_fallback = alpha_sd
        if len(alpha_sd_fallback) == 1:
            alpha_sd_fallback = np.full(n, float(alpha_sd_fallback[0]), dtype=float)
        elif len(alpha_sd_fallback) < n:
            alpha_sd_fallback = np.pad(alpha_sd_fallback, (0, n - len(alpha_sd_fallback)), constant_values=0.05)
        else:
            alpha_sd_fallback = alpha_sd_fallback[:n]

        output_df = pd.DataFrame({
            'vwc': vwc_levels[:n],
            'alpha_wet': alpha_mean[:n],
            'alpha_wet_std': alpha_sd_fallback[:n],
            'method': 'differential_regression',
            'source': 'stage2_differential_grouped_fallback'
        })

        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        output_df.to_csv(output_csv_path, index=False)

        if verbose:
            print(f"[CSV-GEN] Saved grouped fallback CSV to: {output_csv_path}")
            print(f"[CSV-GEN] Generated {len(output_df)} rows")
            print(output_df.head())

        return output_df
# =================================================================================================================================== #
# PLOTTING
# =================================================================================================================================== #
def _savefig(path, dpi=600):
    """Save figure with consistent formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()

def plot_training_curve(losses, out_path, phase_ranges=None, title_suffix="", smoothing_window=100):
    """Plot training loss curve."""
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
    
    # FIX: Phase markers - handle tuple format
    if phase_ranges:
        for i, (start_step, end_step) in enumerate(phase_ranges):
            if start_step > 1:
                plt.axvline(start_step, linestyle="--", linewidth=1.0, alpha=0.5)
            
            # Add phase names if available
            phase_names = ["warmup", "main_fit", "fine_tune"]
            phase_name = phase_names[i] if i < len(phase_names) else f"phase_{i}"
            plt.text(start_step + 10, np.nanmin(y), phase_name, 
                    rotation=90, va="bottom", ha="left", fontsize=8)
    
    plt.xlabel("SVI step")
    plt.ylabel("ELBO loss")
    plt.title(f"Differential Model Training Curve{title_suffix}")
    plt.legend()
    plt.grid(True, alpha=0.25)
    _savefig(out_path)

def plot_differential_predictions(delta_true, delta_samples, depth_diff, out_path, title_suffix=""):
    """Plot differential predictions vs observations."""
    delta_mean = np.mean(delta_samples, axis=0)
    delta_lo = np.quantile(delta_samples, 0.025, axis=0)
    delta_hi = np.quantile(delta_samples, 0.975, axis=0)
    
    # Sort by depth difference for clean lines
    idx = np.argsort(depth_diff)
    
    plt.figure(figsize=(10, 6))
    
    # Observations
    plt.scatter(depth_diff, delta_true, s=30, alpha=0.7, label=r"Observed $\Delta RSSI$", zorder=3)
    
    # Predictions
    plt.plot(depth_diff[idx], delta_mean[idx], linewidth=2.5, color='blue', 
            label="Predicted mean", zorder=2)
    plt.fill_between(depth_diff[idx], delta_lo[idx], delta_hi[idx], 
                    alpha=0.3, color='blue', label=r"95\% CI", zorder=1)
    
    plt.xlabel("Depth difference [m]")
    plt.ylabel("Differential RSSI [dB]")
    plt.title(f"Differential Model Predictions{title_suffix}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _savefig(out_path)

def plot_alpha_posterior(samples, stage_name, out_path):
    """Plot posterior distribution of alpha parameters."""
    fig, axes = plt.subplots(1, 2 if 'alpha_wet' in samples else 1, figsize=(12, 5))
    if not isinstance(axes, np.ndarray):
        axes = [axes]
    
    # alpha_dry
    if 'alpha_dry' in samples:
        alpha_dry_samples = samples['alpha_dry'].numpy().flatten()
        axes[0].hist(alpha_dry_samples, bins=50, density=True, alpha=0.7, color='brown')
        axes[0].set_xlabel(r'$\alpha_{dry}$ [Np/m]')
        axes[0].set_ylabel('Density')
        axes[0].set_title(r'Posterior: $\alpha_{dry}$')
        axes[0].grid(True, alpha=0.3)
        
        mean_val = np.mean(alpha_dry_samples)
        axes[0].axvline(mean_val, color='red', linestyle='--', 
                       label=f'Mean = {mean_val:.3f}')
        axes[0].legend()
    
    # alpha_wet (if Stage 2)
    if 'alpha_wet' in samples and len(axes) > 1:
        alpha_wet_samples = samples['alpha_wet'].numpy().flatten()
        axes[1].hist(alpha_wet_samples, bins=50, density=True, alpha=0.7, color='blue')
        axes[1].set_xlabel(r'$\alpha_{wet}$ [Np/m]')
        axes[1].set_ylabel('Density')
        axes[1].set_title(r'Posterior: $\alpha_{wet}$ (moisture-induced)')
        axes[1].grid(True, alpha=0.3)
        
        mean_val = np.mean(alpha_wet_samples)
        axes[1].axvline(mean_val, color='red', linestyle='--', 
                       label=f'Mean = {mean_val:.3f}')
        axes[1].legend()
    
    plt.suptitle(f'Attenuation Parameters - {stage_name}')
    _savefig(out_path)

# =================================================================================================================================== #
# IO HELPERS
# =================================================================================================================================== #
def save_posterior_for_next_stage(path, *, guide, mapping, model_closure, num_samples=5000, site_names=None):
    """Save posterior for sequential Bayesian updating."""
    summary = posterior_summary(guide, model_closure, num_samples=num_samples, site_names=site_names)
    
    payload = {
        "posterior": summary,
        "mapping": mapping,
        "site_names": site_names if site_names else list(summary.keys()),
        "num_samples": num_samples
    }
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)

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

# =================================================================================================================================== #
# CLI
# =================================================================================================================================== #
def _parse_args():
    p = argparse.ArgumentParser(description="Differential RSSI regression for moisture estimation")
    
    # Stage selection
    p.add_argument("--stage", choices=["dry", "wet"], required=True,
                   help="Training stage: 'dry' for Stage 1, 'wet' for Stage 2")
    
    # Data
    p.add_argument("--csv", type=str, required=True, help="Path to preprocessed differential CSV")
    p.add_argument("--stage1_posterior", type=str, default=None,
                   help="Path to Stage 1 posterior (required for Stage 2)")
    p.add_argument("--out_dir", type=str, default="artifacts_differential", help="Output directory")
    
    # Training
    p.add_argument("--steps", type=int, default=6000, help="Total SVI steps")
    p.add_argument("--lr", type=float, default=5e-3, help="Base learning rate")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--training_scheme", choices=["single", "three_phase"], default="three_phase")
    p.add_argument("--quiet", action="store_true", help="Reduce output")
    
    # Model parameters
    p.add_argument("--rssi_resolution_db", type=float, default=DEFAULT_RSSI_RESOLUTION_DB)
    p.add_argument("--replica_M", type=int, default=1)
    
    # Sampling
    p.add_argument("--posterior_samples", type=int, default=5000)
    p.add_argument("--ppc_samples", type=int, default=1000)
    
    # MCMC
    p.add_argument("--skip_mcmc", action="store_true", help="Skip MCMC training")
    p.add_argument("--mcmc_samples", type=int, default=2000)
    p.add_argument("--mcmc_warmup", type=int, default=1000)
    p.add_argument("--mcmc_chains", type=int, default=2)
    p.add_argument("--mcmc_tree_depth", type=int, default=10)
    
    # Plotting
    p.add_argument("--skip_plots", action="store_true", help="Skip figure generation")
    p.add_argument("--porosity", type=float, default=0.45, help="Soil porosity for joint wet calibration")
    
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
    
    # Load data
    df = load_differential_data(args.csv, verbose=verbose)
    
    if args.stage == "dry":
        # =================================================================== #
        # STAGE 1: DRY SOIL
        # =================================================================== #
        if verbose:
            print("\n" + "="*60)
            print("STAGE 1: DIFFERENTIAL DRY SOIL CALIBRATION")
            print("="*60)
        
        # SVI Training
        guide, mapping, tensors, train_info, model_closure = fit_differential_stage1_dry(
            df,
            total_steps=args.steps,
            lr=args.lr,
            seed=args.seed,
            rssi_resolution_db=args.rssi_resolution_db,
            replica_M=args.replica_M,
            training_scheme=args.training_scheme,
            verbose=verbose
        )
        
        # Save posterior for Stage 2
        posterior_path = save_posterior_for_next_stage(
            out_dir / "posterior_differential_stage1_dry.pt",
            guide=guide,
            mapping=mapping,
            model_closure=model_closure,
            num_samples=args.posterior_samples,
            site_names=["alpha_dry", "sigma_rx"]
        )
        
        if verbose:
            print(f"[OK] Saved Stage 1 posterior to: {posterior_path}")
        
        # Posterior predictive check
        with torch.no_grad():
            predictive = Predictive(model_closure, guide=guide, num_samples=args.ppc_samples)
            predictions = predictive()
        
        delta_true = tensors[0].detach().cpu().numpy()
        delta_samples = predictions.get("mu_delta", predictions["delta_obs"]).detach().cpu().numpy()
        depth_diff = tensors[1].detach().cpu().numpy()
        
        # Metrics
        svi_metrics = compute_comprehensive_metrics(delta_true, delta_samples)
        
        # MCMC Training (if not skipped)
        mcmc_metrics = None
        mcmc_timing = None
        if not args.skip_mcmc:
            mcmc, mcmc_samples, mcmc_timing = fit_mcmc_alternative(
                tensors, model_closure,
                num_samples=args.mcmc_samples,
                num_warmup=args.mcmc_warmup,
                num_chains=args.mcmc_chains,
                max_tree_depth=args.mcmc_tree_depth,
                seed=args.seed,
                verbose=verbose,
                stage_name="STAGE1"
            )
            
            # MCMC predictions
            mcmc_predictive = Predictive(model_closure, posterior_samples=mcmc_samples)
            with torch.no_grad():
                mcmc_predictions = mcmc_predictive()
            
            mcmc_delta_samples = mcmc_predictions.get("mu_delta", mcmc_predictions["delta_obs"]).detach().cpu().numpy()
            mcmc_metrics = compute_comprehensive_metrics(delta_true, mcmc_delta_samples)
            
            if verbose:
                print(f"[COMPARISON] MAE - SVI: {svi_metrics['MAE']:.3f}, MCMC: {mcmc_metrics['MAE']:.3f}")
        
        # Summary
        run_summary = {
            "args": vars(args),
            "mapping": mapping,
            "train_info": train_info,
            "svi_metrics": svi_metrics,
            "mcmc_metrics": mcmc_metrics,
            "mcmc_timing": mcmc_timing,
            "stage": "differential_stage1_dry"
        }
        
        save_json(out_dir / "run_summary_stage1.json", run_summary)
        
        # Plots
        if not args.skip_plots:
            plot_training_curve(
                train_info["losses"], 
                figs_dir / "training_curve_stage1.pdf", 
                train_info.get("phase_ranges"),
                " (Stage 1 - Dry)"
            )
            
            plot_differential_predictions(
                delta_true, delta_samples, depth_diff,
                figs_dir / "predictions_stage1.pdf", 
                " (Stage 1 - Dry)"
            )
            
            # Alpha posterior
            posterior_samples = {k: v.detach().cpu() for k, v in predictions.items() 
                               if k in ["alpha_dry", "sigma_rx"]}
            plot_alpha_posterior(
                posterior_samples, "Stage 1 - Dry", 
                figs_dir / "alpha_posterior_stage1.pdf"
            )
    
    elif args.stage == "wet":
        # =================================================================== #
        # STAGE 2: WET SOIL
        # =================================================================== #
        if args.stage1_posterior is None:
            raise ValueError("Stage 2 requires --stage1_posterior path")
        
        # Load Stage 1 posterior
        stage1_payload = torch.load(args.stage1_posterior, map_location='cpu')
        
        if verbose:
            print("\n" + "="*60)
            print("STAGE 2: DIFFERENTIAL WET SOIL - MOISTURE ESTIMATION")
            print("="*60)
            print(f"[INFO] Using Stage 1 posterior from: {args.stage1_posterior}")
        
        # SVI Training
        guide, mapping, tensors, train_info, model_closure = fit_differential_stage2_wet(
            df,
            stage1_posterior=stage1_payload,
            total_steps=args.steps,
            lr=args.lr,
            seed=args.seed,
            porosity=args.porosity,
            rssi_resolution_db=args.rssi_resolution_db,
            replica_M=args.replica_M,
            training_scheme=args.training_scheme,
            verbose=verbose
        )
        
        # Save Stage 2 posterior 
        posterior_path = save_posterior_for_next_stage(
            out_dir / "posterior_differential_stage2_wet.pt",
            guide=guide,
            mapping=mapping,
            model_closure=model_closure,
            num_samples=args.posterior_samples,
            site_names=["alpha_dry", "k", "p", "p_raw", "sigma_rx", "alpha_wet_mapped"]
        )
        
        if verbose:
            print(f"[OK] Saved Stage 2 posterior to: {posterior_path}")
        
        # Posterior predictive check
        with torch.no_grad():
            predictive = Predictive(model_closure, guide=guide, num_samples=args.ppc_samples)
            predictions = predictive()
        
        delta_true = tensors[0].detach().cpu().numpy()
        delta_samples = predictions.get("mu_delta", predictions["delta_obs"]).detach().cpu().numpy()
        depth_diff = tensors[1].detach().cpu().numpy()
        vwc_obs = tensors[2].detach().cpu().numpy()
        
        # Metrics
        svi_metrics = compute_comprehensive_metrics(delta_true, delta_samples)
        
        # Posterior summaries for key parameters
        ppc = predictions

        alpha_wet_mean = None
        alpha_wet_std = None
        if 'alpha_wet_mapped' in ppc:
            alpha_wet_samples = ppc['alpha_wet_mapped']
            alpha_wet_mean = np.asarray(alpha_wet_samples.mean(dim=0).detach().cpu().numpy()).reshape(-1)
            alpha_wet_std = np.asarray(alpha_wet_samples.std(dim=0).detach().cpu().numpy()).reshape(-1)
            vwc_obs_1d = np.asarray(vwc_obs).reshape(-1)
            n = min(len(vwc_obs_1d), len(alpha_wet_mean), len(alpha_wet_std))
            alpha_wet_mean = alpha_wet_mean[:n]
            alpha_wet_std = alpha_wet_std[:n]
            if verbose:
                grouped = pd.DataFrame({
                    'vwc': vwc_obs_1d[:n],
                    'alpha_wet_mean': alpha_wet_mean,
                    'alpha_wet_std': alpha_wet_std,
                }).groupby('vwc', as_index=True).agg({'alpha_wet_mean': 'mean', 'alpha_wet_std': 'mean'})
                print("[RESULTS] Alpha_wet(VWC) grouped summary:")
                for vwc_level, row in grouped.iterrows():
                    print(f"  VWC {float(vwc_level):4.1f}%: {row['alpha_wet_mean']:.4f} ± {row['alpha_wet_std']:.4f} Np/m")

        if 'alpha_dry' in ppc and verbose:
            alpha_dry_samples = ppc['alpha_dry']
            print(f"[RESULTS] Alpha_dry: {alpha_dry_samples.mean().item():.4f} ± {alpha_dry_samples.std().item():.4f} Np/m")
        if 'k' in ppc and verbose:
            k_samples = ppc['k']
            print(f"[RESULTS] k: {k_samples.mean().item():.4f} ± {k_samples.std().item():.4f}")
        if 'p' in ppc and verbose:
            p_samples = ppc['p']
            print(f"[RESULTS] p: {p_samples.mean().item():.4f} ± {p_samples.std().item():.4f}")
        if 'sigma_rx' in ppc and verbose:
            sigma_rx_samples = ppc['sigma_rx']
            print(f"[RESULTS] Sigma_rx: {sigma_rx_samples.mean().item():.4f} ± {sigma_rx_samples.std().item():.4f} dB")
        
        # MCMC Training (if not skipped)
        mcmc_metrics = None
        mcmc_timing = None
        if not args.skip_mcmc:
            mcmc, mcmc_samples, mcmc_timing = fit_mcmc_alternative(
                tensors, model_closure,
                num_samples=args.mcmc_samples,
                num_warmup=args.mcmc_warmup,
                num_chains=args.mcmc_chains,
                max_tree_depth=args.mcmc_tree_depth,
                seed=args.seed,
                verbose=verbose,
                stage_name="STAGE2"
            )
            
            # MCMC predictions
            mcmc_predictive = Predictive(model_closure, posterior_samples=mcmc_samples)
            with torch.no_grad():
                mcmc_predictions = mcmc_predictive()
            
            mcmc_delta_samples = mcmc_predictions.get("mu_delta", mcmc_predictions["delta_obs"]).detach().cpu().numpy()
            mcmc_metrics = compute_comprehensive_metrics(delta_true, mcmc_delta_samples)
            
            if verbose:
                print(f"[COMPARISON] MAE - SVI: {svi_metrics['MAE']:.3f}, MCMC: {mcmc_metrics['MAE']:.3f}")
        
        # FIXED: Initialize summary dictionary properly
        run_summary = {
            "args": vars(args),
            "mapping": mapping,
            "train_info": train_info,
            "svi_metrics": svi_metrics,
            "mcmc_metrics": mcmc_metrics,
            "mcmc_timing": mcmc_timing,
            "stage": "differential_stage2_wet"
        }
        
        # Add alpha_wet results if available
        if alpha_wet_mean is not None:
            run_summary["alpha_wet_results"] = {
                "mean": alpha_wet_mean.tolist() if isinstance(alpha_wet_mean, np.ndarray) else float(alpha_wet_mean),
                "std": alpha_wet_std.tolist() if isinstance(alpha_wet_std, np.ndarray) else float(alpha_wet_std),
                "vwc_range": [float(vwc_obs.min()), float(vwc_obs.max())]
            }
        
        save_json(out_dir / "run_summary_stage2.json", run_summary)
        
        # Plots
        if not args.skip_plots:
            plot_training_curve(
                train_info["losses"], 
                figs_dir / "training_curve_stage2.pdf", 
                train_info.get("phase_ranges"),
                " (Stage 2 - Wet)"
            )
            
            plot_differential_predictions(
                delta_true, delta_samples, depth_diff,
                figs_dir / "predictions_stage2.pdf", 
                " (Stage 2 - Wet)"
            )
            
            # Alpha posterior (including alpha_wet)
            posterior_samples = {k: v.detach().cpu() for k, v in predictions.items()
                               if k in ["alpha_dry", "alpha_wet", "alpha_wet_mapped", "sigma_rx", "k", "p"]}
            plot_alpha_posterior(
                posterior_samples, "Stage 2 - Wet", 
                figs_dir / "alpha_posterior_stage2.pdf"
            )
            
            # Alpha_wet vs VWC scatter
            if alpha_wet_mean is not None and len(alpha_wet_mean) > 1:
                # Get unique VWC levels and indices
                vwc_values = vwc_obs / 100.0 if vwc_obs.max() > 1.0 else vwc_obs
                unique_vwc, vwc_indices = np.unique(np.round(vwc_values * 1000) / 1000, return_inverse=True)
                
                # Map alpha_wet[vwc_level] to individual measurements
                alpha_wet_per_measurement = alpha_wet_mean[vwc_indices]  # Map VWC-level to measurements
                
                # Create scatter plot
                plt.figure(figsize=(6, 4))
                plt.scatter(vwc_obs, alpha_wet_per_measurement, s=20, alpha=0.7, label='Alpha_wet estimates')
                
                # Add error bars for VWC levels
                for i, vwc_level in enumerate([4, 8, 12, 16, 20]):
                    if i < len(alpha_wet_mean):
                        mask = np.abs(vwc_obs - vwc_level) < 0.1
                        if np.any(mask):
                            vwc_x = vwc_obs[mask]
                            mean_y = np.full_like(vwc_x, alpha_wet_mean[i])
                            std_y = alpha_wet_std[i]
                            plt.errorbar(vwc_x.mean(), alpha_wet_mean[i], yerr=std_y, 
                                    fmt='ro', capsize=5, capthick=2, markersize=8)
                
                plt.xlabel('VWC [%]')
                plt.ylabel(r'$\alpha_{wet}$ [Np/m]')
                plt.title('Moisture-Induced Attenuation vs VWC')
                plt.grid(True, alpha=0.3)
                _savefig(figs_dir / "alpha_wet_vs_vwc.png")

        # **FIXED: Generate CSV file after Stage 2 training**
        if verbose:
            print(f"\n{'='*50}")
            print("GENERATING ALPHA_WET CSV FOR VWC ESTIMATOR")
            print("="*50)
        
        try:
            # Generate the CSV file that VWC estimator expects
            alpha_wet_csv_path = out_dir / "alpha_wet_vwc_estimates.csv"
            
            generate_alpha_wet_csv_from_differential(
                stage2_posterior_path=out_dir / "posterior_differential_stage2_wet.pt",
                wet_data_path=args.csv,  # Original wet differential data
                output_csv_path=alpha_wet_csv_path,
                verbose=verbose
            )
            
            # FIXED: Add the path to the summary
            run_summary["alpha_wet_csv_path"] = str(alpha_wet_csv_path)
            
            # FIXED: Re-save the updated summary
            save_json(out_dir / "run_summary_stage2.json", run_summary)
            
        except Exception as e:
            print(f"[WARNING] Failed to generate alpha_wet CSV: {e}")
            if verbose:
                import traceback
                traceback.print_exc()

    
    if verbose:
        print(f"\n[OK] {args.stage.title()} training completed!")
        print(f"[OK] Results saved to: {out_dir}")
        if not args.skip_plots:
            print(f"[OK] Figures saved to: {figs_dir}")

if __name__ == "__main__":
    main()