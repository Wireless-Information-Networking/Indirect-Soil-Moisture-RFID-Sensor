# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Stage-2 Direct Delta-Alpha Estimation (from scratch)                                                                               #
# Uses Stage-1 dry posterior as sequential priors, estimates delta_alpha directly from wet RSSI data                               #
# NO VWC modeling - just estimates moisture-induced attenuation increment per measurement                                          #
# Includes both SVI and MCMC training with comprehensive comparisons and enhanced plots                                           #
# =================================================================================================================================== #

import argparse, json, glob, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import pyro
import pyro.distributions as dist
import pyro.poutine as poutine
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.optim import ClippedAdam
from pyro.infer.autoguide import AutoNormal
import matplotlib.pyplot as plt
from pyro.infer import MCMC, NUTS
import time
from scipy.stats import norm, halfnorm, gaussian_kde, kstest

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from style import style

EPS = 1e-6
DEFAULT_RSSI_RESOLUTION_DB = 1.0
DEFAULT_PHI = 0.45

# ------------------------------------------------------- DATA IMPORT ----------------------------------------------------------- #
def load_experiment_dataframe(csv=None, data_dir=None, pattern='*.csv', recursive=False,
                              sort_files=True, include_filename_col=True, drop_unnamed=True, verbose=True):
    if csv is None and data_dir is None:
        raise ValueError('You must provide either `csv` or `data_dir`.')
    if csv is not None:
        fp = Path(csv)
        if not fp.exists(): raise FileNotFoundError(fp)
        files = [fp]
    else:
        root = Path(data_dir)
        if not root.exists(): raise FileNotFoundError(root)
        search_pattern = str(root / '**' / pattern) if recursive else str(root / pattern)
        files = [Path(p) for p in glob.glob(search_pattern, recursive=recursive)]
        if sort_files: files = sorted(files)
        if not files: raise FileNotFoundError(f'No CSVs in {root} with pattern {pattern}')
    dfs=[]
    for fp in files:
        dfi = pd.read_csv(fp)
        if drop_unnamed:
            dfi = dfi.loc[:, ~dfi.columns.astype(str).str.match(r'^Unnamed(:?\\s*\\d+)?$')]
        if include_filename_col:
            dfi = dfi.copy(); dfi['source_file'] = fp.name
        dfs.append(dfi)
    df = pd.concat(dfs, ignore_index=True, sort=False)
    if verbose:
        print(f'[INFO] Data import completed: {len(files)} file(s) -> dataframe shape {df.shape}')
    return df

# ----------------------------------------------------------- DATA HELPERS ---------------------------------------------------------- #
def _require_columns(df, cols, context=''):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f'Missing required columns {miss} ({context}). Available: {list(df.columns)}')

def _choose_vwc_column(df):
    candidates = ['vwc','VWC','vwc_frac','vwc_gt','vwc_label','VWC_frac','volumetric_water_content','soil_moisture_vwc']
    for c in candidates:
        if c in df.columns: return c
    raise ValueError(f'Wet calibration requires a VWC label column. Tried {candidates}')

def _filter_df_for_antenna(df, keep_only_ant=None, force_monostatic=False, require_tx_eq_rx=False):
    if keep_only_ant is None:
        return df.copy()
    df2 = df.copy()
    if force_monostatic or (('antenna' in df2.columns) and ('rx_ant' not in df2.columns)):
        df2 = df2[df2['antenna']==keep_only_ant]
    else:
        df2 = df2[df2['rx_ant']==keep_only_ant]
        if require_tx_eq_rx and ('tx_ant' in df2.columns):
            df2 = df2[df2['tx_ant']==keep_only_ant]
    if df2.empty: raise ValueError(f'No rows remain after filtering for antenna={keep_only_ant}.')
    return df2

def make_tensors_wet(df, tx_map=None, rx_map=None, tag_map=None, force_monostatic=False):
    _require_columns(df, ['rssi','power_dbm','lambda','distance','depth'], 'make_tensors_wet')
    vwc_col = _choose_vwc_column(df)
    y_rssi   = torch.tensor(df['rssi'].values, dtype=torch.float32)
    ptx_meas = torch.tensor(df['power_dbm'].values, dtype=torch.float32)
    lam      = torch.tensor(df['lambda'].values, dtype=torch.float32).clamp_min(EPS)
    D        = torch.tensor(df['distance'].values, dtype=torch.float32).clamp_min(EPS)
    depth    = torch.tensor(df['depth'].values, dtype=torch.float32).clamp_min(0.0)
    vwc_obs  = torch.tensor(df[vwc_col].values, dtype=torch.float32).clamp_min(0.0)
    sigma_emp = torch.tensor(df['sigma_obs_emp'].values, dtype=torch.float32).clamp_min(1e-4) if 'sigma_obs_emp' in df.columns else None
    
    monostatic = force_monostatic or (('antenna' in df.columns) and ('tx_ant' not in df.columns) and ('rx_ant' not in df.columns))
    if monostatic:
        _require_columns(df,['antenna'],'mono antenna indexing')
        if tx_map is None:
            ant_cat = pd.Categorical(df['antenna']); ant_idx = torch.tensor(ant_cat.codes, dtype=torch.long)
            A = len(ant_cat.categories); tx_map = {c:i for i,c in enumerate(ant_cat.categories)}
        else:
            ant_idx = torch.tensor([tx_map[a] for a in df['antenna']], dtype=torch.long); A = len(set(tx_map.values()))
        tx_idx, rx_idx = ant_idx, ant_idx; TXA=RXA=A; tx_map_out=rx_map_out=tx_map
    else:
        _require_columns(df,['tx_ant','rx_ant'],'bi antenna indexing')
        if tx_map is None:
            tx_cat = pd.Categorical(df['tx_ant']); tx_idx = torch.tensor(tx_cat.codes,dtype=torch.long)
            TXA=len(tx_cat.categories); tx_map_out={c:i for i,c in enumerate(tx_cat.categories)}
        else:
            tx_idx=torch.tensor([tx_map[a] for a in df['tx_ant']],dtype=torch.long); TXA=len(set(tx_map.values())); tx_map_out=tx_map
        if rx_map is None:
            rx_cat = pd.Categorical(df['rx_ant']); rx_idx = torch.tensor(rx_cat.codes,dtype=torch.long)
            RXA=len(rx_cat.categories); rx_map_out={c:i for i,c in enumerate(rx_cat.categories)}
        else:
            rx_idx=torch.tensor([rx_map[a] for a in df['rx_ant']],dtype=torch.long); RXA=len(set(rx_map.values())); rx_map_out=rx_map
    
    tag_key = 'EPC' if 'EPC' in df.columns else 'tag_name'
    _require_columns(df,[tag_key],'tag indexing')
    if tag_map is None:
        tg_cat = pd.Categorical(df[tag_key]); tag_idx = torch.tensor(tg_cat.codes,dtype=torch.long)
        T=len(tg_cat.categories); tag_map_out={c:i for i,c in enumerate(tg_cat.categories)}
    else:
        tag_idx=torch.tensor([tag_map[t] for t in df[tag_key]],dtype=torch.long); T=len(set(tag_map.values())); tag_map_out=tag_map
    
    meta = dict(monostatic=monostatic, TXA=TXA, RXA=RXA, T=T, tx_map=tx_map_out, rx_map=rx_map_out, tag_map=tag_map_out, tag_key=tag_key, vwc_col=vwc_col)
    return y_rssi, ptx_meas, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta

# ------------------------------------------------------------- STAGE-1 POSTERIOR IO ------------------------------------------------ #
def _extract_site_stats(payload, site):
    if 'posterior' not in payload or site not in payload['posterior']:
        return None
    d = payload['posterior'][site]
    mean = d['mean'] if isinstance(d['mean'], torch.Tensor) else torch.tensor(d['mean'], dtype=torch.float32)
    sd   = d['sd']   if isinstance(d['sd'], torch.Tensor) else torch.tensor(d['sd'], dtype=torch.float32)
    return mean.detach().cpu().float(), sd.detach().cpu().float().clamp_min(1e-6)

def load_stage1_posterior(path, verbose=True):
    p = Path(path)
    if not p.exists(): raise FileNotFoundError(p)
    payload = torch.load(p, map_location='cpu')
    if verbose: print(f'[INFO] Loaded Stage-1 posterior: {p}')
    return payload

# ------------------------------------------------------- STAGE-1 PRIOR INFLATION ---------------------------------------------------- #
def _inflate_stage1_priors(stage1_payload: dict, prior_inflation: float) -> dict:
    """
    Return a (shallow) copy of stage1_payload with every posterior SD multiplied
    by prior_inflation.  Means are untouched.  prior_inflation=1.0 is a no-op
    and returns the original dict directly (no copy).
    """
    if prior_inflation == 1.0:
        return stage1_payload
    import copy
    inflated = copy.copy(stage1_payload)
    if "posterior" in inflated:
        inflated["posterior"] = {}
        for site, data in stage1_payload["posterior"].items():
            if isinstance(data, dict) and "sd" in data:
                entry = dict(data)
                sd = entry["sd"]
                entry["sd"] = (sd * prior_inflation
                               if torch.is_tensor(sd)
                               else torch.tensor(sd, dtype=torch.float32) * prior_inflation)
                inflated["posterior"][site] = entry
            else:
                inflated["posterior"][site] = data
    return inflated

# ------------------------------------------------------- SEQUENTIAL-PRIOR HELPERS -------------------------------------------------- #
def _sample_seq_normal(name, loc_fallback, sd_fallback, stage1, prior_inflation=1.0):
    st = _extract_site_stats(stage1, name)
    if st is None: loc, sd = loc_fallback, sd_fallback
    else: loc, sd = st
    return pyro.sample(name, dist.Normal(loc, (sd * prior_inflation).clamp_min(1e-6)))

def _sample_seq_halfnormal(name, scale_fallback, stage1, prior_inflation=1.0):
    st = _extract_site_stats(stage1, name)
    if st is None:
        sc = scale_fallback
    else:
        mean, sd = st
        sc = torch.maximum(mean.abs(), sd).clamp_min(1e-6)
    return pyro.sample(name, dist.HalfNormal(sc * prior_inflation))

def _expand_stats_or_fallback(site, n, loc_fb, sd_fb, stage1, prior_inflation=1.0):
    st = _extract_site_stats(stage1, site)
    if st is None:
        return torch.full((n,), float(loc_fb)), torch.full((n,), float(sd_fb))
    loc, sd = st
    loc = loc.reshape(-1) if loc.ndim>0 else loc.reshape(1)
    sd  = sd.reshape(-1) if sd.ndim>0 else sd.reshape(1)
    loc_out = torch.full((n,), float(loc_fb)); sd_out = torch.full((n,), float(sd_fb))
    m = min(n, loc.numel())
    loc_out[:m]=loc[:m]; sd_out[:m]=sd[:m]
    return loc_out, (sd_out * prior_inflation).clamp_min(1e-6)

# ---------------------------------------------------------- DIRECT DELTA-ALPHA MODEL ----------------------------------------------- #
def mu_wet_predictor_direct(ptx_dbm, gtx_db, cl_db, rcs_db, D, lam, beta, lpol, total_alpha, depth):
    """
    Predict RSSI using total attenuation (alpha_dry + delta_alpha).
    """
    loss_dist = 40.0 * beta * torch.log10(D.clamp_min(EPS))
    loss_freq = 40.0 * torch.log10((4.0 * torch.pi) / lam.clamp_min(EPS))
    loss_soil = 17.372 * total_alpha * depth
    return ptx_dbm + 2.0*gtx_db - 2.0*cl_db + rcs_db - (loss_dist + loss_freq) - lpol - loss_soil

def model_stage2_direct_delta_alpha(y_rssi, ptx_meas, lam, D, depth, vwc_obs, sigma_emp,
                                   tx_idx, TXA, rx_idx, RXA, tag_idx, T, *, stage1_payload, 
                                   tie_rx_to_tx=True, learn_rssi_offset=False, 
                                   rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1):
    """
    Stage 2: Direct estimation of delta_alpha from wet soil RSSI measurements.
    FIXED: Properly handles VWC-to-index mapping.
    """
    N = len(ptx_meas) if y_rssi is None else len(y_rssi)
    
    # [Keep all your existing parameter sampling code - beta, lpol, alpha_dry, equipment params, etc.]
    # Sample all the same parameters from Stage 1 (using sequential priors)
    beta = _sample_seq_normal('beta', torch.tensor(1.0), torch.tensor(1.0), stage1_payload)
    lpol = _sample_seq_normal('L_pol', torch.tensor(6.0), torch.tensor(0.5), stage1_payload)
    alpha_dry = _sample_seq_halfnormal('alpha_dry', torch.tensor(0.2), stage1_payload)
    
    # Equipment parameters (same as Stage 1)
    mu_gtx = _sample_seq_normal('mu_GTX', torch.tensor(6.0), torch.tensor(2.0), stage1_payload)
    sigma_gtx = _sample_seq_halfnormal('sigma_GTX', torch.tensor(2.0), stage1_payload)
    mu_cl = _sample_seq_normal('mu_CL', torch.tensor(3.0), torch.tensor(2.5), stage1_payload)
    sigma_cl = _sample_seq_halfnormal('sigma_CL', torch.tensor(2.5), stage1_payload)
    mu_rcs = _sample_seq_normal('mu_RCS', torch.tensor(-1.0), torch.tensor(5.0), stage1_payload)
    sigma_rcs = _sample_seq_halfnormal('sigma_RCS', torch.tensor(5.0), stage1_payload)
    
    # Sample equipment parameters
    rcs_loc, rcs_sd = _expand_stats_or_fallback('RCS_tag', T, -1.0, 5.0, stage1_payload)
    gtx_loc, gtx_sd = _expand_stats_or_fallback('G_TX', TXA, 6.0, 2.0, stage1_payload)
    ctx_loc, ctx_sd = _expand_stats_or_fallback('C_TX', TXA, 3.0, 2.5, stage1_payload)
    
    with pyro.plate('tag_plate', T):
        rcs_tag = pyro.sample('RCS_tag', dist.Normal(rcs_loc, rcs_sd.clamp_min(1e-6)))
        
    with pyro.plate('tx_ant_plate', TXA):
        gtx_db = pyro.sample('G_TX', dist.Normal(gtx_loc, gtx_sd.clamp_min(1e-6)))
        cl_db = pyro.sample('C_TX', dist.Normal(ctx_loc, ctx_sd.clamp_min(1e-6)))
    
    # RX antenna handling
    if tie_rx_to_tx:
        grx_db = gtx_db
        crx_db = cl_db
    else:
        grx_loc, grx_sd = _expand_stats_or_fallback('G_RX', RXA, 6.0, 2.0, stage1_payload)
        crx_loc, crx_sd = _expand_stats_or_fallback('C_RX', RXA, 3.0, 2.5, stage1_payload)
        with pyro.plate('rx_ant_plate', RXA):
            grx_db = pyro.sample('G_RX', dist.Normal(grx_loc, grx_sd.clamp_min(1e-6)))
            crx_db = pyro.sample('C_RX', dist.Normal(crx_loc, crx_sd.clamp_min(1e-6)))

    # Noise model
    sigma0_default = torch.tensor(float(rssi_resolution_db)/np.sqrt(12.0*max(int(replica_M),1)))
    sigma_rx = _sample_seq_halfnormal('sigma_rx', sigma0_default, stage1_payload)

    # RSSI offset calibration
    if learn_rssi_offset:
        offset_rx = pyro.sample('offset_rx', dist.Normal(torch.zeros(RXA), torch.ones(RXA)))
    else:
        offset_rx = torch.zeros(RXA)

    # **FIXED VWC GROUPING** - This is the key change
    vwc_values = vwc_obs / 100.0 if vwc_obs.max() > 1.0 else vwc_obs
    
    # Find unique VWC levels with proper tolerance
    unique_vwc, vwc_indices = torch.unique(torch.round(vwc_values * 1000) / 1000, 
                                          return_inverse=True)
    n_vwc_levels = len(unique_vwc)
    
    #if y_rssi is not None:  # Training mode
    #    print(f"[MODEL] Sampling {n_vwc_levels} VWC-level delta_alpha parameters for {N} measurements")
    #    print(f"[MODEL] VWC levels: {unique_vwc.tolist()}")
    
    # **CORE FIX: Sample one delta_alpha per VWC level**
    with pyro.plate('vwc_levels_plate', n_vwc_levels):
        # VWC-informed prior
        vwc_normalized = unique_vwc / (unique_vwc.max() + 1e-6)
        delta_alpha_scale = 0.05 + 0.15 * vwc_normalized  # 0.05 to 0.20 range
        
        delta_alpha_per_vwc = pyro.sample('delta_alpha_per_vwc', 
                                         dist.HalfNormal(delta_alpha_scale))
    
    # Map VWC-level parameters to individual measurements
    delta_alpha_per_obs = delta_alpha_per_vwc[vwc_indices]
    
    # Store deterministic quantities for analysis
    if y_rssi is not None:
        pyro.deterministic("delta_alpha_direct", delta_alpha_per_obs)
        pyro.deterministic("unique_vwc", unique_vwc)
        pyro.deterministic("vwc_indices", vwc_indices.float())
    
    # **Rest of the physics model stays the same**
    with pyro.plate('data_plate', N):
        total_alpha = alpha_dry + delta_alpha_per_obs
        
        mu_pred = mu_wet_predictor_direct(
            ptx_meas, gtx_db[tx_idx], (cl_db[tx_idx] + crx_db[rx_idx])/2, 
            rcs_tag[tag_idx], D, lam, beta, lpol, total_alpha, depth
        ) + offset_rx[rx_idx]
        
        if sigma_emp is not None:
            sigma_obs = torch.sqrt(sigma_rx**2 + sigma_emp**2)
        else:
            sigma_obs = sigma_rx.expand(N)
        
        if y_rssi is not None:
            pyro.sample("obs", dist.Normal(mu_pred, sigma_obs.clamp_min(1e-4)), obs=y_rssi)
        else:
            return pyro.sample("obs", dist.Normal(mu_pred, sigma_obs.clamp_min(1e-4)))

# ------------------------------------------------------------ TRAINING CORE -------------------------------------------------------- #
def _build_stage2_model_closure_direct(tensors, *, stage1_payload, tie_rx_to_tx=True, 
                                      learn_rssi_offset=False, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, 
                                      replica_M=1):
    """Build model closure for direct delta_alpha estimation."""
    (y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T) = tensors
    def _model():
        return model_stage2_direct_delta_alpha(
            y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T,
            stage1_payload=stage1_payload, tie_rx_to_tx=tie_rx_to_tx,
            learn_rssi_offset=learn_rssi_offset, rssi_resolution_db=rssi_resolution_db,
            replica_M=replica_M
        )
    return _model

def _build_stage2_model_closure_unconditioned_direct(tensors, *, stage1_payload, tie_rx_to_tx=True, 
                                                    learn_rssi_offset=False, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, 
                                                    replica_M=1):
    """Build unconditioned model closure for direct delta_alpha estimation."""
    (y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T) = tensors
    
    def _unconditioned_model():
        return model_stage2_direct_delta_alpha(
            y_rssi=None,  # KEY: No conditioning on observed RSSI
            ptx_meas=ptx, lam=lam, D=D, depth=depth, vwc_obs=vwc_obs, sigma_emp=sigma_emp, 
            tx_idx=tx_idx, TXA=TXA, rx_idx=rx_idx, RXA=RXA, tag_idx=tag_idx, T=T,
            stage1_payload=stage1_payload, tie_rx_to_tx=tie_rx_to_tx,
            learn_rssi_offset=learn_rssi_offset, rssi_resolution_db=rssi_resolution_db,
            replica_M=replica_M
        )
    return _unconditioned_model

# ---------------------------------------- HELD-OUT MODEL (LOVO) ---------------------------------------- #
def model_stage2_direct_delta_alpha_held_out(
        y_rssi, ptx_meas, lam, D, depth, sigma_emp,
        tx_idx, TXA, rx_idx, RXA, tag_idx, T, *,
        stage1_payload,
        tie_rx_to_tx=True,
        learn_rssi_offset=False,
        rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB,
        replica_M=1,
        held_out_prior_scale=0.20):
    """LOVO held-out model: single pooled delta_alpha_held_out, no VWC label or plate."""
    N = len(ptx_meas) if y_rssi is None else len(y_rssi)
    beta      = _sample_seq_normal('beta',    torch.tensor(1.0), torch.tensor(1.0), stage1_payload)
    lpol      = _sample_seq_normal('L_pol',   torch.tensor(6.0), torch.tensor(0.5), stage1_payload)
    alpha_dry = _sample_seq_halfnormal('alpha_dry', torch.tensor(0.2), stage1_payload)
    _sample_seq_normal('mu_GTX',   torch.tensor(6.0),  torch.tensor(2.0), stage1_payload)
    _sample_seq_halfnormal('sigma_GTX', torch.tensor(2.0), stage1_payload)
    _sample_seq_normal('mu_CL',    torch.tensor(3.0),  torch.tensor(2.5), stage1_payload)
    _sample_seq_halfnormal('sigma_CL',  torch.tensor(2.5), stage1_payload)
    _sample_seq_normal('mu_RCS',   torch.tensor(-1.0), torch.tensor(5.0), stage1_payload)
    _sample_seq_halfnormal('sigma_RCS', torch.tensor(5.0), stage1_payload)
    rcs_loc, rcs_sd = _expand_stats_or_fallback('RCS_tag', T, -1.0, 5.0, stage1_payload)
    gtx_loc, gtx_sd = _expand_stats_or_fallback('G_TX',    TXA, 6.0, 2.0, stage1_payload)
    ctx_loc, ctx_sd = _expand_stats_or_fallback('C_TX',    TXA, 3.0, 2.5, stage1_payload)
    with pyro.plate('tag_plate', T):
        rcs_tag = pyro.sample('RCS_tag', dist.Normal(rcs_loc, rcs_sd.clamp_min(1e-6)))
    with pyro.plate('tx_ant_plate', TXA):
        gtx_db = pyro.sample('G_TX', dist.Normal(gtx_loc, gtx_sd.clamp_min(1e-6)))
        cl_db  = pyro.sample('C_TX', dist.Normal(ctx_loc, ctx_sd.clamp_min(1e-6)))
    if tie_rx_to_tx:
        crx_db = cl_db
    else:
        grx_loc, grx_sd = _expand_stats_or_fallback('G_RX', RXA, 6.0, 2.0, stage1_payload)
        crx_loc, crx_sd = _expand_stats_or_fallback('C_RX', RXA, 3.0, 2.5, stage1_payload)
        with pyro.plate('rx_ant_plate', RXA):
            pyro.sample('G_RX', dist.Normal(grx_loc, grx_sd.clamp_min(1e-6)))
            crx_db = pyro.sample('C_RX', dist.Normal(crx_loc, crx_sd.clamp_min(1e-6)))
    sigma0 = torch.tensor(float(rssi_resolution_db) / np.sqrt(12.0 * max(int(replica_M), 1)))
    sigma_rx = _sample_seq_halfnormal('sigma_rx', sigma0, stage1_payload)
    if learn_rssi_offset:
        offset_rx = pyro.sample('offset_rx', dist.Normal(torch.zeros(RXA), torch.ones(RXA)))
    else:
        offset_rx = torch.zeros(RXA)
    # Single pooled delta_alpha — fixed HalfNormal(0.20), no VWC label
    delta_alpha_held_out = pyro.sample(
        'delta_alpha_held_out',
        dist.HalfNormal(torch.tensor(float(held_out_prior_scale)))
    )
    with pyro.plate('data_plate', N):
        total_alpha = alpha_dry + delta_alpha_held_out
        mu_pred = mu_wet_predictor_direct(
            ptx_meas, gtx_db[tx_idx], (cl_db[tx_idx] + crx_db[rx_idx]) / 2,
            rcs_tag[tag_idx], D, lam, beta, lpol, total_alpha, depth
        ) + offset_rx[rx_idx]
        if sigma_emp is not None:
            sigma_obs = torch.sqrt(sigma_rx ** 2 + sigma_emp ** 2)
        else:
            sigma_obs = sigma_rx.expand(N)
        if y_rssi is not None:
            pyro.sample('obs', dist.Normal(mu_pred, sigma_obs.clamp_min(1e-4)), obs=y_rssi)
        else:
            return pyro.sample('obs', dist.Normal(mu_pred, sigma_obs.clamp_min(1e-4)))


def _build_held_out_model_closure(tensors, *, stage1_payload, tie_rx_to_tx=True,
                                   learn_rssi_offset=False,
                                   rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB,
                                   replica_M=1, held_out_prior_scale=0.20):
    y, ptx, lam, D, depth, _vwc, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T = tensors
    def _model():
        return model_stage2_direct_delta_alpha_held_out(
            y, ptx, lam, D, depth, sigma_emp,
            tx_idx, TXA, rx_idx, RXA, tag_idx, T,
            stage1_payload=stage1_payload,
            tie_rx_to_tx=tie_rx_to_tx,
            learn_rssi_offset=learn_rssi_offset,
            rssi_resolution_db=rssi_resolution_db,
            replica_M=replica_M,
            held_out_prior_scale=held_out_prior_scale,
        )
    return _model


def fit_stage2_held_out(df_held_out, mapping, *, stage1_payload, total_steps=6000, lr=5e-3,
                         seed=0, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB,
                         replica_M=1, verbose=True, held_out_prior_scale=0.20,
                         svi_guide='mean_field'):
    """SVI inference on a held-out VWC level using the label-free pooled model."""
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    df_use = _filter_df_for_antenna(df_held_out,
                                    mapping.get('keep_only_ant'),
                                    mapping.get('force_monostatic', False),
                                    mapping.get('require_tx_eq_rx', False))
    y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = \
        make_tensors_wet(df_use, mapping['tx'], mapping['rx'], mapping['tag'],
                         mapping.get('force_monostatic', False))
    tensors = (y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)
    model_closure = _build_held_out_model_closure(
        tensors, stage1_payload=stage1_payload,
        tie_rx_to_tx=mapping.get('tie_rx_to_tx', True),
        rssi_resolution_db=rssi_resolution_db,
        replica_M=replica_M,
        held_out_prior_scale=held_out_prior_scale,
    )
    if svi_guide == 'full_rank':
        from pyro.infer.autoguide import AutoMultivariateNormal
        guide = AutoMultivariateNormal(model_closure)
    else:
        guide = AutoNormal(model_closure)
    schedule = default_training_scheme(total_steps)
    lr_mults = [2.0, 1.0, 0.4]
    losses = []
    for ph, lrm in zip(schedule, lr_mults):
        lph = _run_svi_phase(model_closure, guide, steps=ph['steps'], lr=lr * lrm,
                             verbose=verbose, phase_name=f"held_out_{ph['name']}")
        losses.extend(lph)
    return guide, model_closure, tensors, losses

def _run_svi_phase(model_closure, guide, *, steps, lr, clip_norm=5.0, verbose=True, phase_name='phase'):
    svi = SVI(model_closure, guide, ClippedAdam({'lr':lr,'clip_norm':clip_norm}), Trace_ELBO())
    losses=[]
    for step in range(int(steps)):
        loss = svi.step(); losses.append(float(loss))
        if verbose and ((step % 250)==0 or step==steps-1):
            w=min(100,len(losses)); print(f'[{phase_name}] step {step+1:>5d}/{steps:<5d} | ELBO: {loss:>12.3f} | Avg(100): {np.mean(losses[-w:]):>12.3f}')
    return losses

def default_training_scheme(total_steps=6000):
    total_steps=int(total_steps); s1=max(500,int(0.25*total_steps)); s2=max(1000,int(0.50*total_steps)); s3=max(500,total_steps-s1-s2); s3 += total_steps-(s1+s2+s3)
    return [{'name':'warmup','steps':s1,'lr':1e-2},{'name':'main_fit','steps':s2,'lr':5e-3},{'name':'fine_tune','steps':s3,'lr':2e-3}]

def fit_stage2_direct_delta_alpha(df, *, stage1_payload, total_steps=6000, lr=5e-3, seed=0,
                                 tie_rx_to_tx=True, learn_rssi_offset=False, force_monostatic=False,
                                 keep_only_ant=None, require_tx_eq_rx=False, clear_params=True,
                                 rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1,
                                 training_scheme='three_phase', svi_guide='mean_field',
                                 prior_inflation=1.0, verbose=True):
    """Fit Stage 2 model with direct delta_alpha estimation."""
    
    # Start timing
    start_time = time.time()

    if clear_params:
        pyro.set_rng_seed(seed); pyro.clear_param_store()
    
    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)
    s1map = stage1_payload.get('mapping', {})
    tx_map, rx_map, tag_map = s1map.get('tx'), s1map.get('rx'), s1map.get('tag')
    y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta = make_tensors_wet(df_use, tx_map, rx_map, tag_map, force_monostatic)
    tensors = (y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)

    # Apply prior inflation (multiplies Stage-1 posterior SDs; means unchanged)
    stage1_inflated = _inflate_stage1_priors(stage1_payload, prior_inflation)

    # Use direct delta_alpha model
    model_closure = _build_stage2_model_closure_direct(
        tensors, stage1_payload=stage1_inflated, tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=learn_rssi_offset, rssi_resolution_db=rssi_resolution_db,
        replica_M=replica_M
    )

    if svi_guide == 'full_rank':
        from pyro.infer.autoguide import AutoMultivariateNormal
        guide = AutoMultivariateNormal(model_closure)
    else:
        guide = AutoNormal(model_closure)
    optimizer = ClippedAdam({'lr': lr, 'clip_norm': 5.0, 'weight_decay': 1e-4})
    if training_scheme=='single': 
        schedule=[{'name':'single','steps':int(total_steps),'lr':float(lr)}]
    else:
        sch = default_training_scheme(total_steps)
        schedule=[{'name':'warmup','steps':sch[0]['steps'],'lr':2.0*lr},
                 {'name':'main_fit','steps':sch[1]['steps'],'lr':lr},
                 {'name':'fine_tune','steps':sch[2]['steps'],'lr':0.4*lr}]

    # Training start time
    training_start = time.time()

    all_losses=[]; phase_ranges=[]; g0=0
    for ph in schedule:
        if verbose:
            print('\n'+'-'*120); print(f"Starting phase: {ph['name']} | steps={ph['steps']} | lr={ph['lr']}"); print('-'*120)
        lph = _run_svi_phase(model_closure, guide, steps=ph['steps'], lr=ph['lr'], verbose=verbose, phase_name=ph['name'])
        all_losses.extend(lph); phase_ranges.append({'name':ph['name'],'start_step':g0+1,'end_step':g0+len(lph),'lr':ph['lr'],'steps':ph['steps']}); g0 += len(lph)
    
    # End timing
    end_time = time.time()
    training_time = end_time - training_start
    total_time = end_time - start_time

    mapping = dict(tx=meta['tx_map'], rx=meta['rx_map'], tag=meta['tag_map'], tag_key=meta['tag_key'], vwc_col=meta['vwc_col'],
                   TXA=meta['TXA'], RXA=meta['RXA'], T=meta['T'], monostatic=meta['monostatic'], keep_only_ant=keep_only_ant,
                   require_tx_eq_rx=require_tx_eq_rx, force_monostatic=force_monostatic, rssi_resolution_db=float(rssi_resolution_db),
                   replica_M=int(replica_M), model='stage2_direct_delta_alpha_estimation',
                   learn_rssi_offset=bool(learn_rssi_offset), tie_rx_to_tx=bool(tie_rx_to_tx),
                   training_scheme=training_scheme, svi_guide=svi_guide,
                   prior_inflation=float(prior_inflation))
    
    train_info = dict(losses=all_losses, schedule=schedule, phase_ranges=phase_ranges, total_steps=len(all_losses), 
                     final_loss=(all_losses[-1] if all_losses else None),
                     timing={
                         "total_time": total_time,
                         "training_time": training_time,
                         "setup_time": training_start - start_time,
                         "samples_per_second": len(all_losses) / training_time if training_time > 0 else 0
                     })
    return guide, mapping, tensors, train_info

# ------------------------------ MCMC TRAINING ------------------------------ #
def fit_mcmc_alternative(df: pd.DataFrame, model_stage, tensors, model_closure, *,
                        num_samples=2000, num_warmup=1000, num_chains=4,
                        max_tree_depth=10, seed=0, verbose=True, stage_name="stage2"):
    """
    Sequential multi-chain MCMC via mcmc_utils.run_mcmc_sequential.
    Returns (pooled_samples, timing_info) — NOT an mcmc object.
    """
    from mcmc_utils import run_mcmc_sequential, compute_chain_diagnostics, pool_samples

    t0 = time.time()
    stacked, chain_meta = run_mcmc_sequential(
        model_closure,
        num_chains=num_chains,
        num_samples=num_samples,
        num_warmup=num_warmup,
        max_tree_depth=max_tree_depth,
        base_seed=seed,
        verbose=verbose,
        stage_name=stage_name,
    )
    diagnostics = compute_chain_diagnostics(stacked, chain_meta)
    pooled      = pool_samples(stacked)

    timing_info = {
        "total_time":        time.time() - t0,
        "num_samples":       num_samples,
        "num_chains":        num_chains,
        "num_warmup":        num_warmup,
        "effective_samples": num_samples * num_chains,
        "chain_meta":        chain_meta,
        "mcmc_diagnostics":  diagnostics,
    }
    if verbose:
        print(
            f"[MCMC-{stage_name.upper()}] All chains done  "
            f"total={timing_info['total_time']:.1f}s  "
            f"pooled_samples={num_samples * num_chains}"
        )
    return pooled, timing_info

def mcmc_posterior_predictive_fixed(mcmc_or_samples, tensors, stage1_payload, *,
                                   tie_rx_to_tx=True, learn_rssi_offset=False,
                                   rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1,
                                   ns_subsample=500, stage="stage2"):
    """
    Fixed MCMC posterior predictive that actually uses your physical model.
    Accepts either a Pyro MCMC object or a pooled samples dict.
    """
    samples = mcmc_or_samples if isinstance(mcmc_or_samples, dict) else mcmc_or_samples.get_samples()
    
    # Subsample posterior samples
    total_samples = len(list(samples.values())[0])
    if total_samples > ns_subsample:
        indices = torch.randperm(total_samples)[:ns_subsample]
        samples = {k: v[indices] for k, v in samples.items()}

    # Extract delta_alpha from MCMC samples directly
    delta_alpha_samples = None
    for key in ['delta_alpha_per_vwc', 'delta_alpha_direct', 'delta_alpha']:
        if key in samples:
            delta_alpha_raw = samples[key]
            print(f"[DEBUG] Found delta_alpha in MCMC samples: {key} shape={delta_alpha_raw.shape}")
            
            # Map VWC-level parameters to individual measurements
            y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T = tensors
            vwc_values = vwc_obs / 100.0 if vwc_obs.max() > 1.0 else vwc_obs
            unique_vwc, vwc_indices = torch.unique(torch.round(vwc_values * 1000) / 1000, return_inverse=True)
            
            # Expand to per-measurement
            delta_alpha_samples = delta_alpha_raw[:, vwc_indices]  # [n_samples, n_measurements]
            break
    
    # Create unconditioned model for prediction
    unconditioned_model = _build_stage2_model_closure_unconditioned_direct(
        tensors, stage1_payload=stage1_payload, tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=learn_rssi_offset, rssi_resolution_db=rssi_resolution_db,
        replica_M=replica_M
    )
    
    # Run predictive with unconditioned model
    predictive = Predictive(unconditioned_model, posterior_samples=samples, num_samples=None)
    
    with torch.no_grad():
        predictions = predictive()

    # FIX: Ensure delta_alpha_direct exists in predictions
    if 'delta_alpha_direct' not in predictions and 'delta_alpha' in predictions:
        predictions['delta_alpha_direct'] = predictions['delta_alpha']
    
# FIX: The key issue - MCMC uses 'y_rssi' as the observation site name, not 'y'
    if 'y_rssi' in predictions and 'y' not in predictions:
        predictions['y'] = predictions['y_rssi']
    elif 'rssi_pred' in predictions and 'y' not in predictions:
        predictions['y'] = predictions['rssi_pred']
    elif 'obs' in predictions and 'y' not in predictions:
        predictions['y'] = predictions['obs']
    
    # Ensure we have the prediction samples under 'y' key
    if 'y' not in predictions:
        # Last resort: look for any tensor with the right shape
        y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T = tensors
        target_shape = y.shape
        
        for key, value in predictions.items():
            if torch.is_tensor(value) and value.shape[-len(target_shape):] == target_shape:
                predictions['y'] = value
                print(f"[MCMC FIX] Using '{key}' as prediction samples")
                break
        
        if 'y' not in predictions:
            raise KeyError(f"Could not find prediction samples in MCMC output. Available keys: {list(predictions.keys())}")
    
    # Include delta_alpha in predictions
    if delta_alpha_samples is not None:
        predictions['delta_alpha_direct'] = delta_alpha_samples
        predictions['delta_alpha_per_vwc'] = samples.get('delta_alpha_per_vwc', delta_alpha_samples)
    
    return predictions, samples

# ------------------------------ COMPREHENSIVE METRICS ------------------------------ #
def compute_comprehensive_metrics(y_true, y_samples, y_mean=None, confidence_levels=[0.5, 0.8, 0.9, 0.95]):
    """
    Compute comprehensive performance and uncertainty metrics.
    """
    y_true = y_true.detach().cpu().numpy() if torch.is_tensor(y_true) else np.array(y_true)
    y_samples = y_samples.detach().cpu().numpy() if torch.is_tensor(y_samples) else np.array(y_samples)
    
    if y_mean is None:
        y_mean = np.mean(y_samples, axis=0)
    else:
        y_mean = y_mean.detach().cpu().numpy() if torch.is_tensor(y_mean) else np.array(y_mean)
    
    # Basic metrics
    residuals = y_true - y_mean
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    
    # R-squared
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1 - (ss_res / ss_tot)
    
    # Standard deviation of predictions
    y_std = np.std(y_samples, axis=0)
    mean_prediction_std = np.mean(y_std)
    
    # Prediction Interval Coverage Probability (PICP) for multiple confidence levels
    picp_metrics = {}
    interval_widths = {}
    
    for conf_level in confidence_levels:
        alpha = 1 - conf_level
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        
        y_lower = np.quantile(y_samples, lower_q, axis=0)
        y_upper = np.quantile(y_samples, upper_q, axis=0)
        
        # Coverage
        coverage = np.mean((y_true >= y_lower) & (y_true <= y_upper))
        picp_metrics[f'PICP_{int(conf_level*100)}'] = coverage
        
        # Average interval width
        width = np.mean(y_upper - y_lower)
        interval_widths[f'Width_{int(conf_level*100)}'] = width
    
    # Negative Log Predictive Density (NLPD)
    nlpd_values = []
    for i in range(len(y_true)):
        pred_mean = y_mean[i]
        pred_std = y_std[i]
        if pred_std > 1e-8:  # Avoid numerical issues
            log_prob = norm.logpdf(y_true[i], pred_mean, pred_std)
            nlpd_values.append(-log_prob)
        else:
            nlpd_values.append(np.inf)
    
    nlpd = np.mean(nlpd_values) if not np.any(np.isinf(nlpd_values)) else np.inf
    
    # Calibration metrics - PIT values
    pit_values = []
    for i in range(len(y_true)):
        pit_val = np.mean(y_samples[:, i] <= y_true[i])
        pit_values.append(pit_val)
    pit_values = np.array(pit_values)
    
    # Kolmogorov-Smirnov test against uniform distribution
    ks_stat, ks_pvalue = kstest(pit_values, 'uniform')
    
    # Compile all metrics
    metrics = {
        # Point prediction metrics
        'MAE': float(mae),
        'RMSE': float(rmse),
        'R2': float(r2),
        
        # Uncertainty metrics
        'Mean_Prediction_Std': float(mean_prediction_std),
        'NLPD': float(nlpd),
        
        # Calibration metrics
        'KS_statistic': float(ks_stat),
        'KS_pvalue': float(ks_pvalue),
        
        # Coverage metrics
        **picp_metrics,
        
        # Interval width metrics  
        **interval_widths,
        
        # Additional info
        'n_samples': int(len(y_true)),
        'n_posterior_samples': int(y_samples.shape[0])
    }
    
    return metrics

def compare_training_methods(svi_metrics, mcmc_metrics, svi_timing, mcmc_timing):
    """
    Compare SVI vs MCMC training methods.
    """
    comparison = {
        'performance_comparison': {},
        'timing_comparison': {},
        'uncertainty_comparison': {}
    }
    
    # Performance comparison
    perf_metrics = ['MAE', 'RMSE', 'R2', 'NLPD']
    for metric in perf_metrics:
        if metric in svi_metrics and metric in mcmc_metrics:
            svi_val = svi_metrics[metric]
            mcmc_val = mcmc_metrics[metric]
            
            if metric == 'R2':  # Higher is better
                improvement = ((mcmc_val - svi_val) / abs(svi_val)) * 100
            else:  # Lower is better (MAE, RMSE, NLPD)
                improvement = ((svi_val - mcmc_val) / abs(svi_val)) * 100
                
            comparison['performance_comparison'][metric] = {
                'SVI': float(svi_val),
                'MCMC': float(mcmc_val), 
                'MCMC_improvement_pct': float(improvement)
            }
    
    # Coverage comparison
    coverage_metrics = [k for k in svi_metrics.keys() if k.startswith('PICP_')]
    for metric in coverage_metrics:
        if metric in svi_metrics and metric in mcmc_metrics:
            target = float(metric.split('_')[1]) / 100  # Target coverage
            svi_coverage = svi_metrics[metric]
            mcmc_coverage = mcmc_metrics[metric]
            
            comparison['uncertainty_comparison'][metric] = {
                'Target': float(target),
                'SVI': float(svi_coverage),
                'MCMC': float(mcmc_coverage),
                'SVI_calibration_error': float(abs(svi_coverage - target)),
                'MCMC_calibration_error': float(abs(mcmc_coverage - target))
            }
    
    # Timing comparison  
    if svi_timing and mcmc_timing:
        comparison['timing_comparison'] = {
            'SVI_total_time_sec': float(svi_timing.get('total_time', 0)),
            'MCMC_total_time_sec': float(mcmc_timing.get('total_time', 0)),
            'MCMC_vs_SVI_time_ratio': float(mcmc_timing.get('total_time', 0) / max(svi_timing.get('total_time', 1), 1)),
            'SVI_samples_per_sec': float(svi_timing.get('samples_per_second', 0)),
            'MCMC_samples_per_sec': float(mcmc_timing.get('samples_per_second', 0))
        }
    
    return comparison

# ------------------------------ POSTERIOR PREDICTIVE ------------------------------ #
@torch.no_grad()
def posterior_predictive_stage2_direct(df, guide, mapping, *, ns=500, stage1_payload=None):
    """Posterior predictive for Stage 2: RSSI and delta_alpha samples.

    Uses the UNCONDITIONED model closure so that the 'obs' (RSSI) site is
    sampled from Normal(mu_pred, sigma_rx) rather than returning the observed
    data.  This gives a genuine predictive distribution with non-zero sigma,
    which is required for correct PICP/NLPD metrics and for B3 calibration.
    """
    if stage1_payload is None:
        stage1_payload = {}

    df_use = _filter_df_for_antenna(df, mapping.get('keep_only_ant'),
                                    mapping.get('force_monostatic', False),
                                    mapping.get('require_tx_eq_rx', False))

    y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta = make_tensors_wet(
        df_use, mapping.get('tx'), mapping.get('rx'), mapping.get('tag'),
        mapping.get('force_monostatic', False)
    )
    tensors = (y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)

    # Unconditioned model: 'obs' site is NOT locked to observed y_rssi, so
    # Predictive can draw genuine forward samples.
    uncond_model = _build_stage2_model_closure_unconditioned_direct(
        tensors,
        stage1_payload=stage1_payload,
        tie_rx_to_tx=mapping.get('tie_rx_to_tx', True),
        learn_rssi_offset=mapping.get('learn_rssi_offset', False),
        rssi_resolution_db=mapping.get('rssi_resolution_db', DEFAULT_RSSI_RESOLUTION_DB),
        replica_M=mapping.get('replica_M', 1),
    )

    predictive = Predictive(
        uncond_model, guide=guide, num_samples=int(ns),
        return_sites=["obs", "delta_alpha_direct", "delta_alpha_per_vwc"],
    )
    raw = {k: v.detach().cpu() for k, v in predictive().items()}

    y_stack = raw["obs"]   # [ns, N]  — genuine predictive RSSI samples

    # delta_alpha: prefer per-observation deterministic site; expand from per-VWC if needed
    N = len(y)
    if "delta_alpha_direct" in raw and raw["delta_alpha_direct"].ndim >= 2 and raw["delta_alpha_direct"].shape[-1] == N:
        da_stack = raw["delta_alpha_direct"]                # [ns, N]
    elif "delta_alpha_per_vwc" in raw:
        vwc_frac = vwc_obs / 100.0 if float(vwc_obs.max()) > 1.0 else vwc_obs
        _, vwc_idx = torch.unique(torch.round(vwc_frac * 1000) / 1000, return_inverse=True)
        da_stack = raw["delta_alpha_per_vwc"][:, vwc_idx]  # [ns, N]
    else:
        da_stack = torch.zeros(int(ns), N)

    y_mean  = y_stack.mean(dim=0)
    y_lo    = torch.quantile(y_stack, 0.025, dim=0)
    y_hi    = torch.quantile(y_stack, 0.975, dim=0)
    da_mean = da_stack.mean(dim=0)
    da_lo   = torch.quantile(da_stack, 0.025, dim=0)
    da_hi   = torch.quantile(da_stack, 0.975, dim=0)

    return {
        'y_samples': y_stack, 'y_stack': y_stack,
        'y_mean': y_mean, 'y_lo': y_lo, 'y_hi': y_hi,
        'delta_alpha_direct': da_stack, 'delta_alpha_stack': da_stack,
        'delta_alpha_mean': da_mean, 'delta_alpha_lo': da_lo, 'delta_alpha_hi': da_hi,
        'tensors': [y],
        'meta': {'y_true': y, 'vwc_obs': vwc_obs, 'distance': D, 'depth': depth},
    }

def validation_metrics(y_true, y_mean, y_lo, y_hi):
    yt=y_true.detach().cpu().numpy(); ym=y_mean.detach().cpu().numpy(); yl=y_lo.detach().cpu().numpy(); yh=y_hi.detach().cpu().numpy(); resid=yt-ym
    return {'MAE':float(np.mean(np.abs(resid))),'RMSE':float(np.sqrt(np.mean(resid**2))),'PICP_95':float(np.mean((yt>=yl)&(yt<=yh)))}

# ------------------------------ EXPORT HELPERS ------------------------------ #
def posterior_summary(guide, model_fn, model_args=tuple(), *, num_samples=3000, site_names=None, device='cpu'):
    predictive = Predictive(model_fn, guide=guide, num_samples=int(num_samples), return_sites=site_names)
    samples = predictive(*model_args)
    out={}
    for k,v in samples.items():
        if site_names is not None and k not in site_names: continue
        v=v.detach().to(device); out[k]={'mean':v.mean(0),'sd':v.std(0).clamp_min(1e-6)}
    return out

def sample_posterior_sites(guide, model_closure, *, num_samples=3000, site_names=None):
    predictive = Predictive(model_closure, guide=guide, num_samples=int(num_samples), return_sites=site_names)
    return {k:v.detach().cpu() for k,v in predictive().items()}

def save_posterior_for_next_stage(path, *, guide, mapping, model_closure, num_samples=5000, site_names=None):
    if site_names is None:
        site_names=['delta_alpha','delta_alpha_direct','beta','L_pol','alpha_dry','sigma_rx','mu_GTX','sigma_GTX','mu_CL','sigma_CL','mu_RCS','sigma_RCS','G_TX','C_TX','RCS_tag','alpha_rx']
    payload={'posterior':posterior_summary(guide, model_closure, tuple(), num_samples=num_samples, site_names=site_names, device='cpu'),
             'mapping':mapping,'site_names':site_names,'num_samples':int(num_samples)}
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); torch.save(payload, path); return str(path)

def export_posterior_samples_npz(path, *, guide, model_closure, num_samples=10000, site_names=None):
    samples = Predictive(model_closure, guide=guide, num_samples=int(num_samples), return_sites=site_names)()
    out={k:v.detach().cpu().numpy() for k,v in samples.items() if site_names is None or k in site_names}
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(path, **out); return str(path)

def _tensor_to_jsonable(obj):
    if isinstance(obj, torch.Tensor):
        x=obj.detach().cpu().numpy(); return float(x) if x.ndim==0 else x.tolist()
    if isinstance(obj, np.ndarray): return float(obj) if obj.ndim==0 else obj.tolist()
    if isinstance(obj, dict): return {k:_tensor_to_jsonable(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)): return [_tensor_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)): return obj.item()
    return obj

def save_json(path, payload):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path,'w',encoding='utf-8') as f: json.dump(_tensor_to_jsonable(payload), f, indent=2, ensure_ascii=False)

def export_delta_alpha_outputs(path_csv, ppc, mapping):
    """
    Export per-measurement delta_alpha estimates.

    IMPORTANT:
    - Do NOT group by VWC here.
    - Keep one row per measurement so Stage 3 sees all available rows.
    """
    vwc_obs = ppc['meta']['vwc_obs']
    delta_alpha_samples = ppc['delta_alpha_direct']  # expected shape: [n_posterior, n_measurements]

    # Convert to numpy
    vwc_vals = vwc_obs.detach().cpu().numpy()
    delta_samples = delta_alpha_samples.detach().cpu().numpy()

    print(f"[DEBUG] VWC values shape: {vwc_vals.shape}")
    print(f"[DEBUG] Delta samples shape: {delta_samples.shape}")
    print(f"[DEBUG] VWC range: {vwc_vals.min():.2f} - {vwc_vals.max():.2f}")
    print(f"[DEBUG] Unique VWC values: {sorted(np.unique(vwc_vals))}")

    # Ensure shapes match
    if len(vwc_vals) != delta_samples.shape[1]:
        min_len = min(len(vwc_vals), delta_samples.shape[1])
        print(f"[WARNING] Shape mismatch. Truncating to {min_len}")
        vwc_vals = vwc_vals[:min_len]
        delta_samples = delta_samples[:, :min_len]

    # Per-measurement mean/std across posterior samples
    alpha_mean = np.mean(delta_samples, axis=0)
    alpha_std = np.std(delta_samples, axis=0)

    df_out = pd.DataFrame({
        'vwc': vwc_vals.astype(float),
        'alpha_wet': alpha_mean.astype(float),
        'alpha_wet_std': alpha_std.astype(float),
    })

    # Optional: add index for traceability
    df_out['measurement_id'] = np.arange(len(df_out))

    df_out.to_csv(path_csv, index=False)
    print(f"[INFO] Exported per-measurement delta_alpha estimates to {path_csv}")
    print(f"[INFO] Exported {len(df_out)} rows (NOT grouped by VWC)")

    return df_out

# ------------------------------ PLOTTING HELPERS ------------------------------ #
def _savefig(path, dpi=600):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); plt.tight_layout(); plt.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close()

def plot_training_curve(losses, out_path, phase_ranges=None, smoothing_window=100):
    if not losses: return
    x=np.arange(1,len(losses)+1); y=np.asarray(losses,float); plt.figure(figsize=(6,4)); plt.plot(x,y,linewidth=1.0,alpha=0.35,label='ELBO loss (raw)')
    w=max(1,int(smoothing_window))
    if len(y)>=w and w>1:
        ys=np.convolve(y,np.ones(w)/w,mode='valid'); xs=np.arange(w,len(y)+1); plt.plot(xs,ys,linewidth=2.0,label=f'Moving average (w={w})')
    if phase_ranges:
        ymin=float(np.nanmin(y))
        for ph in phase_ranges:
            if ph['start_step']>1: plt.axvline(ph['start_step'], linestyle='--', linewidth=1.0, alpha=0.45)
            plt.text(ph['start_step'], ymin, ph['name'], rotation=90, fontsize=8, va='bottom', ha='left')
    plt.xlabel('SVI step'); plt.ylabel('ELBO loss'); plt.title(r'Stage-2 Direct $\Delta \alpha$ Training Curve'); plt.grid(True,alpha=0.25); plt.legend(); _savefig(out_path)


def plot_delta_alpha_vs_vwc_direct(ppc, out_path, max_points_scatter=4000):
    """Plot direct delta-alpha estimates vs VWC."""
    try:
        # Extract data with safety checks
        v = ppc['meta']['vwc_obs'].detach().cpu().numpy()
        
        # Check if delta_alpha statistics exist
        required_keys = ['delta_alpha_mean', 'delta_alpha_lo', 'delta_alpha_hi']
        missing_keys = [k for k in required_keys if k not in ppc]
        
        if missing_keys:
            print(f"[WARNING] Missing keys for delta_alpha plotting: {missing_keys}")
            # Try to compute them from samples if available
            if 'delta_alpha_direct' in ppc:
                samples = ppc['delta_alpha_direct'].detach().cpu().numpy()
                m = np.mean(samples, axis=0)
                l = np.quantile(samples, 0.025, axis=0)  
                h = np.quantile(samples, 0.975, axis=0)
                print("[INFO] Computed delta_alpha statistics from samples")
            else:
                print("[ERROR] No delta_alpha data available for plotting")
                return
        else:
            m = ppc['delta_alpha_mean'].detach().cpu().numpy()
            l = ppc['delta_alpha_lo'].detach().cpu().numpy()
            h = ppc['delta_alpha_hi'].detach().cpu().numpy()
        
        print(f"[DEBUG] Data shapes - v: {v.shape}, m: {m.shape}, l: {l.shape}, h: {h.shape}")
        
        # FIXED: Ensure all arrays have the same length
        min_len = min(len(v), len(m), len(l), len(h))
        if min_len < len(v):
            print(f"[WARNING] Truncating arrays to common length: {min_len}")
            v = v[:min_len]
            m = m[:min_len] 
            l = l[:min_len]
            h = h[:min_len]
        
        # Sort by VWC for clean plotting
        idx = np.argsort(v)
        vs = v[idx]
        ms = m[idx] 
        ls = l[idx]
        hs = h[idx]
        
        plt.figure(figsize=(6, 4))
        
        # Subsample if too many points
        if len(vs) > max_points_scatter:
            step = len(vs) // max_points_scatter
            plot_idx = slice(None, None, step)
            vs_plot = vs[plot_idx]
            ms_plot = ms[plot_idx]
            ls_plot = ls[plot_idx] 
            hs_plot = hs[plot_idx]
        else:
            vs_plot, ms_plot, ls_plot, hs_plot = vs, ms, ls, hs
        
        # Plot confidence band
        plt.fill_between(vs_plot, ls_plot, hs_plot, alpha=0.3, color='blue', label=r'95\% CI')
        
        # Plot mean line
        plt.plot(vs_plot, ms_plot, linewidth=2.0, color='blue', label=r'Mean $\Delta \alpha (VWC)$')
        
        # Scatter plot of individual estimates
        plt.scatter(vs, ms, alpha=0.6, color='red', label='Estimates', zorder=3)
        
        plt.xlabel('VWC [fraction]' if v.max() <= 1.0 else r'VWC [\%]')
        plt.ylabel(r'$\Delta \alpha (VWC)$ [Np/m]')
        plt.title(r'Moisture-Induced Attenuation vs VWC')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        _savefig(out_path)
        print(f"[INFO] Saved delta_alpha vs VWC plot to {out_path}")
        
    except Exception as e:
        print(f"[ERROR] Failed to plot delta_alpha vs VWC: {e}")
        print("[INFO] Skipping this plot and continuing...")


def plot_posterior_predictive_vs_distance(ppc, out_path, color_by=None, max_points_scatter=4000):
    # FIX: Use meta data instead of df_use and tensors
    y_true = ppc['meta']['y_true'].detach().cpu().numpy()
    D = ppc['meta']['distance'].detach().cpu().numpy()
    y_mean = ppc['y_mean'].detach().cpu().numpy()
    y_lo = ppc['y_lo'].detach().cpu().numpy()
    y_hi = ppc['y_hi'].detach().cpu().numpy()
    
    # Remove mu_mean references since they might not exist
    # mu_mean = ppc['mu_mean'].detach().cpu().numpy()
    # mu_lo = ppc['mu_lo'].detach().cpu().numpy()
    # mu_hi = ppc['mu_hi'].detach().cpu().numpy()
    
    idx = np.argsort(D)
    Ds = D[idx]
    n = len(D)
    ii = np.linspace(0, n-1, min(n, max_points_scatter)).astype(int)
    
    plt.figure(figsize=(6, 4))
    plt.scatter(D[ii], y_true[ii], alpha=0.75, label='Observed RSSI')
    plt.plot(Ds, y_mean[idx], linewidth=2.0, label='Predicted RSSI (mean)')
    plt.fill_between(Ds, y_lo[idx], y_hi[idx], alpha=0.18, label=r'95\% credible interval')
    
    plt.xlabel('Distance [m]')
    plt.ylabel('RSSI [dBm]')
    plt.title('Posterior Predictive: RSSI vs Distance')
    plt.grid(True, alpha=0.25)
    plt.legend()
    _savefig(out_path)

def plot_residuals_vs_distance(ppc, out_path):
    y = ppc['meta']['y_true'].detach().cpu().numpy()
    D = ppc['meta']['distance'].detach().cpu().numpy() 
    yp = ppc['y_mean'].detach().cpu().numpy()
    r = y - yp
    
    plt.figure(figsize=(9,4.8))
    plt.scatter(D,r,s=10,alpha=0.35)
    plt.axhline(0.0, linestyle='--', linewidth=1.2)
    plt.xlabel('Distance D [m]')
    plt.ylabel('Residual [dB] = RSSI_obs - RSSI_pred_mean')
    plt.title(r'Residuals vs distance (Direct $\mu_{wet}$)')
    plt.grid(True,alpha=0.25)
    _savefig(out_path)

def plot_method_comparison_metrics(svi_metrics, mcmc_metrics, out_path):
    """Plot comparison of key metrics between SVI and MCMC."""
    
    metrics_to_plot = ['MAE', 'RMSE', 'NLPD', 'PICP_95']
    svi_vals = [svi_metrics.get(m, 0) for m in metrics_to_plot]
    mcmc_vals = [mcmc_metrics.get(m, 0) for m in metrics_to_plot]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, (metric, svi_val, mcmc_val) in enumerate(zip(metrics_to_plot, svi_vals, mcmc_vals)):
        ax = axes[i]
        methods = ['SVI', 'MCMC']
        values = [svi_val, mcmc_val]
        
        bars = ax.bar(methods, values, color=['blue', 'orange'], alpha=0.7)
        ax.set_title(f'{metric}')
        ax.set_ylabel(metric)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    _savefig(out_path)

def plot_prediction_comparison(y_true, svi_pred, mcmc_pred, out_path):
    """Plot predictions from both methods."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # SVI predictions
    ax1.scatter(y_true, svi_pred['mean'], alpha=0.6, s=30)
    lims = [min(y_true.min(), svi_pred['mean'].min()), 
           max(y_true.max(), svi_pred['mean'].max())]
    ax1.plot(lims, lims, 'r--', linewidth=2)
    ax1.set_xlabel('True RSSI [dBm]')
    ax1.set_ylabel('Predicted RSSI [dBm]')
    ax1.set_title(r'SVI Predictions (Direct $\mu_{wet}$)')
    ax1.grid(True, alpha=0.3)
    
    # MCMC predictions  
    ax2.scatter(y_true, mcmc_pred['mean'], alpha=0.6, s=30)
    ax2.plot(lims, lims, 'r--', linewidth=2)
    ax2.set_xlabel('True RSSI [dBm]')
    ax2.set_ylabel('Predicted RSSI [dBm]')
    ax2.set_title(r'MCMC Predictions (Direct $\mu_{wet}$)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    _savefig(out_path)

def plot_delta_alpha_distribution_comparison(svi_ppc, mcmc_predictions, out_path):
    """Compare delta_alpha distributions from SVI vs MCMC with proper error handling."""
    
    try:
        # Extract SVI delta_alpha
        svi_delta_alpha = svi_ppc.get('delta_alpha_direct', svi_ppc.get('delta_alpha'))
        if svi_delta_alpha is None:
            print("[WARNING] No delta_alpha found in SVI predictions. Skipping plot.")
            return
        
        svi_delta_alpha = svi_delta_alpha.detach().cpu().numpy()
        
        # Extract MCMC delta_alpha with proper error handling
        mcmc_delta_alpha = None
        if mcmc_predictions is not None:
            # Try multiple possible keys
            for key in ['delta_alpha_direct', 'delta_alpha_per_vwc', 'delta_alpha', 'delta_alpha_wet']:
                if key in mcmc_predictions and mcmc_predictions[key] is not None:
                    mcmc_delta_alpha = mcmc_predictions[key]
                    print(f"[DEBUG] Found MCMC delta_alpha using key: {key}")
                    break
        
        if mcmc_delta_alpha is None:
            print("[WARNING] No valid delta_alpha found in MCMC predictions.")
            if mcmc_predictions is not None:
                print(f"[DEBUG] Available MCMC keys: {list(mcmc_predictions.keys())}")
            else:
                print("[DEBUG] MCMC predictions is None")
            
            # Plot only SVI results
            plt.figure(figsize=(6, 4))
            svi_flat = svi_delta_alpha.flatten()
            plt.hist(svi_flat, bins=50, alpha=0.7, label=r'SVI $\Delta \alpha$', density=True, color='blue')
            plt.xlabel(r'$\Delta \alpha$ [Np/m]')
            plt.ylabel('Density') 
            plt.title('Delta Alpha Distribution (SVI Only - MCMC Failed)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            _savefig(out_path)
            print(f"[INFO] Saved SVI-only delta_alpha plot to {out_path}")
            return
        
        # Convert MCMC data
        mcmc_delta_alpha = mcmc_delta_alpha.detach().cpu().numpy()
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Left plot: Distribution comparison
        svi_flat = svi_delta_alpha.flatten()
        mcmc_flat = mcmc_delta_alpha.flatten()
        
        ax1.hist(svi_flat, bins=50, alpha=0.6, density=True, label='SVI', color='blue')
        ax1.hist(mcmc_flat, bins=50, alpha=0.6, density=True, label='MCMC', color='orange')
        ax1.set_xlabel(r'$\Delta \alpha$ [Np/m]')
        ax1.set_ylabel('Density')
        ax1.set_title(r'$\Delta \alpha$ Distribution Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Right plot: Summary statistics
        svi_mean = np.mean(svi_flat)
        svi_std = np.std(svi_flat)
        mcmc_mean = np.mean(mcmc_flat)
        mcmc_std = np.std(mcmc_flat)
        
        methods = ['SVI', 'MCMC']
        means = [svi_mean, mcmc_mean]
        stds = [svi_std, mcmc_std]
        
        bars = ax2.bar(methods, means, yerr=stds, capsize=10, alpha=0.7, 
                      color=['blue', 'orange'])
        ax2.set_ylabel(r'$\Delta \alpha$ [Np/m]')
        ax2.set_title(r'Mean $\pm$ Std Comparison')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std,
                    fr'{mean:.4f} $\pm$ {std:.4f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        _savefig(out_path)
        print(f"[INFO] Saved delta_alpha comparison plot to {out_path}")
        
    except Exception as e:
        print(f"[WARNING] Failed to create delta_alpha comparison plot: {e}")
        print("[INFO] Skipping this plot and continuing...")
        return

def plot_posterior_histograms(samples_np, out_dir, max_hist_sites=30, max_vector_elements_per_site=8):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); plotted=0
    for site, vals in samples_np.items():
        if plotted>=max_hist_sites: break
        arr=np.asarray(vals)
        if arr.ndim==1:
            plt.figure(figsize=(6,4)); plt.hist(arr,bins=50,alpha=0.85,density=True); plt.xlabel(site); plt.ylabel('Density'); plt.title(f'Posterior samples: {site}'); plt.grid(True,alpha=0.25); _savefig(out_dir/f'{site}.pdf'); plotted+=1; continue
        ns=arr.shape[0]; elem_prod=int(np.prod(arr.shape[1:])) if arr.ndim>1 else 1
        if elem_prod==1:
            x=arr.reshape(ns); plt.figure(figsize=(6,4)); plt.hist(x,bins=50,alpha=0.85,density=True); plt.xlabel(site); plt.ylabel('Density'); plt.title(f'Posterior samples: {site}'); plt.grid(True,alpha=0.25); _savefig(out_dir/f'{site}.pdf'); plotted+=1; continue
        k=min(max_vector_elements_per_site, elem_prod); flat=arr.reshape(ns,-1); plt.figure(figsize=(7.5,4.8))
        for j in range(k): plt.hist(flat[:,j], bins=40, alpha=0.35, density=True, label=f'{site}[{j}]')
        plt.xlabel(site); plt.ylabel('Density'); plt.title(f'Posterior samples (first {k} components): {site}');
        if k<=6: plt.legend(fontsize=8)
        plt.grid(True,alpha=0.25); _savefig(out_dir/f'{site}.pdf'); plotted+=1

def plot_posterior_summary_errorbars(samples_np, out_path):
    rows=[]
    for site, vals in samples_np.items():
        arr=np.asarray(vals)
        if arr.ndim>=2 and np.prod(arr.shape[1:])!=1: continue
        x=arr.reshape(arr.shape[0]) if arr.ndim>=1 else np.asarray([arr]); rows.append((site,float(np.mean(x)),float(np.std(x))))
    if not rows: return
    names=[r[0] for r in rows]; means=np.array([r[1] for r in rows]); stds=np.array([r[2] for r in rows]); y=np.arange(len(names))
    plt.figure(figsize=(8.5,max(4.0,0.42*len(names)+1.2))); plt.errorbar(means,y,xerr=2.0*stds,fmt='o',capsize=3); plt.yticks(y,names)
    plt.xlabel(r'Posterior mean $\pm $ 2 $\sigma$'); plt.ylabel('Parameter'); plt.title(r'Posterior summary (Direct $\mu_{wet}$ Parameters)'); plt.grid(True,axis='x',alpha=0.25); _savefig(out_path)

def plot_delta_alpha_prior_vs_posterior(guide, model_closure, ns=3000, out_path=None):
    """Plot prior vs posterior for delta_alpha parameter."""
    with torch.no_grad():
        samples = sample_posterior_sites(guide, model_closure, num_samples=ns, site_names=["delta_alpha_direct"])
    
    if 'delta_alpha_direct' not in samples:
        print("delta_alpha_direct not found in samples")
        return None
    
    post_samples = samples['delta_alpha_direct'].numpy().flatten()
    
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Posterior
    post_kde = gaussian_kde(post_samples)
    post_mean = post_samples.mean()
    post_std = post_samples.std()
    
    x_min = 0
    x_max = max(post_mean + 4*post_std, 0.5)
    xs = np.linspace(x_min, x_max, 500)
    
    pdf_post = post_kde(xs)
    ax.plot(xs, pdf_post, label=f'Posterior ($\\mu={post_mean:.3f}, \\sigma={post_std:.3f}$)', 
            linewidth=2.5, color='blue')
    ax.fill_between(xs, pdf_post, alpha=0.3, color='blue')
    
    # Prior: HalfNormal(0.1)
    pdf_prior = halfnorm.pdf(xs, scale=0.1)
    ax.plot(xs, pdf_prior, label='Prior HalfN(0.1)', linewidth=2, linestyle='--', color='red', alpha=0.7)
    
    ax.set_xlabel(r'$\Delta \alpha$ [Np/m]')
    ax.set_ylabel('Probability density')
    ax.set_title(r'Prior vs Posterior: $\Delta \alpha$ (Direct Estimation)')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if out_path: _savefig(out_path)
    return fig

# ------------------------------------------------------- CLI FLAG DOCUMENTATION ---------------------------------------------------- #
def get_cli_flag_guide_text():
    return textwrap.dedent(f"""
    Stage-2 Direct Delta-Alpha Estimation Script - Flags Guide
    =========================================================
    Required:
      --stage1_posterior PATH
      and one wet-data mode: --csv PATH  OR  --data_dir PATH

    Key Differences from VWC-based Stage-2:
      - Estimates delta_alpha DIRECTLY from RSSI measurements
      - NO k, p parameters (no VWC->delta_alpha modeling)
      - Each measurement gets its own delta_alpha estimate

    Data import:
      --csv PATH
      --data_dir PATH
      --csv_pattern PATTERN [default: *.csv]
      --csv_recursive
      --no_source_file_col

    Output/docs:
      --out_dir PATH [default: artifacts_stage2_direct]
      --write_flags_md

    Training:
      --steps INT [default: 6000]
      --lr FLOAT [default: 5e-3]
      --training_scheme {{single,three_phase}} [default: three_phase]
      --seed INT [default: 0]
      --quiet

    MCMC Comparison:
      --skip_mcmc
      --mcmc_samples INT [default: 2000]
      --mcmc_warmup INT [default: 1000]
      --mcmc_chains INT [default: 2]
      --mcmc_tree_depth INT [default: 10]

    Filters/schema:
      --force_monostatic
      --keep_only_ant INT
      --require_tx_eq_rx

    Likelihood/noise:
      --rssi_resolution_db FLOAT [default: {DEFAULT_RSSI_RESOLUTION_DB}]
      --replica_M INT [default: 1]

    Model:
      --learn_rssi_offset

    Sampling/plots:
      --posterior_samples INT [default: 5000]
      --ppc_samples INT [default: 800]
      --skip_plots
      --ppc_color_by COLUMN

    Example:
      python full_regression_new.py \\
        --stage1_posterior ./artifacts_stage1/posterior_stage1_dry.pt \\
        --data_dir ./data/wet_runs --csv_pattern "*wet*.csv" --csv_recursive \\
        --out_dir ./artifacts_stage2_direct --steps 8000 --lr 5e-3 \\
        --replica_M 16 --ppc_samples 1000 --mcmc_samples 3000
    """).strip()+'\n'

def write_cli_flag_guide_markdown(out_path):
    out_path=Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('```text\n'+get_cli_flag_guide_text()+'```\n', encoding='utf-8')

# --------------------------------------------------------------- CLI -------------------------------------------------------------- #
def _parse_args():
    p = argparse.ArgumentParser(description='Stage-2 Direct Delta-Alpha Estimation (no VWC modeling) with SVI/MCMC comparison.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--stage1_posterior', type=str, required=True, help='Path to Stage-1 posterior summary (.pt).')
    p.add_argument('--csv', type=str, default=None, help='Single wet calibration CSV.')
    p.add_argument('--data_dir', type=str, default=None, help='Folder with wet calibration CSVs to concatenate.')
    p.add_argument('--csv_pattern', type=str, default='*.csv', help='Glob pattern for --data_dir.')
    p.add_argument('--csv_recursive', action='store_true', help='Recursively search subfolders for CSVs.')
    p.add_argument('--no_source_file_col', action='store_true', help='Do not add source_file column.')
    p.add_argument('--out_dir', type=str, default='artifacts_stage2_direct', help='Output directory.')
    p.add_argument('--write_flags_md', action='store_true', help='Write execution flag guide markdown file.')
    p.add_argument('--steps', type=int, default=6000, help='Total SVI steps.')
    p.add_argument('--lr', type=float, default=5e-3, help='Base learning rate.')
    p.add_argument('--seed', type=int, default=0, help='Random seed.')
    p.add_argument('--training_scheme', type=str, default='three_phase', choices=['single','three_phase'], help='SVI training schedule.')
    p.add_argument('--quiet', action='store_true', help='Reduce console output.')
    p.add_argument('--force_monostatic', action='store_true', help='Treat as monostatic even if tx_ant/rx_ant exist.')
    p.add_argument('--keep_only_ant', type=int, default=None, help='Keep only this antenna id.')
    p.add_argument('--require_tx_eq_rx', action='store_true', help='If bistatic, require tx_ant==rx_ant==keep_only_ant.')
    p.add_argument('--rssi_resolution_db', type=float, default=DEFAULT_RSSI_RESOLUTION_DB, help='RSSI quantization step Delta [dB].')
    p.add_argument('--replica_M', type=int, default=1, help='Replica averaging factor M.')
    p.add_argument('--learn_rssi_offset', action='store_true', help='Learn per-RX additive RSSI offsets.')
    p.add_argument('--posterior_samples', type=int, default=5000, help='Posterior samples for export/diagnostics.')
    p.add_argument('--ppc_samples', type=int, default=800, help='Posterior predictive samples for PPC + DeltaAlpha outputs.')
    p.add_argument('--skip_plots', action='store_true', help='Skip figure generation.')
    p.add_argument('--ppc_color_by', type=str, default=None, help='Optional column to color RSSI-vs-D scatter.')
    p.add_argument("--skip_mcmc", action="store_true", help="Skip MCMC training (only run SVI).")
    p.add_argument("--mcmc_samples", type=int, default=2000, help="Number of MCMC samples per chain.")
    p.add_argument("--mcmc_warmup", type=int, default=1000, help="Number of MCMC warmup samples.")
    p.add_argument("--mcmc_chains", type=int, default=2, help="Number of MCMC chains.")
    p.add_argument("--mcmc_tree_depth", type=int, default=10, help="Maximum tree depth for NUTS sampler.")
    p.add_argument("--svi_guide", type=str, default="mean_field",
                   choices=["mean_field", "full_rank"],
                   help="SVI guide: mean_field=AutoNormal, full_rank=AutoMultivariateNormal.")
    p.add_argument("--prior_inflation", type=float, default=1.0,
                   help="Multiply Stage-1 posterior SDs by this factor before using as Stage-2 priors (B2 sensitivity).")
    p.add_argument("--cal_csv", type=str, default=None,
                   help="Calibration fold CSV (wet_cal.csv) for B3 RSSI recalibration. "
                        "Requires --test_csv. Only relevant with --three_way_split preprocessing.")
    p.add_argument("--test_csv", type=str, default=None,
                   help="Test fold CSV (wet_test.csv) for B3 RSSI recalibration. "
                        "Requires --cal_csv.")
    args = p.parse_args()
    if args.csv is None and args.data_dir is None: 
        p.error('You must provide either --csv or --data_dir for wet calibration data.')
    return args

# ---------------------------------------------------------------- MAIN ------------------------------------------------------------- #
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args()
    verbose = not args.quiet
    
    out_dir = Path(args.out_dir)
    figs_dir = out_dir / 'figures'
    post_dir = figs_dir / 'posterior_histograms'
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    
    if args.write_flags_md:
        write_cli_flag_guide_markdown(out_dir / 'EXECUTION_FLAGS.md')
        if verbose: print(f"[OK] Wrote CLI flag guide to: {out_dir / 'EXECUTION_FLAGS.md'}")
    
    # Load Stage-1 posterior
    stage1_payload = load_stage1_posterior(args.stage1_posterior, verbose=verbose)
    stage1_payload['source_path'] = str(Path(args.stage1_posterior).resolve())
    
    # Load wet calibration data
    df = load_experiment_dataframe(
        csv=args.csv, data_dir=args.data_dir, pattern=args.csv_pattern, 
        recursive=args.csv_recursive, include_filename_col=(not args.no_source_file_col), 
        verbose=verbose
    )
    
    if verbose:
        print(f"[INFO] DataFrame shape: {df.shape}")
        print(f"[INFO] Columns: {list(df.columns)}")
    
    # ------------------------------ SVI TRAINING ------------------------------ #
    guide, mapping, tensors, train_info = fit_stage2_direct_delta_alpha(
        df, stage1_payload=stage1_payload, total_steps=args.steps, lr=args.lr, seed=args.seed,
        tie_rx_to_tx=True, learn_rssi_offset=args.learn_rssi_offset, 
        force_monostatic=args.force_monostatic, keep_only_ant=args.keep_only_ant, 
        require_tx_eq_rx=args.require_tx_eq_rx, rssi_resolution_db=args.rssi_resolution_db,
        replica_M=args.replica_M, training_scheme=args.training_scheme,
        svi_guide=args.svi_guide, prior_inflation=args.prior_inflation, verbose=verbose
    )
    
    model_closure = _build_stage2_model_closure_direct(
        tensors, stage1_payload=stage1_payload, tie_rx_to_tx=True, 
        learn_rssi_offset=args.learn_rssi_offset, rssi_resolution_db=args.rssi_resolution_db, 
        replica_M=args.replica_M
    )
    
    # Save SVI posterior
    post_pt = out_dir / 'posterior_stage2_direct_delta_alpha.pt'
    save_posterior_for_next_stage(post_pt, guide=guide, mapping=mapping, model_closure=model_closure, num_samples=args.posterior_samples)
    
    # Export posterior samples
    samples_npz = out_dir / 'posterior_stage2_direct_delta_alpha_samples.npz'
    export_sites = ['delta_alpha', 'delta_alpha_direct', 'beta', 'L_pol', 'alpha_dry', 'sigma_rx',
                    'mu_GTX', 'sigma_GTX', 'mu_CL', 'sigma_CL', 'mu_RCS', 'sigma_RCS', 
                    'G_TX', 'C_TX', 'RCS_tag', 'alpha_rx']
    export_posterior_samples_npz(samples_npz, guide=guide, model_closure=model_closure, 
                                 num_samples=max(args.posterior_samples, 4000), site_names=export_sites)
    
    # Save Pyro parameter store
    pyro.get_param_store().save(str(out_dir / 'pyro_param_store_stage2_direct.pt'))
    
    # Generate SVI posterior predictive samples
    svi_ppc = posterior_predictive_stage2_direct(df=df, guide=guide, mapping=mapping, ns=args.ppc_samples, stage1_payload=stage1_payload)
    y_true = svi_ppc['meta']['y_true']
    
    # Calculate validation metrics
    svi_metrics = validation_metrics(
        y_true, 
        svi_ppc['y_mean'], 
        svi_ppc['y_lo'], 
        svi_ppc['y_hi']
    )
    
    # Export delta-alpha estimates
    delta_alpha_csv = out_dir / 'delta_alpha_direct_estimates.csv'
    export_delta_alpha_outputs(delta_alpha_csv, svi_ppc, mapping)
    
    # Posterior summary
    post_summ = posterior_summary(guide, model_closure, tuple(), 
                                  num_samples=min(args.posterior_samples, 4000), 
                                  site_names=export_sites, device='cpu')
    
    # Compute comprehensive SVI metrics
    svi_comprehensive_metrics = compute_comprehensive_metrics(
        svi_ppc['meta']['y_true'], svi_ppc['y_stack'], svi_ppc['y_mean']
    )
    
    # ------------------------------ MCMC TRAINING ------------------------------ #
    mcmc_results = None
    if not args.skip_mcmc:
        mcmc_samples, mcmc_timing = fit_mcmc_alternative(
            df, "stage2", tensors, model_closure,
            num_samples=args.mcmc_samples,
            num_warmup=args.mcmc_warmup,
            num_chains=args.mcmc_chains,
            seed=args.seed,
            verbose=verbose,
            stage_name="stage2_direct",
        )

        # MCMC posterior predictive
        mcmc_predictions, mcmc_posterior_samples = mcmc_posterior_predictive_fixed(
            mcmc_samples, tensors, stage1_payload,
            tie_rx_to_tx=True, learn_rssi_offset=args.learn_rssi_offset,
            rssi_resolution_db=args.rssi_resolution_db, replica_M=args.replica_M,
            ns_subsample=args.ppc_samples, stage="stage2_direct"
        )
        
        # Extract MCMC predictive results
        if 'y' in mcmc_predictions:
            mcmc_y_samples = mcmc_predictions['y']
        elif 'y_rssi' in mcmc_predictions:
            mcmc_y_samples = mcmc_predictions['y_rssi']
        elif 'rssi_pred' in mcmc_predictions:
            mcmc_y_samples = mcmc_predictions['rssi_pred']
        else:
            # Find the first tensor that matches our data shape
            y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T = tensors
            target_shape = y.shape
            
            mcmc_y_samples = None
            for key, value in mcmc_predictions.items():
                if torch.is_tensor(value) and value.shape[-len(target_shape):] == target_shape:
                    mcmc_y_samples = value
                    print(f"[DEBUG] Using '{key}' as MCMC prediction samples")
                    break
            
            if mcmc_y_samples is None:
                raise KeyError(f"Could not find MCMC prediction samples. Available keys: {list(mcmc_predictions.keys())}")
        mcmc_y_mean = mcmc_y_samples.mean(dim=0)
        
        # Compute comprehensive MCMC metrics
        mcmc_comprehensive_metrics = compute_comprehensive_metrics(
            svi_ppc['meta']['y_true'], mcmc_y_samples, mcmc_y_mean
        )
        
        # Compare methods
        svi_timing = train_info['timing']
        method_comparison = compare_training_methods(
            svi_comprehensive_metrics, mcmc_comprehensive_metrics,
            svi_timing, mcmc_timing
        )
        
        # Save MCMC results
        mcmc_results = {
            'mcmc_samples': {k: v.detach().cpu().numpy() for k, v in mcmc_samples.items()},
            'mcmc_timing': mcmc_timing,
            'mcmc_metrics': mcmc_comprehensive_metrics,
            'method_comparison': method_comparison,
            'mcmc_predictions': {k: v.detach().cpu().numpy() for k, v in mcmc_predictions.items()}
        }
        
        torch.save(mcmc_results, out_dir / "mcmc_posterior_stage2_direct.pt")
        
        if verbose:
            print(f"[OK] MCMC training completed in {mcmc_timing['total_time']:.1f}s")
            print(f"[COMPARISON] MAE - SVI: {svi_comprehensive_metrics['MAE']:.3f}, MCMC: {mcmc_comprehensive_metrics['MAE']:.3f}")
            print(f"[COMPARISON] PICP_95 - SVI: {svi_comprehensive_metrics['PICP_95']:.3f}, MCMC: {mcmc_comprehensive_metrics['PICP_95']:.3f}")
    
    # Create comprehensive run summary
    da_mean = svi_ppc['delta_alpha_mean'].detach().cpu().numpy()
    da_lo = svi_ppc['delta_alpha_lo'].detach().cpu().numpy()
    da_hi = svi_ppc['delta_alpha_hi'].detach().cpu().numpy()
    vwc_obs = svi_ppc['meta']['vwc_obs'].detach().cpu().numpy()
    
    run_summary = {
        'args': vars(args),
        'mapping': mapping,
        'train_info': train_info,
        'svi_metrics': svi_metrics,
        'svi_comprehensive_metrics': svi_comprehensive_metrics,
        'posterior_summary': post_summ,
        'delta_alpha_direct_summary': {
            'n_samples': int(len(da_mean)),
            'delta_alpha_mean_global_mean_np_per_m': float(np.mean(da_mean)),
            'delta_alpha_mean_global_std_np_per_m': float(np.std(da_mean)),
            'delta_alpha_ci95_avg_width_np_per_m': float(np.mean(da_hi - da_lo)),
            'vwc_range_minmax': [float(np.min(vwc_obs)), float(np.max(vwc_obs))]
        },
        'data_summary': {
            'n_rows_total': int(df.shape[0]),
            'n_rows_used_after_filter': int(len(svi_ppc['meta']['vwc_obs'])),
            'columns': list(df.columns),
            'vwc_label_column': mapping.get('vwc_col', None)
        },
        'sequential_prior_source': str(Path(args.stage1_posterior).resolve()),
        'prior_inflation_applied': float(args.prior_inflation),
    }

    # Add MCMC results if available
    if mcmc_results:
        run_summary.update({
            'mcmc_comprehensive_metrics': mcmc_comprehensive_metrics,
            'method_comparison': method_comparison,
            'mcmc_timing': mcmc_timing
        })

    # Save run summary
    save_json(out_dir / 'run_summary_stage2_direct.json', run_summary)

    # ------------------------------ B3: RSSI recalibration ------------------------------ #
    # Requires --cal_csv and --test_csv (produced when --three_way_split is used).
    # Fits variance_recalibration and split_conformal on the cal-fold RSSI residuals,
    # applies to the test fold, and reports raw vs recalibrated PICP/NLPD on RSSI.
    if getattr(args, 'cal_csv', None) and getattr(args, 'test_csv', None):
        try:
            from calibration import calibrate_and_report, save_calibration_report
            cal_df_b3  = load_experiment_dataframe(csv=args.cal_csv,  verbose=False,
                                                   include_filename_col=False)
            test_df_b3 = load_experiment_dataframe(csv=args.test_csv, verbose=False,
                                                   include_filename_col=False)
            if verbose:
                print(f"[B3] Cal fold: {len(cal_df_b3)} rows | Test fold: {len(test_df_b3)} rows")

            # Pad each fold to include ALL training VWC levels so the guide's plate size
            # (K=n_train_levels) matches the model plate size when running predictive.
            vwc_col_b3 = mapping.get('vwc_col', 'vwc')
            train_levels = sorted(df[vwc_col_b3].unique())

            def _pad_levels(df_new):
                present = set(df_new[vwc_col_b3].unique())
                extras = [df[df[vwc_col_b3] == lvl].iloc[:1]
                          for lvl in train_levels if lvl not in present]
                if extras:
                    df_new = pd.concat([df_new] + extras, ignore_index=True)
                return df_new, len(df_new) - len(extras)  # (padded_df, n_real_rows)

            cal_padded,  n_cal_real  = _pad_levels(cal_df_b3)
            test_padded, n_test_real = _pad_levels(test_df_b3)

            cal_ppc_b3  = posterior_predictive_stage2_direct(
                cal_padded,  guide, mapping, ns=args.ppc_samples, stage1_payload=stage1_payload
            )
            test_ppc_b3 = posterior_predictive_stage2_direct(
                test_padded, guide, mapping, ns=args.ppc_samples, stage1_payload=stage1_payload
            )

            # Trim dummy padding rows so only genuine held-out observations are calibrated
            y_cal     = cal_ppc_b3['meta']['y_true'][:n_cal_real].detach().cpu().numpy()
            mu_cal    = cal_ppc_b3['y_mean'][:n_cal_real].detach().cpu().numpy()
            sigma_cal = cal_ppc_b3['y_stack'][:, :n_cal_real].std(dim=0).detach().cpu().numpy()

            y_test_b3     = test_ppc_b3['meta']['y_true'][:n_test_real].detach().cpu().numpy()
            mu_test_b3    = test_ppc_b3['y_mean'][:n_test_real].detach().cpu().numpy()
            sigma_test_b3 = test_ppc_b3['y_stack'][:, :n_test_real].std(dim=0).detach().cpu().numpy()

            b3_report = calibrate_and_report(
                mu_cal, sigma_cal, y_cal,
                mu_test_b3, sigma_test_b3, y_test_b3,
                alpha=0.05,
                label="Stage-2 RSSI (dBm)",
                n_boot=2000,
                seed=args.seed,
            )
            save_calibration_report(out_dir / 'b3_calibration_report_rssi.json', b3_report)
            if verbose:
                print(f"[B3] Stage-2 RSSI calibration report → {out_dir / 'b3_calibration_report_rssi.json'}")
        except Exception as _b3_err:
            print(f"[B3] WARNING: RSSI recalibration failed ({_b3_err}); skipping.")
    
    # ------------------------------ PLOTS ------------------------------ #
    if not args.skip_plots:
        # 1) Training curve
        plot_training_curve(train_info['losses'], figs_dir / 'training_curve_elbo.pdf', 
                           phase_ranges=train_info.get('phase_ranges'))
        
        # 2) Direct delta-alpha vs VWC
        plot_delta_alpha_vs_vwc_direct(svi_ppc, figs_dir / 'delta_alpha_direct_vs_vwc.pdf')
        
        # 3) PPC RSSI vs Distance
        plot_posterior_predictive_vs_distance(svi_ppc, figs_dir / 'posterior_predictive_rssi_vs_distance.pdf', 
                                             color_by=args.ppc_color_by)
        
        # 4) Residuals vs Distance
        plot_residuals_vs_distance(svi_ppc, figs_dir / 'residuals_vs_distance.pdf')
        
        # 5) Parameter histograms
        post_samples = sample_posterior_sites(guide, model_closure, 
                                             num_samples=min(max(args.posterior_samples, 2500), 8000), 
                                             site_names=export_sites)
        post_samples_np = {k: v.numpy() for k, v in post_samples.items()}
        plot_posterior_histograms(post_samples_np, post_dir)
        
        # 6) Scalar parameter summary
        plot_posterior_summary_errorbars(post_samples_np, figs_dir / 'posterior_summary_scalar_params.pdf')
        
        # 7) Delta-alpha prior vs posterior
        plot_delta_alpha_prior_vs_posterior(guide, model_closure, ns=3000, 
                                           out_path=figs_dir / 'delta_alpha_prior_vs_posterior.pdf')
        
        # MCMC comparison plots
        if mcmc_results:
            # 8) Method comparison metrics
            plot_method_comparison_metrics(svi_comprehensive_metrics, mcmc_comprehensive_metrics, 
                                          figs_dir / "method_comparison_metrics.pdf")
            
            # 9) Prediction comparison
            svi_pred_dict = {'mean': svi_ppc["y_mean"].detach().cpu().numpy()}
            mcmc_pred_dict = {'mean': mcmc_y_mean.detach().cpu().numpy()}
            plot_prediction_comparison(svi_ppc['meta']['y_true'], 
                         svi_pred_dict, mcmc_pred_dict, 
                         figs_dir / "prediction_comparison_svi_vs_mcmc.pdf")
            
            # 10) Delta-alpha distribution comparison
            plot_delta_alpha_distribution_comparison(svi_ppc, mcmc_predictions, 
                                                    figs_dir / "delta_alpha_distribution_comparison.pdf")
        
        if verbose:
            print(f"[OK] Generated {len(list(figs_dir.glob('*.pdf')))} plots under: {figs_dir}")
    
    # ------------------------------ SUMMARY ------------------------------ #
    print('\n' + '=' * 132)
    print('[DONE] Stage-2 Direct Delta-Alpha Estimation completed.')
    print(f'       Stage-1 prior used         : {args.stage1_posterior}')
    print(f'       Stage-2 posterior          : {post_pt}')
    print(f'       Raw posterior samples      : {samples_npz}')
    print(f'       Direct Δα estimates CSV    : {delta_alpha_csv}')
    print(f"       Run summary                : {out_dir / 'run_summary_stage2_direct.json'}")
    if mcmc_results:
        print(f"       MCMC results               : {out_dir / 'mcmc_posterior_stage2_direct.pt'}")
    if not args.skip_plots: 
        print(f'       Figures                    : {figs_dir}')
    print(f'')
    print(f'[SUMMARY] Direct Δα Estimates:')
    print(f'          Mean: {np.mean(da_mean):.4f} ± {np.std(da_mean):.4f} Np/m')
    print(f'          Range: [{np.min(da_mean):.4f}, {np.max(da_mean):.4f}] Np/m')
    print(f'          VWC range: [{np.min(vwc_obs):.3f}, {np.max(vwc_obs):.3f}]')
    if mcmc_results:
        print(f'[COMPARISON] SVI vs MCMC:')
        print(f'             MAE: SVI={svi_comprehensive_metrics["MAE"]:.3f}, MCMC={mcmc_comprehensive_metrics["MAE"]:.3f}')
        print(f'             R²:  SVI={svi_comprehensive_metrics["R2"]:.3f}, MCMC={mcmc_comprehensive_metrics["R2"]:.3f}')
        print(f'             PICP_95: SVI={svi_comprehensive_metrics["PICP_95"]:.3f}, MCMC={mcmc_comprehensive_metrics["PICP_95"]:.3f}')
    print('=' * 132)

if __name__ == '__main__':
    main()