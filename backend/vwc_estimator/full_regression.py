# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Stage-2 (Wet-Soil) Full Regression / Moisture-Mapping Calibration (from scratch)                                                   #
# Uses Stage-1 dry posterior as sequential priors, keeps the same diagnostics/plots, and exports DeltaAlpha(VWC).                   #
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

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from style import style


EPS = 1e-6
DEFAULT_RSSI_RESOLUTION_DB = 1.0
DEFAULT_PHI = 0.45

# ------------------------------------------------------- DATA IMPORT (NOTEBOOK-STYLE) --------------------------------------------- #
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

# ---------------------------------------------------------- PHYSICS / WET MODEL ---------------------------------------------------- #
def delta_alpha_from_vwc(vwc, k, p, phi=DEFAULT_PHI):
    phi_t = torch.tensor(float(phi), dtype=torch.float32)
    sat = (vwc / phi_t.clamp_min(EPS)).clamp(0.0,1.0)
    return k * torch.pow(sat, p)

def mu_wet_predictor(ptx_dbm, gtx_db, cl_db, rcs_db, D, lam, beta, lpol, alpha_dry, delta_alpha, depth):
    loss_dist = 40.0 * beta * torch.log10(D.clamp_min(EPS))
    loss_freq = 40.0 * beta * torch.log10((4.0 * torch.pi) / lam.clamp_min(EPS))
    loss_soil = 17.372 * (alpha_dry + delta_alpha) * depth
    return ptx_dbm + 2.0*gtx_db - 2.0*cl_db + rcs_db - (loss_dist + loss_freq) - lpol - loss_soil

# ------------------------------------------------------- SEQUENTIAL-PRIOR HELPERS -------------------------------------------------- #
def _sample_seq_normal(name, loc_fallback, sd_fallback, stage1):
    st = _extract_site_stats(stage1, name)
    if st is None: loc, sd = loc_fallback, sd_fallback
    else: loc, sd = st
    return pyro.sample(name, dist.Normal(loc, sd.clamp_min(1e-6)))

def _sample_seq_halfnormal(name, scale_fallback, stage1):
    st = _extract_site_stats(stage1, name)
    if st is None:
        sc = scale_fallback
    else:
        mean, sd = st
        sc = torch.maximum(mean.abs(), sd).clamp_min(1e-6)
    return pyro.sample(name, dist.HalfNormal(sc))

def _expand_stats_or_fallback(site, n, loc_fb, sd_fb, stage1):
    st = _extract_site_stats(stage1, site)
    if st is None:
        return torch.full((n,), float(loc_fb)), torch.full((n,), float(sd_fb))
    loc, sd = st
    loc = loc.reshape(-1) if loc.ndim>0 else loc.reshape(1)
    sd  = sd.reshape(-1) if sd.ndim>0 else sd.reshape(1)
    loc_out = torch.full((n,), float(loc_fb)); sd_out = torch.full((n,), float(sd_fb))
    m = min(n, loc.numel())
    loc_out[:m]=loc[:m]; sd_out[:m]=sd[:m]
    return loc_out, sd_out.clamp_min(1e-6)

# ---------------------------------------------------------- WET CALIBRATION MODEL -------------------------------------------------- #
def model_stage2_wet_calibration(y_rssi, ptx_meas, lam, D, depth, vwc_obs, sigma_emp,
                                 tx_idx, TXA, rx_idx, RXA, tag_idx, T, *, stage1_payload, phi=DEFAULT_PHI,
                                 tie_rx_to_tx=True, learn_rssi_offset=False, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB,
                                 replica_M=1):
    N = y_rssi.shape[0]
    beta      = _sample_seq_normal('beta', torch.tensor(1.0), torch.tensor(1.0), stage1_payload)
    lpol      = _sample_seq_normal('L_pol', torch.tensor(6.0), torch.tensor(0.5), stage1_payload)
    alpha_dry = _sample_seq_halfnormal('alpha_dry', torch.tensor(0.2), stage1_payload)
    mu_gtx    = _sample_seq_normal('mu_GTX', torch.tensor(6.0), torch.tensor(2.0), stage1_payload)
    sigma_gtx = _sample_seq_halfnormal('sigma_GTX', torch.tensor(2.0), stage1_payload)
    mu_cl     = _sample_seq_normal('mu_CL', torch.tensor(3.0), torch.tensor(2.5), stage1_payload)
    sigma_cl  = _sample_seq_halfnormal('sigma_CL', torch.tensor(2.5), stage1_payload)
    mu_rcs    = _sample_seq_normal('mu_RCS', torch.tensor(-1.0), torch.tensor(5.0), stage1_payload)
    sigma_rcs = _sample_seq_halfnormal('sigma_RCS', torch.tensor(5.0), stage1_payload)

    rcs_loc, rcs_sd = _expand_stats_or_fallback('RCS_tag', T, -1.0, 5.0, stage1_payload)
    gtx_loc, gtx_sd = _expand_stats_or_fallback('G_TX', TXA, 6.0, 2.0, stage1_payload)
    ctx_loc, ctx_sd = _expand_stats_or_fallback('C_TX', TXA, 3.0, 2.5, stage1_payload)
    with pyro.plate('tag_plate', T):
        RCS_tag = pyro.sample('RCS_tag', dist.Normal(rcs_loc, rcs_sd))
    with pyro.plate('tx_ant_plate', TXA):
        G_TX = pyro.sample('G_TX', dist.Normal(gtx_loc, gtx_sd))
        C_TX = pyro.sample('C_TX', dist.Normal(ctx_loc, ctx_sd))
    with pyro.plate('rx_ant_plate', RXA):
        if tie_rx_to_tx:
            _ = G_TX; _ = C_TX
        else:
            mu_grx = pyro.sample('mu_GRX', dist.Normal(torch.tensor(6.0), torch.tensor(2.0)))
            sigma_grx = pyro.sample('sigma_GRX', dist.HalfNormal(torch.tensor(2.0)))
            pyro.sample('G_RX', dist.Normal(mu_grx, sigma_grx))
            pyro.sample('C_RX', dist.Normal(mu_cl, sigma_cl))

    sigma0_default = torch.tensor(float(rssi_resolution_db)/np.sqrt(12.0*max(int(replica_M),1)))
    sigma_rx = _sample_seq_halfnormal('sigma_rx', sigma0_default, stage1_payload)

    if learn_rssi_offset:
        a_loc, a_sd = _expand_stats_or_fallback('alpha_rx', RXA, 0.0, 1.0, stage1_payload)
        with pyro.plate('rx_cal_plate', RXA):
            alpha_rx = pyro.sample('alpha_rx', dist.Normal(a_loc, a_sd))
    else:
        alpha_rx = torch.zeros(RXA)

    k = pyro.sample('k', dist.HalfNormal(torch.tensor(0.8)))
    p = pyro.sample('p_minus_1', dist.HalfNormal(torch.tensor(1.0))) + 1.0
    pyro.deterministic('p', p)

    with pyro.plate('data_plate', N):
        P_TX_true = pyro.sample('P_TX', dist.Normal(ptx_meas, torch.tensor(1.0)))
        gtx = G_TX.index_select(0, tx_idx); clt = C_TX.index_select(0, tx_idx); rcs = RCS_tag.index_select(0, tag_idx)
        da = delta_alpha_from_vwc(vwc_obs, k, p, phi=phi)
        pyro.deterministic('delta_alpha_vwc', da)
        mu = mu_wet_predictor(P_TX_true, gtx, clt, rcs, D, lam, beta, lpol, alpha_dry, da, depth)
        if learn_rssi_offset: mu = mu + alpha_rx.index_select(0, rx_idx)
        sigma_total = torch.sqrt(sigma_rx**2 + sigma_emp**2) if sigma_emp is not None else sigma_rx
        pyro.sample('y', dist.Normal(mu, sigma_total), obs=y_rssi)

# ------------------------------------------------------------ TRAINING CORE -------------------------------------------------------- #
def _build_stage2_model_closure(tensors, *, stage1_payload, phi=DEFAULT_PHI, tie_rx_to_tx=True, learn_rssi_offset=False,
                                rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB, replica_M=1):
    (y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T) = tensors
    def _model():
        return model_stage2_wet_calibration(y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T,
                                            stage1_payload=stage1_payload, phi=phi, tie_rx_to_tx=tie_rx_to_tx,
                                            learn_rssi_offset=learn_rssi_offset, rssi_resolution_db=rssi_resolution_db,
                                            replica_M=replica_M)
    return _model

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

def fit_stage2_wet_calibration(df, *, stage1_payload, phi=DEFAULT_PHI, total_steps=6000, lr=5e-3, seed=0,
                               tie_rx_to_tx=True, learn_rssi_offset=False, force_monostatic=False, keep_only_ant=None,
                               require_tx_eq_rx=False, clear_params=True, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB,
                               replica_M=1, training_scheme='three_phase', verbose=True):
    if clear_params:
        pyro.set_rng_seed(seed); pyro.clear_param_store()
    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)
    s1map = stage1_payload.get('mapping', {})
    tx_map, rx_map, tag_map = s1map.get('tx'), s1map.get('rx'), s1map.get('tag')
    y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta = make_tensors_wet(df_use, tx_map, rx_map, tag_map, force_monostatic)
    tensors = (y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)
    model_closure = _build_stage2_model_closure(tensors, stage1_payload=stage1_payload, phi=phi, tie_rx_to_tx=tie_rx_to_tx,
                                                learn_rssi_offset=learn_rssi_offset, rssi_resolution_db=rssi_resolution_db, replica_M=replica_M)
    guide = AutoNormal(model_closure)
    if training_scheme=='single': schedule=[{'name':'single','steps':int(total_steps),'lr':float(lr)}]
    else:
        sch = default_training_scheme(total_steps)
        schedule=[{'name':'warmup','steps':sch[0]['steps'],'lr':2.0*lr},{'name':'main_fit','steps':sch[1]['steps'],'lr':lr},{'name':'fine_tune','steps':sch[2]['steps'],'lr':0.4*lr}]
    all_losses=[]; phase_ranges=[]; g0=0
    for ph in schedule:
        if verbose:
            print('\n'+'-'*120); print(f"Starting phase: {ph['name']} | steps={ph['steps']} | lr={ph['lr']}"); print('-'*120)
        lph = _run_svi_phase(model_closure, guide, steps=ph['steps'], lr=ph['lr'], verbose=verbose, phase_name=ph['name'])
        all_losses.extend(lph); phase_ranges.append({'name':ph['name'],'start_step':g0+1,'end_step':g0+len(lph),'lr':ph['lr'],'steps':ph['steps']}); g0 += len(lph)
    mapping = dict(tx=meta['tx_map'], rx=meta['rx_map'], tag=meta['tag_map'], tag_key=meta['tag_key'], vwc_col=meta['vwc_col'],
                   TXA=meta['TXA'], RXA=meta['RXA'], T=meta['T'], monostatic=meta['monostatic'], keep_only_ant=keep_only_ant,
                   require_tx_eq_rx=require_tx_eq_rx, force_monostatic=force_monostatic, rssi_resolution_db=float(rssi_resolution_db),
                   replica_M=int(replica_M), phi=float(phi), model='stage2_wet_calibration_eq11_eq13_sequential',
                   learn_rssi_offset=bool(learn_rssi_offset), tie_rx_to_tx=bool(tie_rx_to_tx), training_scheme=training_scheme)
    train_info = dict(losses=all_losses, schedule=schedule, phase_ranges=phase_ranges, total_steps=len(all_losses), final_loss=(all_losses[-1] if all_losses else None))
    return guide, mapping, tensors, train_info

# ------------------------------------------------------- POSTERIOR / PREDICTIVE TOOLS --------------------------------------------- #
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

@torch.no_grad()
def posterior_predictive_stage2_wet(df, guide, mapping, *, ns=500):
    df_use = _filter_df_for_antenna(df, mapping.get('keep_only_ant'), mapping.get('force_monostatic',False), mapping.get('require_tx_eq_rx',False))
    y, ptx, lam, D, depth, vwc_obs, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors_wet(df_use, mapping['tx'], mapping['rx'], mapping['tag'], mapping.get('force_monostatic',False))
    phi = mapping.get('phi', DEFAULT_PHI)
    y_s=[]; mu_s=[]; da_s=[]
    for _ in range(int(ns)):
        tr = poutine.trace(guide).get_trace()
        beta = tr.nodes['beta']['value']; lpol = tr.nodes['L_pol']['value']; alpha_dry = tr.nodes['alpha_dry']['value']; sigma_rx = tr.nodes['sigma_rx']['value']
        k = tr.nodes['k']['value']; p = tr.nodes['p']['value'] if 'p' in tr.nodes else tr.nodes['p_minus_1']['value'] + 1.0
        G_TX = tr.nodes['G_TX']['value']; C_TX = tr.nodes['C_TX']['value']; RCS = tr.nodes['RCS_tag']['value']
        gtx = G_TX.index_select(0, tx_idx); clt = C_TX.index_select(0, tx_idx); rcs = RCS.index_select(0, tag_idx)
        da = delta_alpha_from_vwc(vwc_obs, k, p, phi=phi)
        mu = mu_wet_predictor(ptx, gtx, clt, rcs, D, lam, beta, lpol, alpha_dry, da, depth)
        if mapping.get('learn_rssi_offset',False) and ('alpha_rx' in tr.nodes):
            mu = mu + tr.nodes['alpha_rx']['value'].index_select(0, rx_idx)
        sigma_total = torch.sqrt(sigma_rx**2 + sigma_emp**2) if sigma_emp is not None else sigma_rx
        y_draw = dist.Normal(mu, sigma_total).sample()
        da_s.append(da); mu_s.append(mu); y_s.append(y_draw)
    da_stack = torch.stack(da_s,0); mu_stack = torch.stack(mu_s,0); y_stack = torch.stack(y_s,0)
    def _mean_ci(stack):
        return stack.mean(0), torch.quantile(stack,0.025,0), torch.quantile(stack,0.975,0)
    da_mean, da_lo, da_hi = _mean_ci(da_stack)
    mu_mean, mu_lo, mu_hi = _mean_ci(mu_stack)
    y_mean, y_lo, y_hi = _mean_ci(y_stack)
    return {'df_use':df_use,'tensors':(y,ptx,lam,D,depth,vwc_obs,sigma_emp,tx_idx,TXA,rx_idx,RXA,tag_idx,T),
            'delta_alpha_mean':da_mean,'delta_alpha_lo':da_lo,'delta_alpha_hi':da_hi,'delta_alpha_stack':da_stack,
            'mu_mean':mu_mean,'mu_lo':mu_lo,'mu_hi':mu_hi,'mu_stack':mu_stack,'y_mean':y_mean,'y_lo':y_lo,'y_hi':y_hi,'y_stack':y_stack}

def validation_metrics(y_true, y_mean, y_lo, y_hi):
    yt=y_true.detach().cpu().numpy(); ym=y_mean.detach().cpu().numpy(); yl=y_lo.detach().cpu().numpy(); yh=y_hi.detach().cpu().numpy(); resid=yt-ym
    return {'MAE':float(np.mean(np.abs(resid))),'RMSE':float(np.sqrt(np.mean(resid**2))),'PICP_95':float(np.mean((yt>=yl)&(yt<=yh)))}

# --------------------------------------------------------- EXPORT HELPERS ---------------------------------------------------------- #
def save_posterior_for_next_stage(path, *, guide, mapping, model_closure, num_samples=5000, site_names=None):
    if site_names is None:
        site_names=['k','p','p_minus_1','beta','L_pol','alpha_dry','sigma_rx','mu_GTX','sigma_GTX','mu_CL','sigma_CL','mu_RCS','sigma_RCS','G_TX','C_TX','RCS_tag','alpha_rx']
    payload={'posterior':posterior_summary(guide, model_closure, tuple(), num_samples=num_samples, site_names=site_names, device='cpu'),
             'mapping':mapping,'site_names':site_names,'num_samples':int(num_samples)}
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); torch.save(payload, path); return str(path)

def export_posterior_samples_npz(path, *, guide, model_closure, num_samples=10000, site_names=None):
    samples = Predictive(model_closure, guide=guide, num_samples=int(num_samples), return_sites=site_names)()
    out={k:v.detach().cpu().numpy() for k,v in samples.items() if site_names is None or k in site_names}
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(path, **out); return str(path)

def _savefig(path, dpi=180):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); plt.tight_layout(); plt.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close()

def plot_training_curve(losses, out_path, phase_ranges=None, smoothing_window=100):
    if not losses: return
    x=np.arange(1,len(losses)+1); y=np.asarray(losses,float); plt.figure(figsize=(9,4.8)); plt.plot(x,y,linewidth=1.0,alpha=0.35,label='ELBO loss (raw)')
    w=max(1,int(smoothing_window))
    if len(y)>=w and w>1:
        ys=np.convolve(y,np.ones(w)/w,mode='valid'); xs=np.arange(w,len(y)+1); plt.plot(xs,ys,linewidth=2.0,label=f'Moving average (w={w})')
    if phase_ranges:
        ymin=float(np.nanmin(y))
        for ph in phase_ranges:
            if ph['start_step']>1: plt.axvline(ph['start_step'], linestyle='--', linewidth=1.0, alpha=0.45)
            plt.text(ph['start_step'], ymin, ph['name'], rotation=90, fontsize=8, va='bottom', ha='left')
    plt.xlabel('SVI step'); plt.ylabel('ELBO loss'); plt.title('Stage-2 wet calibration training curve'); plt.grid(True,alpha=0.25); plt.legend(); _savefig(out_path)

def plot_posterior_predictive_vs_distance(ppc, out_path, color_by=None, max_points_scatter=4000):
    df_use=ppc['df_use']; y_true=ppc['tensors'][0].detach().cpu().numpy(); D=ppc['tensors'][3].detach().cpu().numpy()
    y_mean=ppc['y_mean'].detach().cpu().numpy(); y_lo=ppc['y_lo'].detach().cpu().numpy(); y_hi=ppc['y_hi'].detach().cpu().numpy()
    mu_mean=ppc['mu_mean'].detach().cpu().numpy(); mu_lo=ppc['mu_lo'].detach().cpu().numpy(); mu_hi=ppc['mu_hi'].detach().cpu().numpy()
    idx=np.argsort(D); Ds=D[idx]
    n=len(D); ii=np.linspace(0,n-1,min(n,max_points_scatter)).astype(int)
    plt.figure(figsize=(9.5,5.6))
    if color_by and color_by in df_use.columns: plt.scatter(D[ii], y_true[ii], c=df_use[color_by].values[ii], s=10, alpha=0.35, label=f'Observed RSSI (colored by {color_by})')
    else: plt.scatter(D[ii], y_true[ii], s=10, alpha=0.35, label='Observed RSSI')
    plt.fill_between(Ds, y_lo[idx], y_hi[idx], alpha=0.18, label='Posterior predictive 95% CI (RSSI)'); plt.plot(Ds,y_mean[idx],linewidth=2.0,label='Posterior predictive mean (RSSI)')
    plt.fill_between(Ds, mu_lo[idx], mu_hi[idx], alpha=0.12, label='Posterior 95% CI (mu_wet)'); plt.plot(Ds,mu_mean[idx],linewidth=1.6,linestyle='--',label='Posterior mean (mu_wet)')
    plt.xlabel('Distance D [m]'); plt.ylabel('RSSI [dBm]'); plt.title('Posterior predictive check: RSSI vs distance (wet calibration)'); plt.grid(True,alpha=0.25); plt.legend(fontsize=9); _savefig(out_path)

def plot_residuals_vs_distance(ppc, out_path):
    y=ppc['tensors'][0].detach().cpu().numpy(); D=ppc['tensors'][3].detach().cpu().numpy(); yp=ppc['y_mean'].detach().cpu().numpy(); r=y-yp
    plt.figure(figsize=(9,4.8)); plt.scatter(D,r,s=10,alpha=0.35); plt.axhline(0.0, linestyle='--', linewidth=1.2)
    plt.xlabel('Distance D [m]'); plt.ylabel('Residual [dB] = RSSI_obs - RSSI_pred_mean'); plt.title('Residuals vs distance (wet calibration)'); plt.grid(True,alpha=0.25); _savefig(out_path)

def plot_delta_alpha_vs_vwc(ppc, out_path, max_points_scatter=4000):
    v=ppc['tensors'][5].detach().cpu().numpy(); m=ppc['delta_alpha_mean'].detach().cpu().numpy(); l=ppc['delta_alpha_lo'].detach().cpu().numpy(); h=ppc['delta_alpha_hi'].detach().cpu().numpy()
    idx=np.argsort(v); vs=v[idx]; ms=m[idx]; ls=l[idx]; hs=h[idx]; n=len(v); ii=np.linspace(0,n-1,min(n,max_points_scatter)).astype(int)
    plt.figure(figsize=(9,5.2)); plt.scatter(v[ii],m[ii],s=10,alpha=0.35,label='Posterior mean per sample'); plt.fill_between(vs,ls,hs,alpha=0.18,label='95% credible band'); plt.plot(vs,ms,linewidth=2.0,label='DeltaAlpha(VWC) posterior mean')
    plt.xlabel('Observed VWC (fraction)'); plt.ylabel(r'$\\Delta \\alpha (VWC)$ [Np/m]'); plt.title(r'Moisture-induced attenuation increment: $\\Delta \\alpha (VWC)$'); plt.grid(True,alpha=0.25); plt.legend(); _savefig(out_path)

def plot_posterior_histograms(samples_np, out_dir, max_hist_sites=30, max_vector_elements_per_site=8):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); plotted=0
    for site, vals in samples_np.items():
        if plotted>=max_hist_sites: break
        arr=np.asarray(vals)
        if arr.ndim==1:
            plt.figure(figsize=(6,4)); plt.hist(arr,bins=50,alpha=0.85,density=True); plt.xlabel(site); plt.ylabel('Density'); plt.title(f'Posterior samples: {site}'); plt.grid(True,alpha=0.25); _savefig(out_dir/f'{site}.png'); plotted+=1; continue
        ns=arr.shape[0]; elem_prod=int(np.prod(arr.shape[1:])) if arr.ndim>1 else 1
        if elem_prod==1:
            x=arr.reshape(ns); plt.figure(figsize=(6,4)); plt.hist(x,bins=50,alpha=0.85,density=True); plt.xlabel(site); plt.ylabel('Density'); plt.title(f'Posterior samples: {site}'); plt.grid(True,alpha=0.25); _savefig(out_dir/f'{site}.png'); plotted+=1; continue
        k=min(max_vector_elements_per_site, elem_prod); flat=arr.reshape(ns,-1); plt.figure(figsize=(7.5,4.8))
        for j in range(k): plt.hist(flat[:,j], bins=40, alpha=0.35, density=True, label=f'{site}[{j}]')
        plt.xlabel(site); plt.ylabel('Density'); plt.title(f'Posterior samples (first {k} components): {site}');
        if k<=6: plt.legend(fontsize=8)
        plt.grid(True,alpha=0.25); _savefig(out_dir/f'{site}.png'); plotted+=1

def plot_posterior_summary_errorbars(samples_np, out_path):
    rows=[]
    for site, vals in samples_np.items():
        arr=np.asarray(vals)
        if arr.ndim>=2 and np.prod(arr.shape[1:])!=1: continue
        x=arr.reshape(arr.shape[0]) if arr.ndim>=1 else np.asarray([arr]); rows.append((site,float(np.mean(x)),float(np.std(x))))
    if not rows: return
    names=[r[0] for r in rows]; means=np.array([r[1] for r in rows]); stds=np.array([r[2] for r in rows]); y=np.arange(len(names))
    plt.figure(figsize=(8.5,max(4.0,0.42*len(names)+1.2))); plt.errorbar(means,y,xerr=2.0*stds,fmt='o',capsize=3); plt.yticks(y,names)
    plt.xlabel(r'Posterior mean $\pm $ 2 $\sigma$'); plt.ylabel('Parameter'); plt.title('Posterior summary (scalar/global parameters)'); plt.grid(True,axis='x',alpha=0.25); _savefig(out_path)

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
    df_use = ppc['df_use'].copy(); y=ppc['tensors'][0].detach().cpu().numpy(); D=ppc['tensors'][3].detach().cpu().numpy(); depth=ppc['tensors'][4].detach().cpu().numpy(); vwc=ppc['tensors'][5].detach().cpu().numpy()
    dm=ppc['delta_alpha_mean'].detach().cpu().numpy(); dl=ppc['delta_alpha_lo'].detach().cpu().numpy(); dh=ppc['delta_alpha_hi'].detach().cpu().numpy(); phi=float(mapping.get('phi',DEFAULT_PHI))
    out=pd.DataFrame({'rssi_obs_dbm':y,'distance_m':D,'depth_m':depth,'vwc_obs':vwc,'saturation_ratio':np.clip(vwc/max(phi,EPS),0.0,1.0),'delta_alpha_mean_np_per_m':dm,'delta_alpha_ci95_lo_np_per_m':dl,'delta_alpha_ci95_hi_np_per_m':dh})
    for c in ['EPC','tag_name','antenna','tx_ant','rx_ant','source_file', mapping.get('vwc_col','vwc')]:
        if isinstance(c,str) and c in df_use.columns and c not in out.columns: out[c]=df_use[c].values
    path_csv=Path(path_csv); path_csv.parent.mkdir(parents=True, exist_ok=True); out.to_csv(path_csv,index=False); return str(path_csv)

# ------------------------------------------------------- CLI FLAG DOCUMENTATION ---------------------------------------------------- #
def get_cli_flag_guide_text():
    return textwrap.dedent(f"""
    Stage-2 Wet Calibration Script (Sequential Bayes) - Flags Guide
    ============================================================
    Required:
      --stage1_posterior PATH
      and one wet-data mode: --csv PATH  OR  --data_dir PATH

    Wet labels:
      VWC label column auto-detected among: vwc, VWC, vwc_frac, vwc_gt, vwc_label, ...

    Data import:
      --csv PATH
      --data_dir PATH
      --csv_pattern PATTERN [default: *.csv]
      --csv_recursive
      --no_source_file_col

    Output/docs:
      --out_dir PATH [default: artifacts_stage2_wet]
      --write_flags_md

    Physics:
      --phi FLOAT [default: {DEFAULT_PHI}]  (DeltaAlpha(VWC)=k*(VWC/phi)^p)

    Training:
      --steps INT [default: 6000]
      --lr FLOAT [default: 5e-3]
      --training_scheme {{single,three_phase}} [default: three_phase]
      --seed INT [default: 0]
      --quiet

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
      python full_regression_stage2_wet_sequential.py \\
        --stage1_posterior ./artifacts_stage1/posterior_stage1_dry.pt \\
        --data_dir ./data/wet_runs --csv_pattern "*wet*.csv" --csv_recursive \\
        --out_dir ./artifacts_stage2_wet --phi 0.45 --steps 8000 --lr 5e-3 \\
        --replica_M 16 --ppc_samples 1000 --write_flags_md
    """).strip()+'\n'

def write_cli_flag_guide_markdown(out_path):
    out_path=Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True); out_path.write_text('```text\\n'+get_cli_flag_guide_text()+'```\\n', encoding='utf-8')

# --------------------------------------------------------------- CLI -------------------------------------------------------------- #
def _parse_args():
    p = argparse.ArgumentParser(description='Stage-2 wet calibration (sequential Bayes from Stage-1 dry posterior) with plots + DeltaAlpha(VWC) export.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--stage1_posterior', type=str, required=True, help='Path to Stage-1 posterior summary (.pt).')
    p.add_argument('--csv', type=str, default=None, help='Single wet calibration CSV.')
    p.add_argument('--data_dir', type=str, default=None, help='Folder with wet calibration CSVs to concatenate.')
    p.add_argument('--csv_pattern', type=str, default='*.csv', help='Glob pattern for --data_dir.')
    p.add_argument('--csv_recursive', action='store_true', help='Recursively search subfolders for CSVs.')
    p.add_argument('--no_source_file_col', action='store_true', help='Do not add source_file column.')
    p.add_argument('--out_dir', type=str, default='artifacts_stage2_wet', help='Output directory.')
    p.add_argument('--write_flags_md', action='store_true', help='Write execution flag guide markdown file.')
    p.add_argument('--phi', type=float, default=DEFAULT_PHI, help='Soil porosity phi used in DeltaAlpha(VWC)=k*(VWC/phi)^p.')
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
    args = p.parse_args()
    if args.csv is None and args.data_dir is None: p.error('You must provide either --csv or --data_dir for wet calibration data.')
    return args

# ---------------------------------------------------------------- MAIN ------------------------------------------------------------- #
def main():
    args = _parse_args(); verbose = not args.quiet
    out_dir = Path(args.out_dir); figs_dir = out_dir/'figures'; post_dir = figs_dir/'posterior_histograms'; out_dir.mkdir(parents=True, exist_ok=True); figs_dir.mkdir(parents=True, exist_ok=True)
    if args.write_flags_md:
        write_cli_flag_guide_markdown(out_dir/'EXECUTION_FLAGS.md')
        if verbose: print(f"[OK] Wrote CLI flag guide to: {out_dir/'EXECUTION_FLAGS.md'}")
    stage1_payload = load_stage1_posterior(args.stage1_posterior, verbose=verbose); stage1_payload['source_path']=str(Path(args.stage1_posterior).resolve())
    df = load_experiment_dataframe(csv=args.csv, data_dir=args.data_dir, pattern=args.csv_pattern, recursive=args.csv_recursive, include_filename_col=(not args.no_source_file_col), verbose=verbose)
    if verbose:
        print(f"[INFO] DataFrame shape: {df.shape}"); print(f"[INFO] Columns: {list(df.columns)}")
    guide, mapping, tensors, train_info = fit_stage2_wet_calibration(df, stage1_payload=stage1_payload, phi=args.phi, total_steps=args.steps, lr=args.lr, seed=args.seed,
                                                                    tie_rx_to_tx=True, learn_rssi_offset=args.learn_rssi_offset, force_monostatic=args.force_monostatic,
                                                                    keep_only_ant=args.keep_only_ant, require_tx_eq_rx=args.require_tx_eq_rx, rssi_resolution_db=args.rssi_resolution_db,
                                                                    replica_M=args.replica_M, training_scheme=args.training_scheme, verbose=verbose)
    model_closure = _build_stage2_model_closure(tensors, stage1_payload=stage1_payload, phi=args.phi, tie_rx_to_tx=True, learn_rssi_offset=args.learn_rssi_offset,
                                                rssi_resolution_db=args.rssi_resolution_db, replica_M=args.replica_M)
    post_pt = out_dir/'posterior_stage2_wet_calibration.pt'
    save_posterior_for_next_stage(post_pt, guide=guide, mapping=mapping, model_closure=model_closure, num_samples=args.posterior_samples)
    samples_npz = out_dir/'posterior_stage2_wet_calibration_samples.npz'
    export_sites = ['k','p','p_minus_1','beta','L_pol','alpha_dry','sigma_rx','mu_GTX','sigma_GTX','mu_CL','sigma_CL','mu_RCS','sigma_RCS','G_TX','C_TX','RCS_tag','alpha_rx']
    export_posterior_samples_npz(samples_npz, guide=guide, model_closure=model_closure, num_samples=max(args.posterior_samples,4000), site_names=export_sites)
    pyro.get_param_store().save(str(out_dir/'pyro_param_store_stage2.pt'))
    ppc = posterior_predictive_stage2_wet(df=df, guide=guide, mapping=mapping, ns=args.ppc_samples)
    metrics = validation_metrics(ppc['tensors'][0], ppc['y_mean'], ppc['y_lo'], ppc['y_hi'])
    delta_alpha_csv = out_dir/'delta_alpha_vwc_outputs.csv'; export_delta_alpha_outputs(delta_alpha_csv, ppc, mapping)
    post_summ = posterior_summary(guide, model_closure, tuple(), num_samples=min(args.posterior_samples,4000), site_names=export_sites, device='cpu')
    da_mean = ppc['delta_alpha_mean'].detach().cpu().numpy(); da_lo = ppc['delta_alpha_lo'].detach().cpu().numpy(); da_hi = ppc['delta_alpha_hi'].detach().cpu().numpy(); vwc_obs = ppc['tensors'][5].detach().cpu().numpy()
    run_summary = {'args':vars(args),'mapping':mapping,'train_info':train_info,'metrics_train_set_ppc':metrics,'posterior_summary':post_summ,
                   'delta_alpha_vwc_summary':{'n_samples':int(len(da_mean)),'delta_alpha_mean_global_mean_np_per_m':float(np.mean(da_mean)),'delta_alpha_mean_global_std_np_per_m':float(np.std(da_mean)),'delta_alpha_ci95_avg_width_np_per_m':float(np.mean(da_hi-da_lo)),'vwc_range_minmax':[float(np.min(vwc_obs)), float(np.max(vwc_obs))]},
                   'data_summary':{'n_rows_total':int(df.shape[0]),'n_rows_used_after_filter':int(ppc['df_use'].shape[0]),'columns':list(df.columns),'vwc_label_column':mapping.get('vwc_col',None)},
                   'sequential_prior_source':str(Path(args.stage1_posterior).resolve())}
    save_json(out_dir/'run_summary_stage2_wet.json', run_summary)
    if not args.skip_plots:
        plot_training_curve(train_info['losses'], figs_dir/'training_curve_elbo.png', phase_ranges=train_info.get('phase_ranges'))
        plot_posterior_predictive_vs_distance(ppc, figs_dir/'posterior_predictive_rssi_vs_distance.png', color_by=args.ppc_color_by)
        plot_residuals_vs_distance(ppc, figs_dir/'residuals_vs_distance.png')
        plot_delta_alpha_vs_vwc(ppc, figs_dir/'delta_alpha_vs_vwc.png')
        post_samples = sample_posterior_sites(guide, model_closure, num_samples=min(max(args.posterior_samples,2500),8000), site_names=export_sites)
        post_samples_np = {k:v.numpy() for k,v in post_samples.items()}
        plot_posterior_histograms(post_samples_np, post_dir)
        plot_posterior_summary_errorbars(post_samples_np, figs_dir/'posterior_summary_scalar_params.png')
    print('\n'+'='*132)
    print('[DONE] Stage-2 wet calibration (sequential Bayes) completed.')
    print(f'       Stage-1 prior used     : {args.stage1_posterior}')
    print(f'       Stage-2 posterior      : {post_pt}')
    print(f'       Raw posterior samples  : {samples_npz}')
    print(f'       DeltaAlpha(VWC) CSV    : {delta_alpha_csv}')
    print(f"       Run summary            : {out_dir/'run_summary_stage2_wet.json'}")
    if not args.skip_plots: print(f'       Figures                : {figs_dir}')
    print('='*132)

if __name__ == '__main__':
    main()