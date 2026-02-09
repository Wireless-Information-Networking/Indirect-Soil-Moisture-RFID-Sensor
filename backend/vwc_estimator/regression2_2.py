# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Bayesian Friis-like two-way (backscatter) model for RFID with monostatic default (same antenna acts as TX and RX). It corresponds   #
# to a probabilistic model that captures the relationship between RSSI measurements and various factors such as transmit power,       #
# antenna gains, cable losses, tag radar cross-section (RCS), and distance. The model incorporates uncertainty through the use of     #
# probabilistic distributions, allowing for robust inference of the underlying parameters. It supports both monostatic and bistatic   #
# configurations, with options to tie RX antenna parameters to TX antenna parameters for monostatic setups. The model is implemented  #
# using the Pyro probabilistic programming framework, enabling efficient variational inference for parameter estimation.              #
# =================================================================================================================================== #



# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import torch                                    # PyTorch: tensor computing library.                                                  #
import pyro                                     # Probabilistic programming library built on PyTorch.                                 #
import pandas               as     pd           # Data manipulation library.                                                          #
import numpy                as     np           # Numerical computing library.                                                        #
import pyro.distributions   as     dist         # Probabilistic distributions (Normal, StudentT, etc.).                               #
import pyro.poutine         as     poutine      # Pyro's effect handling library (for tracing, etc.).                                 #
from   pathlib              import Path         # For handling filesystem paths.                                                      #
from   pyro.infer           import SVI          # Stochastic Variational Inference engine.                                            #
from   pyro.infer           import Trace_ELBO   # Stochastic Variational Inference with ELBO loss.                                    #
from   pyro.infer           import Predictive   # For prior/posterior predictive sampling.                                            #
from   pyro.optim           import ClippedAdam  # Adam Optimizer with gradient clipping support.                                      #                       
from   pyro.infer.autoguide import AutoNormal   # AutoNormal guide for variational inference.                                         #
# =================================================================================================================================== #



# =================================================================================================================================== #
# ----------------------------------------------------------- CONFIGURATION --------------------------------------------------------- #
EPS = 1e-6 # Small constant to prevent log(0) or division by zero.                                                                    #
# =================================================================================================================================== #



# =================================================================================================================================== #
# ---------------------------------------------------------- REGRESSION MODEL ------------------------------------------------------- #
def _filter_df_for_antenna(df, keep_only_ant=None, force_monostatic=False, require_tx_eq_rx=False):
    """
    Filtering helper function that returns a filtered dataframe containing only rows
    corresponding to a specific antenna (keep_only_ant).

    Parameters:
        - df               [pd.DataFrame] : Input dataframe containing measurement data.
        - keep_only_ant    [int or None]  : Antenna identifier to filter by.
        - force_monostatic [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
        - require_tx_eq_rx [bool]         : If True and in bistatic mode, also requires tx_ant == keep_only_ant.

    Returns:
        - pd.DataFrame : Filtered dataframe containing only rows for the specified antenna.
    """
    if keep_only_ant is None:
        return df.copy()

    df2 = df.copy()

    if force_monostatic or (('antenna' in df2.columns) and ('rx_ant' not in df2.columns)):
        df2 = df2[df2['antenna'] == keep_only_ant]
    else:
        df2 = df2[df2['rx_ant'] == keep_only_ant]
        if require_tx_eq_rx and ('tx_ant' in df2.columns):
            df2 = df2[df2['tx_ant'] == keep_only_ant]

    if df2.empty:
        raise ValueError(f"No rows remain after filtering for antenna={keep_only_ant}.")
    return df2


def make_tensors(df, tx_map=None, rx_map=None, tag_map=None, force_monostatic=False):
    """
    Data preparation function to convert dataframe columns into tensors.

    Parameters:
        - df               [pd.DataFrame] : Input dataframe containing measurement data.
        - tx_map           [dict or None] : Optional mapping from TX antenna IDs to indices.
        - rx_map           [dict or None] : Optional mapping from RX antenna IDs to indices.
        - tag_map          [dict or None] : Optional mapping from tag IDs to indices.
        - force_monostatic [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
    Returns:
        - y_rssi        [torch.Tensor] : Tensor of RSSI measurements.
        - ptx_meas      [torch.Tensor] : Tensor of measured transmit powers (dBm).
        - lam           [torch.Tensor] : Tensor of wavelengths (meters).
        - R             [torch.Tensor] : Tensor of distances (meters).
        - tx_idx        [torch.Tensor] : Tensor of TX antenna indices.
        - TXA           [int]          : Number of unique TX antennas.
        - rx_idx        [torch.Tensor] : Tensor of RX antenna indices.
        - RXA           [int]          : Number of unique RX antennas.
        - tag_idx       [torch.Tensor] : Tensor of tag indices.
        - T             [int]          : Number of unique tags.
        - meta          [dict]         : Metadata including mappings and counts.
    """
    y_rssi   = torch.tensor(df['rssi'].values,      dtype=torch.float32)
    ptx_meas = torch.tensor(df['power_dbm'].values, dtype=torch.float32)
    lam      = torch.tensor(df['lambda'].values,    dtype=torch.float32)
    R        = torch.tensor(df['distance'].values,  dtype=torch.float32).clamp_min(EPS)

    sigma_emp = None
    if "sigma_obs_emp" in df.columns:
        sigma_emp = torch.tensor(df["sigma_obs_emp"].values, dtype=torch.float32).clamp_min(1e-4)


    monostatic = force_monostatic or (('antenna' in df.columns) and ('tx_ant' not in df.columns) and ('rx_ant' not in df.columns))

    if monostatic:
        col = 'antenna'
        if tx_map is None:
            ant_cat = pd.Categorical(df[col])
            ant_idx = torch.tensor(ant_cat.codes, dtype=torch.long)
            A = len(ant_cat.categories)
            tx_map = {c:i for i,c in enumerate(ant_cat.categories)}
        else:
            ant_idx = torch.tensor([tx_map[a] for a in df[col]], dtype=torch.long)
            A       = len(set(tx_map.values()))

        tx_idx, rx_idx = ant_idx, ant_idx
        TXA,    RXA    = A, A
        tx_map_out     = tx_map
        rx_map_out     = tx_map
    else:
        # Bistatic mode
        # TX antenna
        if tx_map is None:
            tx_cat     = pd.Categorical(df["tx_ant"])
            tx_idx     = torch.tensor(tx_cat.codes, dtype=torch.long)
            TXA        = len(tx_cat.categories)
            tx_map_out = {c:i for i,c in enumerate(tx_cat.categories)}
        else:
            tx_idx     = torch.tensor([tx_map[a] for a in df["tx_ant"]], dtype=torch.long)
            TXA        = len(set(tx_map.values()))
            tx_map_out = tx_map
        # RX antenna
        if rx_map is None:
            rx_cat     = pd.Categorical(df["rx_ant"])
            rx_idx     = torch.tensor(rx_cat.codes, dtype=torch.long)
            RXA        = len(rx_cat.categories)
            rx_map_out = {c:i for i,c in enumerate(rx_cat.categories)}
        else:
            rx_idx     = torch.tensor([rx_map[a] for a in df["rx_ant"]], dtype=torch.long)
            RXA        = len(set(rx_map.values()))
            rx_map_out = rx_map

    # Tag index
    tag_key = "EPC" if "EPC" in df.columns else "tag_name"
    if tag_map is None:
        tg_cat      = pd.Categorical(df[tag_key])
        tag_idx     = torch.tensor(tg_cat.codes, dtype=torch.long)
        T           = len(tg_cat.categories)
        tag_map_out = {c:i for i,c in enumerate(tg_cat.categories)}
    else:
        tag_idx     = torch.tensor([tag_map[t] for t in df[tag_key]], dtype=torch.long)
        T           = len(set(tag_map.values()))
        tag_map_out = tag_map

    meta = dict(monostatic=monostatic, TXA=TXA, RXA=RXA, T=T, tx_map=tx_map_out, rx_map=rx_map_out, tag_map=tag_map_out)

    return y_rssi, ptx_meas, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta


def model(y_rssi, ptx_meas, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, tie_rx_to_tx=True, learn_rssi_offset=True, heteroscedastic=True):
    """
    Probabilistic model for two-way Friis backscatter with path-loss exponent on distance.

    Parameters:
        - y_rssi            [torch.Tensor] : Tensor of RSSI measurements.
        - ptx_meas          [torch.Tensor] : Tensor of measured transmit powers (dBm).
        - lam               [torch.Tensor] : Tensor of wavelengths (meters).
        - R                 [torch.Tensor] : Tensor of distances (meters).
        - tx_idx            [torch.Tensor] : Tensor of TX antenna indices.
        - TXA               [int]          : Number of unique TX antennas.
        - rx_idx            [torch.Tensor] : Tensor of RX antenna indices.
        - RXA               [int]          : Number of unique RX antennas.
        - tag_idx           [torch.Tensor] : Tensor of tag indices.
        - T                 [int]          : Number of unique tags.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - heteroscedastic   [bool]         : If True, use distance-dependent noise model.
    
    Returns:
        - None : The function defines the probabilistic model using Pyro's sampling primitives.
    """
    N = ptx_meas.shape[0] # Number of measurements

    # Antenna gains [dBi]
    mu_gtx    = pyro.sample("mu_GTX",    dist.Normal(torch.tensor(6.0), torch.tensor(2.0)))
    sigma_gtx = pyro.sample("sigma_GTX", dist.HalfNormal(torch.tensor(2.0)))

    if tie_rx_to_tx:
        mu_grx, sigma_grx = mu_gtx, sigma_gtx
    else:
        mu_grx    = pyro.sample("mu_GRX",    dist.Normal(torch.tensor(6.0), torch.tensor(2.0)))
        sigma_grx = pyro.sample("sigma_GRX", dist.HalfNormal(torch.tensor(2.0)))

    # Cable loss per antenna [dB]
    mu_CL     = pyro.sample("mu_CL",     dist.Normal(torch.tensor(3.0), torch.tensor(1)))
    sigma_CL  = pyro.sample("sigma_CL",  dist.HalfNormal(torch.tensor(2.5)))

    # Path-loss exponent β (distance only)
    beta = pyro.sample("beta", dist.Normal(torch.tensor(2.0), torch.tensor(0.3)))

    # Soil-loss exponent alpha (soil attenuation coefficient)
    alpha = pyro.sample("alpha", dist.Normal(torch.tensor(0.0), torch.tensor(10.0)))

    # Polarization mismatch loss [dB] - circular antenna to linear tag
    pol_loss = 3.0 + 3.0

    # Tag RCS [dBsm]: per-tag around a mean
    mu_RCS    = pyro.sample("mu_RCS",    dist.Normal(torch.tensor(2.0), torch.tensor(2.0)))
    sigma_RCS = pyro.sample("sigma_RCS", dist.HalfNormal(torch.tensor(2.0)))
    with pyro.plate("tag_plate", T):
        RCS_tag = pyro.sample("RCS_tag", dist.Normal(mu_RCS, sigma_RCS))

    # Per-antenna params
    with pyro.plate("tx_ant_plate", TXA):
        G_TX = pyro.sample("G_TX", dist.Normal(mu_gtx, sigma_gtx))
        C_TX = pyro.sample("C_TX", dist.Normal(mu_CL,  sigma_CL))

    with pyro.plate("rx_ant_plate", RXA):
        if tie_rx_to_tx:
            G_RX = G_TX
        else:
            G_RX = pyro.sample("G_RX", dist.Normal(mu_grx, sigma_grx))
        C_RX = pyro.sample("C_RX", dist.Normal(mu_CL,  sigma_CL))

    # Reader RSSI per-RX offset (to absorb arbitrary scale/offset)
    if learn_rssi_offset:
        with pyro.plate("rx_cal_plate", RXA):
            alpha_rx = pyro.sample("alpha_rx", dist.Normal(torch.tensor(0.0), torch.tensor(1.0)))
    else:
        alpha_rx = torch.zeros(RXA)

    # Likelihood parameters
    nu = pyro.sample("nu_df", dist.Gamma(torch.tensor(2.0), torch.tensor(1.0))) + 1.0
    
    # Heteroscedastic noise model: σ(R) = σ_base * (1 + σ_scale * log10(R))
    if heteroscedastic:
        sigma_base = pyro.sample("sigma_base", dist.HalfNormal(torch.tensor(1.5)))
        sigma_scale = pyro.sample("sigma_scale", dist.HalfNormal(torch.tensor(0.5)))
    else:
        sigma_obs = pyro.sample("sigma_obs", dist.HalfNormal(torch.tensor(2.0)))

    # Per-measurement "true" TX power (allow calibration noise)
    with pyro.plate("data_plate", N):
        P_TX_true = pyro.sample("P_TX_true", dist.Normal(ptx_meas, torch.tensor(0.75)))

        gtx  = G_TX.index_select(0, tx_idx)
        grx  = G_RX.index_select(0, rx_idx)
        ctx  = C_TX.index_select(0, tx_idx)
        crx  = C_RX.index_select(0, rx_idx)
        rcs  = RCS_tag.index_select(0, tag_idx)
        a_rx = alpha_rx.index_select(0, rx_idx)

        # Two-way Friis backscatter with β on distance only:
        loss_dist = 40.0 * beta * torch.log10(R)
        loss_soil = 40.0 * alpha * torch.log10(torch.tensor(0.15))
        loss_freq = 40.0 * torch.log10(4.0 * torch.pi / lam)
        mu_pr_dbm = P_TX_true + gtx - ctx + grx - crx + rcs + loss_soil - (loss_dist + loss_freq + pol_loss)

        # Map to reader RSSI units (offset per RX)
        mu_rssi = a_rx + mu_pr_dbm

        # Distance-dependent noise
        if heteroscedastic:
            sigma_per_obs = sigma_base * (1.0 + sigma_scale * torch.log10(R.clamp_min(0.1)))
            sigma_per_obs = sigma_per_obs.clamp_min(EPS)  # Prevent negative/zero values
            if sigma_emp is not None:
                sigma_total = torch.sqrt(sigma_per_obs**2 + sigma_emp**2)
            else:
                sigma_total = sigma_per_obs
            pyro.sample("y", dist.StudentT(nu, mu_rssi, sigma_total), obs=y_rssi)
        else:
            if sigma_emp is not None:
                sigma_total = torch.sqrt(sigma_obs**2 + sigma_emp**2)
            else:
                sigma_total = sigma_obs
            pyro.sample("y", dist.StudentT(nu, mu_rssi, sigma_total), obs=y_rssi)


def fit(df, num_steps=4000, lr=5e-3, seed=0, tie_rx_to_tx=True, learn_rssi_offset=True, 
        force_monostatic=False, keep_only_ant=None, require_tx_eq_rx=False, 
        tx_map=None, rx_map=None, tag_map=None, clear_params=True, heteroscedastic=True,
        verbose=True):
    """
    Fit the two-way Friis backscatter model to the provided dataframe using SVI.

    Parameters:
        - df                [pd.DataFrame] : Input dataframe containing measurement data.
        - num_steps         [int]          : Number of SVI optimization steps.
        - lr                [float]        : Learning rate for the optimizer.
        - seed              [int]          : Random seed for reproducibility.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - force_monostatic  [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
        - keep_only_ant     [int or None]  : Antenna identifier to filter by.
        - require_tx_eq_rx  [bool]         : If True and in bistatic mode, also requires tx_ant == keep_only_ant.
        - tx_map            [dict or None] : Optional mapping from TX antenna IDs to indices.
        - rx_map            [dict or None] : Optional mapping from RX antenna IDs to indices.
        - tag_map           [dict or None] : Optional mapping from tag IDs to indices.
        - clear_params      [bool]         : If True, clears the Pyro parameter store before fitting.
        - heteroscedastic   [bool]         : If True, use distance-dependent noise model.
        - verbose           [bool]         : If True, print progress during training.

    Returns:
        - guide        [AutoNormal]            : Trained variational guide.
        - mapping      [dict]                  : Metadata including mappings and counts.
        - tensors      [tuple of torch.Tensor] : Tensors used in the model.
    """    
    if clear_params:
        pyro.set_rng_seed(seed)
        pyro.clear_param_store()
    
    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta = make_tensors(
        df_use, tx_map=tx_map, rx_map=rx_map, tag_map=tag_map, force_monostatic=force_monostatic
    )

    _model = lambda: model(y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, 
                          tie_rx_to_tx=tie_rx_to_tx, learn_rssi_offset=learn_rssi_offset,
                          heteroscedastic=heteroscedastic)
    guide  = AutoNormal(_model)
    svi    = SVI(_model, guide, ClippedAdam({"lr": lr}), Trace_ELBO())

    losses = []
    for step in range(num_steps):
        loss = svi.step()
        losses.append(loss)
        
        if verbose and (step % 500) == 0:
            # Calculate moving average for smoother convergence reporting
            window = min(100, len(losses))
            avg_loss = sum(losses[-window:]) / window
            print(f"[{step:04d}] ELBO: {loss:.2f} | Avg(100): {avg_loss:.2f}")

    mapping = dict(
        tx=meta["tx_map"], rx=meta["rx_map"], tag=meta["tag_map"], 
        TXA=meta["TXA"], RXA=meta["RXA"], T=meta["T"], 
        monostatic=meta["monostatic"], 
        keep_only_ant=keep_only_ant, 
        require_tx_eq_rx=require_tx_eq_rx, 
        force_monostatic=force_monostatic,
        heteroscedastic=heteroscedastic
    )
    tensors = (y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)
    return guide, mapping, tensors


def friis_two_way_dbm(P_tx, Gt, Ct, Gr, Cr, RCS_dbsm, R, lam, beta, alpha, pol_loss):
    """
    Compute the deterministic two-way Friis backscatter received power in dBm.

    Parameters:
        - P_tx        [torch.Tensor] : Transmit power (dBm).
        - Gt          [torch.Tensor] : TX antenna gain (dBi).
        - Ct          [torch.Tensor] : TX cable loss (dB).
        - Gr          [torch.Tensor] : RX antenna gain (dBi).
        - Cr          [torch.Tensor] : RX cable loss (dB).
        - RCS_dbsm    [torch.Tensor] : Tag radar cross-section (dBsm).
        - R           [torch.Tensor] : Distance (meters).
        - lam         [torch.Tensor] : Wavelength (meters).
        - beta        [torch.Tensor] : Path-loss exponent on distance.
    Returns:
        - pr_dbm      [torch.Tensor] : Received power in dBm.
    """
    loss_dist = 40.0 * beta * torch.log10(R.clamp_min(EPS))
    loss_soil = 40.0 * alpha * torch.log10(torch.tensor(0.15))
    loss_freq = 40.0 * torch.log10(4.0 * torch.pi / lam.clamp_min(EPS))
    return P_tx + Gt - Ct + Gr - Cr + RCS_dbsm + loss_soil - (loss_dist + loss_freq + pol_loss)


def improved_ci(stack, alpha=0.05):
    """
    Compute credible intervals with better numerical stability.
    
    Parameters:
        stack: torch.Tensor of shape (n_samples, n_observations)
        alpha: significance level (0.05 for 95% CI)
    """
    ns_, n_obs = stack.shape
    
    # Sort along sample dimension
    sorted_stack, _ = torch.sort(stack, dim=0)
    
    # More precise quantile calculation
    lower_idx = max(0, int(alpha/2 * ns_))
    upper_idx = min(ns_-1, int((1 - alpha/2) * ns_))
    
    # Handle edge cases
    if lower_idx == upper_idx:
        lower_idx = max(0, lower_idx - 1)
    
    lo = sorted_stack[lower_idx]
    hi = sorted_stack[upper_idx]
    mean = stack.mean(0)
    
    return mean, lo, hi


def optimized_ci(stack, alpha=0.05, method='hdi'):
    """
    Compute optimized credible intervals.
    
    Parameters:
        stack: torch.Tensor of shape (n_samples, n_observations)
        alpha: significance level (0.05 for 95% CI)
        method: 'quantile' (equal-tailed) or 'hdi' (highest density interval)
    """
    ns_, n_obs = stack.shape
    
    if method == 'hdi':
        # Highest Density Interval
        sorted_stack, _ = torch.sort(stack, dim=0)
        
        interval_size = int((1 - alpha) * ns_)
        interval_widths = sorted_stack[interval_size:] - sorted_stack[:ns_-interval_size]
        
        min_width_idx = torch.argmin(interval_widths, dim=0)
        
        lo = sorted_stack.gather(0, min_width_idx.unsqueeze(0)).squeeze(0)
        hi = sorted_stack.gather(0, (min_width_idx + interval_size).unsqueeze(0)).squeeze(0)
        
    else:
        # Standard quantile method
        sorted_stack, _ = torch.sort(stack, dim=0)
        lower_idx = max(0, int(alpha/2 * ns_))
        upper_idx = min(ns_-1, int((1 - alpha/2) * ns_))
        
        lo = sorted_stack[lower_idx]
        hi = sorted_stack[upper_idx]
    
    mean = stack.mean(0)
    return mean, lo, hi


def enhanced_validation_metrics(y_true, results_dict):
    """
    Compute enhanced validation metrics including uncertainty decomposition.

    Parameters:
        - y_true        [torch.Tensor] : True RSSI values.
        - results_dict  [dict]         : Dictionary containing model predictions and uncertainties.
    """
    y_mean, y_lo, y_hi, _ = results_dict['y']
    epistemic_mean, epistemic_lo, epistemic_hi = results_dict['epistemic']
    aleatoric_mean = results_dict['aleatoric']
    
    y_true_np = y_true.detach().cpu().numpy()
    y_mean_np = y_mean.detach().cpu().numpy()
    y_lo_np   = y_lo.detach().cpu().numpy()
    y_hi_np   = y_hi.detach().cpu().numpy()
    
    # Basic metrics
    resid = y_true_np - y_mean_np
    mae   = np.mean(np.abs(resid))
    rmse  = np.sqrt(np.mean(resid**2))
    
    # Coverage probabilities
    picp95 = np.mean((y_true_np >= y_lo_np) & (y_true_np <= y_hi_np))
    
    # Uncertainty quality metrics
    total_width      = y_hi_np - y_lo_np  # Full 95% CI width
    mean_total_width = np.mean(total_width)
    
    # Epistemic uncertainty (95% CI width)
    epistemic_width      = (epistemic_hi - epistemic_lo).detach().cpu().numpy()
    mean_epistemic_width = np.mean(epistemic_width)
    
    # Aleatoric uncertainty (convert σ to 95% CI width: ±1.96σ)
    aleatoric_sigma = aleatoric_mean.detach().cpu().numpy()
    aleatoric_width = 2 * 1.96 * aleatoric_sigma  # 95% CI width from σ
    mean_aleatoric_width = np.mean(aleatoric_width)
    
    # Verify mathematical consistency
    expected_total = np.sqrt(mean_epistemic_width**2/4 + (1.96*aleatoric_sigma)**2) * 2
    expected_total_mean = np.mean(expected_total)
    
    print(f"DEBUG: Epistemic width (95% CI): {mean_epistemic_width:.3f} dB")
    print(f"DEBUG: Aleatoric width (95% CI): {mean_aleatoric_width:.3f} dB")
    print(f"DEBUG: Expected total width: {expected_total_mean:.3f} dB")
    print(f"DEBUG: Actual total width: {mean_total_width:.3f} dB")
    
    # Coverage error and other metrics
    coverage_error = abs(picp95 - 0.95)
    
    # Updated uncertainty ratio (using widths, not σ)
    uncertainty_ratio = mean_epistemic_width / (mean_epistemic_width + mean_aleatoric_width)
    
    return {
        "MAE": mae,
        "RMSE": rmse,
        "PICP_95": picp95,
        "Coverage_Error": coverage_error,
        "Mean_Interval_Width": mean_total_width,
        "Mean_Interval_Width_Expected": expected_total_mean,
        "Epistemic_Width": mean_epistemic_width,
        "Aleatoric_Width": mean_aleatoric_width, 
        "Aleatoric_Sigma": np.mean(aleatoric_sigma),
        "Uncertainty_Ratio": uncertainty_ratio,
        "Mathematical_Consistency": abs(mean_total_width - expected_total_mean) / mean_total_width
    }


@torch.no_grad()
def posterior_predictive(df, guide, mapping, ns=500, tie_rx_to_tx=True, learn_rssi_offset=True, 
                        force_monostatic=None, keep_only_ant=None, require_tx_eq_rx=None, return_full_samples=False, ci_method='hdi'):
    """
    Generate posterior predictive samples from the fitted model.

    Parameters:
        - df                [pd.DataFrame] : Input dataframe containing measurement data.
        - guide             [AutoNormal]   : Trained variational guide.
        - mapping           [dict]         : Metadata including mappings and counts.
        - ns                [int]          : Number of posterior samples to draw.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - force_monostatic  [bool or None] : If True, treats the data as monostatic even if bistatic columns exist.
        - keep_only_ant     [int or None]  : Antenna identifier to filter by.
        - require_tx_eq_rx  [bool or None] : If True and in bistatic mode, also requires tx_ant == keep_only_ant.

    Returns:
        - (y_mean, y_lo, y_hi, y_samples) [tuple] : Posterior predictive summaries for RSSI.
    """

    if force_monostatic is None:  force_monostatic  = mapping.get("force_monostatic", False)
    if keep_only_ant    is None:  keep_only_ant     = mapping.get("keep_only_ant", None)
    if require_tx_eq_rx is None:  require_tx_eq_rx  = mapping.get("require_tx_eq_rx", False)
    heteroscedastic = mapping.get("heteroscedastic", False)

    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
        df_use, mapping["tx"], mapping["rx"], mapping["tag"], force_monostatic=force_monostatic
    )

    # Names to extract from guide
    wanted = {
        "mu_GTX","sigma_GTX","mu_CL","sigma_CL","beta", "alpha", "mu_RCS","sigma_RCS",
        "G_TX","C_TX","C_RX","RCS_tag","nu_df"
    }
    if heteroscedastic:
        wanted |= {"sigma_base", "sigma_scale"}
    else:
        wanted |= {"sigma_obs"}
    
    if not tie_rx_to_tx:
        wanted |= {"mu_GRX","sigma_GRX","G_RX"}
    if learn_rssi_offset:
        wanted |= {"alpha_rx"}

    pr_samples = []
    y_samples  = []

    # Track different uncertainty sources
    aleatoric_samples = []  # Data noise
    epistemic_samples = []  # Parameter uncertainty

    for i in range(ns):
        tr = poutine.trace(guide).get_trace()
        s  = {k: tr.nodes[k]["value"] for k in wanted if k in tr.nodes}

        # Deterministic mean in dBm (physics only)
        G_TX = s["G_TX"]; C_TX = s["C_TX"]; C_RX = s["C_RX"]; RCS = s["RCS_tag"]
        G_RX = G_TX if tie_rx_to_tx else s["G_RX"]
        beta = tr.nodes["beta"]["value"]
        alpha = tr.nodes["alpha"]["value"]
        pol_loss = 3.0 + 3.0

        gtx = G_TX.index_select(0, tx_idx)
        grx = G_RX.index_select(0, rx_idx)
        ctx = C_TX.index_select(0, tx_idx)
        crx = C_RX.index_select(0, rx_idx)
        rcs = RCS.index_select(0, tag_idx)

        mu_pr_dbm = friis_two_way_dbm(ptx, gtx, ctx, grx, crx, rcs, R, lam, beta, alpha, pol_loss)
        pr_samples.append(mu_pr_dbm)

        # Map to RSSI and add noise (posterior predictive)
        if learn_rssi_offset and ("alpha_rx" in s):
            a_rx = s["alpha_rx"].index_select(0, rx_idx)
        else:
            a_rx = torch.zeros_like(mu_pr_dbm)

        # Separate aleatoric (noise) from epistemic (parameter) uncertainty
        nu = tr.nodes["nu_df"]["value"]
        
        if heteroscedastic:
            sigma_base = s["sigma_base"]
            sigma_scale = s["sigma_scale"]
            sig_model = sigma_base * (1.0 + sigma_scale * torch.log10(R.clamp_min(0.1)))
        else:
            sig_model = tr.nodes["sigma_obs"]["value"]
        
        if sigma_emp is not None:
            sig_total = torch.sqrt(sig_model**2 + sigma_emp**2)
        else:
            sig_total = sig_model
        
        mu_rssi = a_rx + mu_pr_dbm
        
        # Store mean prediction (epistemic uncertainty only)
        epistemic_samples.append(mu_rssi)
        
        # Store noise scale (aleatoric uncertainty)
        aleatoric_samples.append(sig_total)
        
        # Full posterior predictive sample (both uncertainties)
        y_draw = dist.StudentT(nu, mu_rssi, sig_total).sample()
        y_samples.append(y_draw)
        
        pr_samples.append(mu_pr_dbm)
    
    # Convert to tensors
    pr_stack = torch.stack(pr_samples)
    y_stack  = torch.stack(y_samples)
    epistemic_stack = torch.stack(epistemic_samples)
    aleatoric_stack = torch.stack(aleatoric_samples)
    
    # Compute CIs with improved method
    if ci_method == 'hdi':
        pr_mean, pr_lo, pr_hi = optimized_ci(pr_stack, method='hdi')
        y_mean, y_lo, y_hi    = optimized_ci(y_stack, method='hdi')
        epistemic_mean, epistemic_lo, epistemic_hi = optimized_ci(epistemic_stack, method='hdi')
    else:
        pr_mean, pr_lo, pr_hi = improved_ci(pr_stack)
        y_mean, y_lo, y_hi    = improved_ci(y_stack)
        epistemic_mean, epistemic_lo, epistemic_hi = improved_ci(epistemic_stack)
    
    # Estimate aleatoric uncertainty (average noise)
    aleatoric_mean = aleatoric_stack.mean(0)
    
    if return_full_samples:
        return {
            'y': (y_mean, y_lo, y_hi, y_stack),
            'pr': (pr_mean, pr_lo, pr_hi, pr_stack),
            'epistemic': (epistemic_mean, epistemic_lo, epistemic_hi),
            'aleatoric': aleatoric_mean
        }
    else:
        return (y_mean, y_lo, y_hi, y_stack), (pr_mean, pr_lo, pr_hi, pr_stack)


@torch.no_grad()
def prior_predictive(df, mapping=None, ns=500, tie_rx_to_tx=True, learn_rssi_offset=True, 
                    force_monostatic=False, keep_only_ant=None, require_tx_eq_rx=False, 
                    heteroscedastic=True):
    """
    Generate prior predictive samples from the model.

    Parameters:
        - df                [pd.DataFrame] : Input dataframe containing measurement data.
        - mapping           [dict or None] : Optional metadata including mappings and counts.
        - ns                [int]          : Number of prior samples to draw.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - force_monostatic  [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
        - keep_only_ant     [int or None]  : Antenna identifier to filter by.
        - require_tx_eq_rx  [bool]         : If True and in bistatic mode, also requires tx_ant == keep_only_ant.
        - heteroscedastic   [bool]         : If True, use distance-dependent noise model.

    Returns:
        - pred [torch.Tensor] : Prior predictive samples.
    """
    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    if mapping is None:
        y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
            df_use, None, None, None, force_monostatic=force_monostatic
        )
    else:
        y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
            df_use, mapping["tx"], mapping["rx"], mapping["tag"], force_monostatic=force_monostatic
        )

    pred = Predictive(
        lambda: model(y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, 
                     tie_rx_to_tx=tie_rx_to_tx, learn_rssi_offset=learn_rssi_offset,
                     heteroscedastic=heteroscedastic), 
        num_samples=ns
    )()
    return pred


@torch.no_grad()
def summarize_posterior_params(param_names=None):
    """
    Summarize the posterior means and standard deviations of model parameters.

    Parameters:
        - param_names [list or None] : List of parameter names to summarize. If None, uses default set.
    
    Returns:
        - summ [dict] : Dictionary with parameter names as keys and their mean and sd as values.
    """
    if param_names is None:
        param_names = ("beta", "alpha", "mu_GTX","sigma_GTX","mu_CL","sigma_CL","mu_RCS","sigma_RCS","sigma_obs","nu_df")
    summ  = {}
    store = pyro.get_param_store()
    for p in param_names:
        # Use square brackets instead of .get()
        loc_key   = f"{p}_loc"
        scale_key = f"{p}_scale"
        
        loc   = store[loc_key] if loc_key in store else None
        scale = store[scale_key] if scale_key in store else None
        
        summ[p] = {
            "mean": None if loc is None else float(loc.detach().cpu()),
            "sd":   None if scale is None else float(scale.detach().cpu()),
        }
    return summ


def validation_metrics(y_true, y_mean, y_lo, y_hi):
    """
    Compute validation metrics: MAE, RMSE, PICP_95.

    Parameters:
        - y_true [torch.Tensor] : True RSSI values.
        - y_mean [torch.Tensor] : Predicted mean RSSI values.
        - y_lo   [torch.Tensor] : Lower bound of 95% credible interval.
        - y_hi   [torch.Tensor] : Upper bound of 95% credible interval.

    Returns:
        - metrics [dict] : Dictionary containing MAE, RMSE, and PICP_95.
    """
    y_true = y_true.detach().cpu().numpy()
    y_mean = y_mean.detach().cpu().numpy()
    y_lo   = y_lo.detach().cpu().numpy()
    y_hi   = y_hi.detach().cpu().numpy()
    resid  = y_true - y_mean
    mae    = np.mean(np.abs(resid))
    rmse   = np.sqrt(np.mean(resid**2))
    picp95 = np.mean((y_true >= y_lo) & (y_true <= y_hi))

    return {"MAE": mae, "RMSE": rmse, "PICP_95": picp95}


def posterior_summary(guide, model_fn, model_args, num_samples=2000, site_names=None, device="cpu"):
    """
    Compute a simple posterior summary (mean, std) for latent sites.

    Parameters:
        - guide       [AutoNormal]   : Trained variational guide.
        - model_fn    [callable]     : The model function.
        - model_args  [tuple]        : Arguments to pass to the model function.
        - num_samples [int]          : Number of posterior samples to draw.
        - site_names  [list or None] : List of site names to summarize. If None, summarize all.
        - device      [str]          : Device to move tensors to.

    """
    predictive = Predictive(model_fn, guide=guide, num_samples=num_samples, return_sites=site_names)
    samples = predictive(*model_args)
    out = {}
    for k,v in samples.items():
        if site_names is not None and k not in site_names:
            continue
        # v shape: [S, ...]
        v = v.detach().to(device)
        out[k] = {
            "mean": v.mean(dim=0),
            "sd":   v.std(dim=0).clamp_min(1e-6),
        }
    return out


def save_posterior_for_next_stage(path, guide, mapping, model_args, num_samples=3000, site_names=None):
    """
    Save regression-1 posterior summary + mappings so regression-2 can reuse as priors.

    Simplest way to implement 'hard prior' cascade: Regression-2 loads this file and uses the posterior 
    mean (and optionally std) from regression-1.

    Parameters:
        - path         [str]          : File path to save the posterior summary.
        - guide        [AutoNormal]   : Trained variational guide from regression-1.
        - mapping      [dict]         : Metadata including mappings and counts from regression-1.
        - model_args   [tuple]        : Arguments to pass to the model function.
        - num_samples  [int]          : Number of posterior samples to draw.
        - site_names   [list or None] : List of site names to summarize. If None, uses default set.

    Returns:
        - path [str] : Path where the posterior summary was saved.
    """
    if site_names is None:
        site_names = [
            # global / hyper
            "mu_GTX","sigma_GTX","mu_GRX","sigma_GRX","mu_CL","sigma_CL",
            "beta", "alpha", "mu_RCS","sigma_RCS",
            "nu_df","sigma_base","sigma_scale","sigma_obs",
            # per-entity
            "G_TX","G_RX","C_TX","C_RX","RCS_tag","alpha_rx",
        ]
    summ = posterior_summary(guide, model, model_args, num_samples=num_samples, site_names=site_names, device="cpu")
    payload = {
        "posterior": summ,
        "mapping": mapping,
        "site_names": site_names,
        "num_samples": int(num_samples),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)


def vwc_attenuation_dbm(vwc_percent):
    """
    Quadratic VWC attenuation function.
    
    Parameters:
        vwc_percent [float]: VWC in percentage (0-100%)
    
    Returns:
        attenuation_db [float]: Additional attenuation in dB due to VWC
    """
    return -0.0577 * vwc_percent**2 + 2.2456 * vwc_percent - 0.5126


def solve_vwc_quadratic(attenuation_db):
    """
    Solve quadratic equation for VWC given attenuation.
    
    Parameters:
        attenuation_db [float] : Measured additional attenuation in dB
    
    Returns:
        vwc_percent [float] : Estimated VWC in percentage (takes positive root)
    """
    a = -0.0577
    b = 2.2456
    c = -0.5126 - attenuation_db
    
    discriminant = b**2 - 4*a*c
    
    # Handle negative discriminant
    if isinstance(discriminant, torch.Tensor):
        discriminant = discriminant.clamp_min(0)
    else:
        discriminant = max(0, discriminant)
    
    sqrt_discriminant = torch.sqrt(discriminant) if isinstance(discriminant, torch.Tensor) else np.sqrt(discriminant)
    
    # Take positive root
    vwc = (-b + sqrt_discriminant) / (2*a)
    
    # Clamp
    if isinstance(vwc, torch.Tensor):
        return vwc.clamp(0, 100)
    else:
        return np.clip(vwc, 0, 100)


def estimate_vwc_from_measurements(df, guide_dry, mapping_dry, ns=5000, target_distance=1.0, **kwargs):
    """
    Estimate VWC from measurements at a specific distance using a dry soil model.

    Parameters:
        - df              [pd.DataFrame] : Dataframe containing measurements (potentially wet soil).
        - guide_dry       [AutoNormal]   : Trained variational guide for dry soil model.
        - mapping_dry     [dict]         : Metadata including mappings for dry soil model.
        - ns              [int]          : Number of posterior samples to draw.
        - target_distance [float]        : Distance (in meters) at which to estimate VWC.
    
    Returns:
        - dict : Dictionary containing VWC estimate and related statistics.
    """
    # Filter measurements at target distance (use broader tolerance)
    df_target = df[np.abs(df['distance'] - target_distance) < 0.1].copy()
    
    if len(df_target) == 0:
        raise ValueError(f"No measurements found near distance {target_distance}m")
    
    # Get posterior predictions from dry soil model
    results_dry = posterior_predictive(
        df_target, guide_dry, mapping_dry, ns=ns,
        return_full_samples=True, **kwargs
    )
    
    # Extract components
    y_mean_dry, _, _, y_samples_dry = results_dry['y']
    
    # Observed RSSI from potentially wet soil
    y_observed = torch.tensor(df_target['rssi'].values, dtype=torch.float32)
    
    # Calculate attenuation
    if len(y_observed) > 1:
        y_observed_mean = y_observed.mean()
        y_mean_dry_mean = y_mean_dry.mean()
    else:
        y_observed_mean = y_observed.item() if y_observed.numel() == 1 else y_observed[0]
        y_mean_dry_mean = y_mean_dry.item() if y_mean_dry.numel() == 1 else y_mean_dry[0]
    
    attenuation_mean = y_mean_dry_mean - y_observed_mean
    
    # For each posterior sample, calculate VWC
    vwc_samples = []
    for i in range(ns):
        # Get sample predictions for the measurement points
        if y_samples_dry.dim() == 2:  # Shape: [ns, n_points]
            y_pred_dry_sample = y_samples_dry[i]
        else:  # Shape: [ns] - single point
            y_pred_dry_sample = y_samples_dry[i:i+1]
        
        # Calculate attenuation for this sample
        if len(y_observed) > 1:
            attenuation_sample = y_pred_dry_sample.mean() - y_observed.mean()
        else:
            attenuation_sample = y_pred_dry_sample[0] - y_observed[0]
        
        # Ensure it's a scalar for the VWC function
        if hasattr(attenuation_sample, 'item'):
            atten_scalar = attenuation_sample.item()
        else:
            atten_scalar = float(attenuation_sample)
        
        vwc_sample = solve_vwc_quadratic(atten_scalar)
        vwc_samples.append(vwc_sample)
    
    vwc_stack = torch.tensor(vwc_samples, dtype=torch.float32)
    
    # Compute statistics
    vwc_mean, vwc_lo, vwc_hi = improved_ci(vwc_stack.unsqueeze(-1))
    
    return {
        'vwc_mean': vwc_mean.squeeze().item() if hasattr(vwc_mean, 'item') else float(vwc_mean),
        'vwc_lo': vwc_lo.squeeze().item() if hasattr(vwc_lo, 'item') else float(vwc_lo), 
        'vwc_hi': vwc_hi.squeeze().item() if hasattr(vwc_hi, 'item') else float(vwc_hi),
        'vwc_samples': vwc_stack,
        'attenuation_mean': float(attenuation_mean),
        'observed_rssi': float(y_observed_mean),
        'predicted_dry_rssi': float(y_mean_dry_mean),
        'n_measurements': len(df_target),
        'method': 'partially_bayesian_original'
    }



def validate_vwc_estimation(df_all, guide_dry, mapping_dry, ns=3000, **kwargs):
    """
    Validate VWC estimation across all VWC levels in the dataset.

    Parameters:
        - df_all        [pd.DataFrame] : Dataframe containing all measurements with known VWC.
        - guide_dry     [AutoNormal]   : Trained variational guide for dry soil model.
        - mapping_dry   [dict]         : Metadata including mappings for dry soil model.
        - ns            [int]          : Number of posterior samples to draw.

    Returns:
        - dict : Dictionary containing validation results and metrics.
    """
    # Get unique VWC levels
    vwc_levels = sorted(df_all['vwc'].unique())
    available_distances = sorted(df_all['distance'].unique())
    distances = available_distances[::8]
    
    print(f"Available distances: {available_distances[:5]}...{available_distances[-5:]}")
    print(f"Using distances for validation: {distances}")
    
    results = []
    
    for true_vwc in vwc_levels:
        print(f"Processing VWC: {true_vwc}%")
        for dist in distances:
            # Filter for specific VWC and distance
            df_subset = df_all[
                (np.abs(df_all['vwc'] - true_vwc) < 0.1) & 
                (np.abs(df_all['distance'] - dist) < 0.1) &
                (df_all['antenna'] == 2)
            ].copy()
            
            if len(df_subset) < 2:
                print(f"  Insufficient data for {true_vwc}% at {dist:.3f}m: {len(df_subset)} measurements")
                continue
                
            try:
                # Estimate VWC
                vwc_est = estimate_vwc_from_measurements(
                    df_subset, guide_dry, mapping_dry, ns=ns, 
                    target_distance=dist, **kwargs
                )
                
                results.append({
                    'true_vwc': true_vwc,
                    'distance': dist,
                    'estimated_vwc': vwc_est['vwc_mean'],
                    'vwc_lo': vwc_est['vwc_lo'],
                    'vwc_hi': vwc_est['vwc_hi'],
                    'attenuation': vwc_est['attenuation_mean'],
                    'observed_rssi': vwc_est['observed_rssi'],
                    'predicted_dry_rssi': vwc_est['predicted_dry_rssi'],
                    'n_measurements': vwc_est['n_measurements'],
                    'coverage': (vwc_est['vwc_lo'] <= true_vwc <= vwc_est['vwc_hi'])
                })
                
                print(f"  ✅ {true_vwc}% at {dist:.3f}m: Estimated {vwc_est['vwc_mean']:.1f}% "
                      f"[{vwc_est['vwc_lo']:.1f}%, {vwc_est['vwc_hi']:.1f}%]")
                
            except Exception as e:
                print(f"  ❌ Error estimating VWC for {true_vwc}% at {dist:.3f}m: {e}")
                continue
    
    # Convert to DataFrame for analysis
    results_df = pd.DataFrame(results)
    
    # Calculate validation metrics
    if len(results_df) > 0:
        mae  = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']))
        rmse = np.sqrt(np.mean((results_df['estimated_vwc'] - results_df['true_vwc'])**2))
        coverage = np.mean(results_df['coverage'])
        
        validation_metrics = {
            'mae': mae,
            'rmse': rmse, 
            'coverage': coverage,
            'n_comparisons': len(results_df)
        }
        
        print(f"\n📊 Validation Summary:")
        print(f"   MAE: {mae:.2f}%")
        print(f"   RMSE: {rmse:.2f}%")
        print(f"   Coverage: {coverage:.2%}")
        print(f"   Comparisons: {len(results_df)}")
        
    else:
        validation_metrics = {'error': 'No valid comparisons found'}
        print("❌ No valid VWC comparisons found!")
    
    return {
        'results_df': results_df,
        'metrics': validation_metrics
    }


def validate_vwc_estimation_comprehensive(df_all, guide_dry, mapping_dry, ns=3000, **kwargs):
    """
    Comprehensive VWC estimation validation with extensive test cases.

    Parameters:
        - df_all        [pd.DataFrame] : Dataframe containing all measurements with known VWC.
        - guide_dry     [AutoNormal]   : Trained variational guide for dry soil model.
        - mapping_dry   [dict]         : Metadata including mappings for dry soil model.
        - ns            [int]          : Number of posterior samples to draw.

    Returns:
        - dict : Dictionary containing validation results and metrics.
    """
    # Get unique VWC levels and distances
    vwc_levels = sorted(df_all['vwc'].unique())
    available_distances = sorted(df_all['distance'].unique())
    frequencies = sorted(df_all['frequencyMHz'].unique())
    
    print(f"📊 Available VWC levels: {vwc_levels}")
    print(f"📊 Available distances: {len(available_distances)} points ({available_distances[0]:.3f} - {available_distances[-1]:.3f}m)")
    print(f"📊 Available frequencies: {frequencies}")
    
    # Test scenarios
    test_scenarios = []
    
    # Scenario 1: Regular distance sampling for each VWC
    distance_samples = available_distances[::4]  # Every 4th distance
    for vwc in vwc_levels:
        for dist in distance_samples:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'Regular sampling: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 2: Close-range tests
    close_distances = [d for d in available_distances if d < 1.5][:5]
    for vwc in [0, 8, 16]:
        for dist in close_distances:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'Close range: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 3: Far-range tests
    far_distances = [d for d in available_distances if d > 3.0][-5:]
    for vwc in [0, 12, 20]:
        for dist in far_distances:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'Far range: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 4: Frequency-specific tests
    for freq in frequencies:
        middle_distances = available_distances[len(available_distances)//3:2*len(available_distances)//3:3]
        for vwc in [4, 8, 16]:
            for dist in middle_distances[:2]:
                test_scenarios.append({
                    'vwc': vwc,
                    'distance': dist,
                    'frequency': freq,
                    'description': f'Freq-specific: {vwc}% at {dist:.3f}m, {freq}MHz'
                })
    
    # Scenario 5: High VWC stress tests
    high_vwc_levels = [v for v in vwc_levels if v >= 16]
    stress_distances = available_distances[::8]
    for vwc in high_vwc_levels:
        for dist in stress_distances:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'High VWC stress: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 6: Multiple measurements at same point
    robust_test_points = [
        (4.0, available_distances[len(available_distances)//4]),
        (12.0, available_distances[len(available_distances)//2]),
        (20.0, available_distances[3*len(available_distances)//4])
    ]
    for vwc, dist in robust_test_points:
        for i in range(3):
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'Robustness test {i+1}: {vwc}% at {dist:.3f}m'
            })
    
    print(f"🧪 Total test scenarios: {len(test_scenarios)}")
    
    results = []
    failed_tests = 0
    
    for i, scenario in enumerate(test_scenarios):
        if i % 50 == 0:  # Progress indicator
            print(f"Progress: {i}/{len(test_scenarios)} ({100*i/len(test_scenarios):.1f}%)")
        
        conditions = (
            (np.abs(df_all['vwc'] - scenario['vwc']) < 0.1) & 
            (np.abs(df_all['distance'] - scenario['distance']) < 0.05) &
            (df_all['antenna'] == 2)
        )
        
        if scenario['frequency'] is not None:
            conditions &= (np.abs(df_all['frequencyMHz'] - scenario['frequency']) < 0.5)
        
        df_subset = df_all[conditions].copy()
        
        if len(df_subset) < 1:
            failed_tests += 1
            continue
            
        try:
            # Estimate VWC
            vwc_est = estimate_vwc_from_measurements(
                df_subset, guide_dry, mapping_dry, ns=ns, 
                target_distance=scenario['distance'], **kwargs
            )
            
            results.append({
                'true_vwc': scenario['vwc'],
                'distance': scenario['distance'],
                'frequency': scenario.get('frequency', 'All'),
                'estimated_vwc': vwc_est['vwc_mean'],
                'vwc_lo': vwc_est['vwc_lo'],
                'vwc_hi': vwc_est['vwc_hi'],
                'attenuation': vwc_est['attenuation_mean'],
                'observed_rssi': vwc_est['observed_rssi'],
                'predicted_dry_rssi': vwc_est['predicted_dry_rssi'],
                'n_measurements': vwc_est['n_measurements'],
                'coverage': (vwc_est['vwc_lo'] <= scenario['vwc'] <= vwc_est['vwc_hi']),
                'scenario': scenario['description']
            })
            
        except Exception as e:
            failed_tests += 1
            continue
    
    # Convert to DataFrame for analysis
    results_df = pd.DataFrame(results)
    
    print(f"\n📊 === COMPREHENSIVE VALIDATION RESULTS ===")
    print(f"Successful tests: {len(results_df)}")
    print(f"Failed tests: {failed_tests}")
    print(f"Success rate: {len(results_df)/(len(results_df)+failed_tests):.1%}")
    
    # Calculate validation metrics
    if len(results_df) > 0:
        mae = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']))
        rmse = np.sqrt(np.mean((results_df['estimated_vwc'] - results_df['true_vwc'])**2))
        coverage = np.mean(results_df['coverage'])
        
        # Additional detailed metrics
        within_1_percent = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']) <= 1.0)
        within_2_percent = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']) <= 2.0)
        within_5_percent = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']) <= 5.0)
        
        # Performance by VWC level
        print(f"\n📈 Overall Metrics:")
        print(f"   MAE: {mae:.2f}%")
        print(f"   RMSE: {rmse:.2f}%")
        print(f"   Coverage: {coverage:.2%}")
        print(f"   Within ±1%: {within_1_percent:.2%}")
        print(f"   Within ±2%: {within_2_percent:.2%}")
        print(f"   Within ±5%: {within_5_percent:.2%}")
        
        # Performance breakdown by VWC level
        print(f"\n📊 Performance by VWC Level:")
        vwc_performance = results_df.groupby('true_vwc').agg({
            'estimated_vwc': ['count', 'mean'],
            'coverage': 'mean'
        }).round(3)
        
        for vwc in sorted(results_df['true_vwc'].unique()):
            subset = results_df[results_df['true_vwc'] == vwc]
            mae_vwc = np.mean(np.abs(subset['estimated_vwc'] - subset['true_vwc']))
            coverage_vwc = np.mean(subset['coverage'])
            print(f"   VWC {vwc:4.1f}%: MAE={mae_vwc:.2f}%, Coverage={coverage_vwc:.2%}, N={len(subset)}")
        
        validation_metrics = {
            'mae': mae,
            'rmse': rmse, 
            'coverage': coverage,
            'within_1_percent': within_1_percent,
            'within_2_percent': within_2_percent,
            'within_5_percent': within_5_percent,
            'n_comparisons': len(results_df),
            'success_rate': len(results_df)/(len(results_df)+failed_tests)
        }
        
    else:
        validation_metrics = {'error': 'No valid comparisons found'}
        print("❌ No valid VWC comparisons found!")
    
    return {
        'results_df': results_df,
        'metrics': validation_metrics
    }
# =================================================================================================================================== #