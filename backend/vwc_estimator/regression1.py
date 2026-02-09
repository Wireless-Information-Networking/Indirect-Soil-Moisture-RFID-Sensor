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

    # Polarization mismatch loss [dB] - circular antenna to linear tag
    pol_loss = 3.0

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
        loss_freq = 40.0 * torch.log10(4.0 * torch.pi / lam)
        mu_pr_dbm = P_TX_true + gtx - ctx + grx - crx + rcs - (loss_dist + loss_freq + pol_loss)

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


def friis_two_way_dbm(P_tx, Gt, Ct, Gr, Cr, RCS_dbsm, R, lam, beta, pol_loss):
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
    loss_freq = 40.0 * torch.log10(4.0 * torch.pi / lam.clamp_min(EPS))
    return P_tx + Gt - Ct + Gr - Cr + RCS_dbsm - (loss_dist + loss_freq + pol_loss)


@torch.no_grad()
def posterior_predictive(df, guide, mapping, ns=500, tie_rx_to_tx=True, learn_rssi_offset=True, 
                        force_monostatic=None, keep_only_ant=None, require_tx_eq_rx=None):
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
        "mu_GTX","sigma_GTX","mu_CL","sigma_CL","beta","mu_RCS","sigma_RCS",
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

    for _ in range(ns):
        tr = poutine.trace(guide).get_trace()
        s  = {k: tr.nodes[k]["value"] for k in wanted if k in tr.nodes}

        # Deterministic mean in dBm (physics only)
        G_TX = s["G_TX"]; C_TX = s["C_TX"]; C_RX = s["C_RX"]; RCS = s["RCS_tag"]
        G_RX = G_TX if tie_rx_to_tx else s["G_RX"]
        beta = tr.nodes["beta"]["value"]
        pol_loss = 3.0

        gtx = G_TX.index_select(0, tx_idx)
        grx = G_RX.index_select(0, rx_idx)
        ctx = C_TX.index_select(0, tx_idx)
        crx = C_RX.index_select(0, rx_idx)
        rcs = RCS.index_select(0, tag_idx)

        mu_pr_dbm = friis_two_way_dbm(ptx, gtx, ctx, grx, crx, rcs, R, lam, beta, pol_loss)
        pr_samples.append(mu_pr_dbm)

        # Map to RSSI and add noise (posterior predictive)
        if learn_rssi_offset and ("alpha_rx" in s):
            a_rx = s["alpha_rx"].index_select(0, rx_idx)
        else:
            a_rx = torch.zeros_like(mu_pr_dbm)

        nu = tr.nodes["nu_df"]["value"]
        
        # Distance-dependent noise
        if heteroscedastic:
            sigma_base = s["sigma_base"]
            sigma_scale = s["sigma_scale"]
            sig = sigma_base * (1.0 + sigma_scale * torch.log10(R.clamp_min(0.1)))
        else:
            sig = tr.nodes["sigma_obs"]["value"]
        
        if sigma_emp is not None:
            sig = torch.sqrt(sig**2 + sigma_emp**2)

        mu_rssi = a_rx + mu_pr_dbm
        y_draw  = dist.StudentT(nu, mu_rssi, sig).sample()
        y_samples.append(y_draw)

    pr_stack = torch.stack(pr_samples)   # (ns, N)
    y_stack  = torch.stack(y_samples)    # (ns, N)

    def ci(stack):
        ns_ = stack.shape[0]
        lo  = stack.kthvalue(int(0.025 * ns_), dim=0).values
        hi  = stack.kthvalue(int(0.975 * ns_), dim=0).values
        return stack.mean(0), lo, hi

    pr_mean, pr_lo, pr_hi = ci(pr_stack)
    y_mean, y_lo, y_hi    = ci(y_stack)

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
        param_names = ("beta","mu_GTX","sigma_GTX","mu_CL","sigma_CL","mu_RCS","sigma_RCS","sigma_obs","nu_df")
    summ  = {}
    store = pyro.get_param_store()
    for p in param_names:
        loc     = store.get(f"{p}_loc", None)
        scale   = store.get(f"{p}_scale", None)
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
        - guide       [pyro.infer.autoguide] : Trained guide (e.g., AutoNormal).
        - model_fn    [callable]             : The Pyro model function (used only to provide site structure for Predictive).
        - model_args  [tuple]                : Positional args to pass to model/guide.
        - num_samples [int]                  : Number of posterior samples to draw from the guide.
        - site_names  [list[str] or None]    : If provided, only those sites are summarized.
        - device      [str]                  : 'cpu' recommended for saving.

    Returns
        - out [dict] : Dictionary of the following structure {site: {'mean': tensor, 'sd': tensor}}
    """
    predictive = Predictive(model_fn, guide=guide, num_samples=num_samples, return_sites=site_names)
    samples = predictive(*model_args)
    out = {}
    for k,v in samples.items():
        if site_names is not None and k not in site_names:
            continue
        v = v.detach().to(device)
        out[k] = {
            "mean": v.mean(dim=0),
            "sd":   v.std(dim=0).clamp_min(1e-6),
        }
    return out


def save_posterior_for_next_stage(path, guide, mapping, model_args, num_samples=3000, site_names=None):
    """
    Save regression-1 posterior summary + mappings so regression-2 can reuse as priors.

    This is the simplest way to implement your 'hard prior' cascade described in the thesis plan:
    Regression-2 loads this file and uses the posterior mean (and optionally std) from regression-1.

    Parameters: 
        - path        [str or Path]       : Output .pt path.
        - guide       [pyro guide]        : Trained guide from regression-1.
        - mapping     [dict]              : The mapping dict returned by fit() with keys tx/rx/tag. Must be reused in regression-2.
        - model_args  [tuple]             : Tensors passed to the regression-1 model (from make_tensors()).
        - num_samples [int]               : Posterior sample count.
        - site_names  [list[str] or None] : Sites to save. If None, we save a reasonable default set.
    """
    if site_names is None:
        site_names = [
            # global / hyper
            "mu_GTX","sigma_GTX","mu_GRX","sigma_GRX","mu_CL","sigma_CL",
            "beta","mu_RCS","sigma_RCS",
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
# =================================================================================================================================== #