# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Stage-1 (Dry-Soil) Baseline Regression for the paper.                                                                               #
#                                                                                                                                     #
# This script implements (only) the baseline regression described in:                                                                 #
#   - Section 4   : Propagation Modeling (Stage-1 dry-soil calibration idea)                                                          #
#   - Section 4.1 : Propagation Model (Eq. (5)-(8) for the dry-soil predictor + observation model)                                    #
#   - Section 4.4 : Prior Selection (Table 1)                                                                                         #
#                                                                                                                                     #
# It also includes (all in the same script, no notebook):                                                                             #
#   - A practical TRAINING SCHEME (multi-phase SVI schedule)                                                                          #
#   - Posterior predictive plots (RSSI vs distance D [m])                                                                             #
#   - Posterior parameter plots (histograms / densities for key latent variables)                                                     #
#   - Posterior export for Stage-2 calibration (summary + raw samples)                                                                #
#                                                                                                                                     #
# Philosophy (aligned with the paper):                                                                                                #
#   - RSSI z is the observed variable                                                                                                 #
#   - The model defines a physics-inspired dry-soil mean mu_dry(s; theta, alpha_dry)                                                  #
#   - Likelihood is Normal around mu_dry (sigma_rx), with optional empirical sigma combination                                        #
#   - Priors follow Section 4.4 / Table 1                                                                                             #
#                                                                                                                                     #
# Author: Nedal M. Benelmekki                                                                                                         #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import argparse                                                                 # CLI parsing.                                        #
import json                                                                     # Save metrics / summaries.                           #
import glob                                                                     # Multi-CSV loading (notebook-like workflow).         #
import textwrap                                                                 # CLI flag documentation formatting.                  #
from   pathlib              import Path                                         # Filesystem paths.                                   #
import numpy                as np                                               # Numerical computing.                                #
import pandas               as pd                                               # Data manipulation.                                  #
import torch                                                                    # Tensor backend.                                     #
import pyro                                                                     # Probabilistic programming.                          #
import pyro.distributions   as dist                                             # Distributions.                                      #
import pyro.poutine         as poutine                                          # Tracing utilities.                                  #
from   pyro.infer           import SVI, Trace_ELBO                               # Variational inference (SVI).                       #
from   pyro.optim           import ClippedAdam                                  # Adam with gradient clipping.                        #
from   pyro.infer           import Predictive                                   # Posterior sampling helper.                          #
from   pyro.infer.autoguide import AutoNormal                                   # AutoNormal guide.                                   #
import matplotlib.pyplot   as plt                                               # Plotting (figures saved to disk).                   #
# =================================================================================================================================== #

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from style import style


# =================================================================================================================================== #
# ----------------------------------------------------------- CONFIGURATION --------------------------------------------------------- #
EPS = 1e-6                                                                        # Small constant to prevent log(0).                 #
DEFAULT_RSSI_RESOLUTION_DB = 1.0                                                  # Zebra-like discretization step Δ ≈ 1 dB.          #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ----------------------------------------------------------- DATA IMPORT ----------------------------------------------------------- #
def load_experiment_dataframe(csv: str | None = None, data_dir: str | None = None, pattern: str = "*.csv", recursive: bool = False,
                              sort_files: bool = True, include_filename_col: bool = True, drop_unnamed: bool = True, 
                              verbose: bool = True) -> pd.DataFrame:
    """
    Data import helper:
      - Load a SINGLE CSV (legacy CLI path), OR
      - Load ALL CSVs in a folder (and subfolders if recursive=True)
      - Concatenate them into one DataFrame

    Parameters:
        - csv                  [str | None] : Path to a single CSV file. If provided, `data_dir` is ignored.
        - data_dir             [str | None] : Directory containing CSV files to concatenate.
        - pattern              [str]        : Glob pattern.
        - recursive            [bool]       : If True, search recursively.
        - sort_files           [bool]       : If True, sort paths for deterministic ordering.
        - include_filename_col [bool]       : Adds a column `source_file` to track provenance of each row.
        - drop_unnamed         [bool]       : Removes columns like 'Unnamed: 0' created by accidental CSV index exports.
        - verbose              [bool]       : Print import summary.

    Returns:
        - pd.DataFrame: Concatenated dataframe.
    """
    if csv is None and data_dir is None:
        raise ValueError("You must provide either `csv` (single file) or `data_dir` (folder of CSVs).")

    if csv is not None:
        csv_path = Path(csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        files = [csv_path]
    else:
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(f"Data directory not found: {root}")
        search_pattern = str(root / ("**" / Path(pattern) if False else pattern))  # placeholder for readability

        # Build glob pattern manually
        if recursive:
            search_pattern = str(root / "**" / pattern)
        else:
            search_pattern = str(root / pattern)

        files = [Path(p) for p in glob.glob(search_pattern, recursive=recursive)]
        if sort_files:
            files = sorted(files)

        if len(files) == 0:
            raise FileNotFoundError(f"No CSV files found in '{root}' with pattern '{pattern}' (recursive={recursive}).")

    dfs = []
    for fp in files:
        dfi = pd.read_csv(fp)
        if drop_unnamed:
            dfi = dfi.loc[:, ~dfi.columns.astype(str).str.match(r"^Unnamed(:?\s*\d+)?$")]
        if include_filename_col:
            dfi = dfi.copy()
            dfi["source_file"] = fp.name
        dfs.append(dfi)

    df = pd.concat(dfs, axis=0, ignore_index=True, sort=False)

    if verbose:
        print(f"[INFO] Data import completed: {len(files)} file(s) -> dataframe shape {df.shape}")
        if len(files) <= 15:
            for i, fp in enumerate(files, 1):
                print(f"       [{i:02d}] {fp}")
        else:
            for i, fp in enumerate(files[:10], 1):
                print(f"       [{i:02d}] {fp}")
            print(f"       ... ({len(files)-10} more files)")

    return df


def get_cli_flag_guide_text() -> str:
    """
    Returns a human-friendly explanation of the execution flags.
    """
    return textwrap.dedent(f"""
    ============================================================
    Stage-1 Dry Baseline Regression Script - Execution Flags Guide
    ============================================================

    INPUT DATA (choose one mode)
    ----------------------------
    --csv PATH
        Load a single CSV file (legacy / simple mode).

    --data_dir PATH
        Load and concatenate all CSV files inside a directory (notebook-style workflow).

    --csv_pattern PATTERN              [default: *.csv]
        Glob pattern used with --data_dir (examples: *.csv, *dry*.csv).

    --csv_recursive
        Search subfolders recursively when using --data_dir.

    --no_source_file_col
        Do NOT add the helper column `source_file` to track row provenance.

    OUTPUT
    ------
    --out_dir PATH                     [default: artifacts_stage1]
        Folder where posterior files, JSON summary, and plots are saved.

    TRAINING
    --------
    --steps INT                        [default: 6000]
        Total SVI steps (interpreted by the training scheme).

    --lr FLOAT                         [default: 5e-3]
        Base learning rate. In three_phase mode:
          warmup    ~ 2.0 * lr
          main_fit  ~ 1.0 * lr
          fine_tune ~ 0.4 * lr

    --seed INT                         [default: 0]
        Random seed for reproducibility.

    --training_scheme {{single,three_phase}}    [default: three_phase]
        SVI training schedule:
          * single      : one constant-lr phase
          * three_phase : warmup + main fit + fine-tuning

    --quiet
        Reduce console logging.

    DATA / SCHEMA FILTERS
    ---------------------
    --force_monostatic
        Treat data as monostatic even if tx_ant/rx_ant columns exist.

    --keep_only_ant INT
        Keep only one antenna ID (useful for per-antenna fits or debugging).

    --require_tx_eq_rx
        In bistatic-formatted logs, keep only rows with tx_ant == rx_ant == keep_only_ant.

    LIKELIHOOD (Eq. 7)
    ------------------
    --rssi_resolution_db FLOAT         [default: {DEFAULT_RSSI_RESOLUTION_DB}]
        RSSI quantization step Δ [dB].

    --replica_M INT                    [default: 1]
        Averaging factor M in sigma0 ≈ Δ/sqrt(12M).

    MODEL OPTIONS
    -------------
    --learn_rssi_offset
        Learn per-RX additive RSSI offsets (disabled by default to stay close to Eq. (5)).

    POSTERIOR / PPC SAMPLING
    ------------------------
    --posterior_samples INT            [default: 5000]
        Number of posterior samples used for export and diagnostics.

    --ppc_samples INT                  [default: 800]
        Number of posterior predictive samples used for PPC plots and metrics.

    PLOTS
    -----
    --skip_plots
        Skip figure generation (export posterior + JSON only).

    --ppc_color_by COLUMN_NAME
        Optional dataframe column used to color the observed RSSI-vs-D scatter.

    DOCUMENTATION HELPER
    --------------------
    --write_flags_md
        Save a markdown file with this flag guide into the output directory.

    EXAMPLE (single CSV)
    --------------------
    python baseline_regression_stage1_dry_full.py \\
      --csv ./data/dry_dataset.csv \\
      --out_dir ./artifacts_stage1 \\
      --steps 6000 --lr 5e-3 --training_scheme three_phase \\
      --replica_M 16 --ppc_samples 800

    EXAMPLE (folder of CSVs, notebook-style)
    ----------------------------------------
    python baseline_regression_stage1_dry_full.py \\
      --data_dir ./data/dry_runs \\
      --csv_pattern "*dry*.csv" --csv_recursive \\
      --out_dir ./artifacts_stage1 \\
      --steps 8000 --lr 4e-3 --training_scheme three_phase
    """).strip() + "\n"


def write_cli_flag_guide_markdown(out_path: Path):
    """
    Save the execution-flag documentation as a Markdown file.

    Parameters:
        - out_path [Path]: Path to the output Markdown file.
    """
    text = get_cli_flag_guide_text()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("```text\n" + text + "```\n", encoding="utf-8")
# =================================================================================================================================== #



# =================================================================================================================================== #
# ----------------------------------------------------------- DATA HELPERS ---------------------------------------------------------- #
def _filter_df_for_antenna(df: pd.DataFrame, keep_only_ant=None, force_monostatic: bool = False, 
                           require_tx_eq_rx: bool = False) -> pd.DataFrame:
    """
    Filter helper, which returns only rows for one antenna, if requested.

    Parameters:
        - df                 [pd.DataFrame] : Input dataframe.
        - keep_only_ant      [int | None]   : If int, keep only rows with this antenna ID.
        - force_monostatic   [bool]         : If True, treat data as monostatic even if tx_ant/rx_ant columns exist.
        - require_tx_eq_rx   [bool]         : If True and bistatic format, keep only rows where tx_ant == rx_ant == keep_only_ant.
    
    Returns:
        - pd.DataFrame: Filtered dataframe.
    """
    if keep_only_ant is None:
        return df.copy()

    df2 = df.copy()

    if force_monostatic or (("antenna" in df2.columns) and ("rx_ant" not in df2.columns)):
        df2 = df2[df2["antenna"] == keep_only_ant]
    else:
        df2 = df2[df2["rx_ant"] == keep_only_ant]
        if require_tx_eq_rx and ("tx_ant" in df2.columns):
            df2 = df2[df2["tx_ant"] == keep_only_ant]

    if df2.empty:
        raise ValueError(f"No rows remain after filtering for antenna={keep_only_ant}.")
    return df2


def _require_columns(df: pd.DataFrame, cols, context: str = ""):
    """
    Convenience guardrail: throw a friendly error if required columns are missing.

    Parameters:
        - df      [pd.DataFrame] : Input dataframe.
        - cols    [list]         : List of required column names.
        - context [str]          : Optional context string for error messages.
    """
    missing = [c for c in cols if c not in df.columns]
    if missing:
        msg = f"Missing required columns {missing}"
        if context:
            msg += f" ({context})"
        msg += f". Available columns: {list(df.columns)}"
        raise ValueError(msg)


def make_tensors(df: pd.DataFrame, tx_map=None, rx_map=None, tag_map=None, force_monostatic: bool = False):
    """
    Convert dataframe columns into torch tensors + categorical index maps.

    Required numeric columns: rssi, power_dbm, lambda, distance, depth

    Required IDs: tag, antenna (monostatic) or tx_ant/rx_ant (bistatic-ready)

    Parameters:
        - df                 [pd.DataFrame] : Input dataframe.
        - tx_map             [dict | None]  : Optional mapping for tx_ant -> index.
        - rx_map             [dict | None]  : Optional mapping for rx_ant -> index.
        - tag_map            [dict | None]  : Optional mapping for tag -> index.
        - force_monostatic   [bool]         : If True, treat data as monostatic even if tx_ant/rx_ant columns exist.

    Returns:
        - y_rssi             [torch.Tensor] : Observed RSSI values.
    """
    _require_columns(df, ["rssi", "power_dbm", "lambda", "distance", "depth"], context="make_tensors()")

    # Observations / known inputs
    y_rssi   = torch.tensor(df["rssi"].values,      dtype=torch.float32)
    ptx_meas = torch.tensor(df["power_dbm"].values, dtype=torch.float32)
    lam      = torch.tensor(df["lambda"].values,    dtype=torch.float32).clamp_min(EPS)
    D        = torch.tensor(df["distance"].values,  dtype=torch.float32).clamp_min(EPS)
    depth    = torch.tensor(df["depth"].values,     dtype=torch.float32).clamp_min(0.0)

    sigma_emp = None
    if "sigma_obs_emp" in df.columns:
        sigma_emp = torch.tensor(df["sigma_obs_emp"].values, dtype=torch.float32).clamp_min(1e-4)

    # Monostatic / bistatic schema detection
    monostatic = force_monostatic or (
        ("antenna" in df.columns) and ("tx_ant" not in df.columns) and ("rx_ant" not in df.columns)
    )

    # Antenna indexing
    if monostatic:
        _require_columns(df, ["antenna"], context="monostatic antenna indexing")

        if tx_map is None:
            ant_cat = pd.Categorical(df["antenna"])
            ant_idx = torch.tensor(ant_cat.codes, dtype=torch.long)
            A = len(ant_cat.categories)
            tx_map = {c: i for i, c in enumerate(ant_cat.categories)}
        else:
            ant_idx = torch.tensor([tx_map[a] for a in df["antenna"]], dtype=torch.long)
            A = len(set(tx_map.values()))

        tx_idx, rx_idx = ant_idx, ant_idx
        TXA, RXA = A, A
        tx_map_out = tx_map
        rx_map_out = tx_map

    else:
        _require_columns(df, ["tx_ant", "rx_ant"], context="bistatic antenna indexing")

        if tx_map is None:
            tx_cat = pd.Categorical(df["tx_ant"])
            tx_idx = torch.tensor(tx_cat.codes, dtype=torch.long)
            TXA = len(tx_cat.categories)
            tx_map_out = {c: i for i, c in enumerate(tx_cat.categories)}
        else:
            tx_idx = torch.tensor([tx_map[a] for a in df["tx_ant"]], dtype=torch.long)
            TXA = len(set(tx_map.values()))
            tx_map_out = tx_map

        if rx_map is None:
            rx_cat = pd.Categorical(df["rx_ant"])
            rx_idx = torch.tensor(rx_cat.codes, dtype=torch.long)
            RXA = len(rx_cat.categories)
            rx_map_out = {c: i for i, c in enumerate(rx_cat.categories)}
        else:
            rx_idx = torch.tensor([rx_map[a] for a in df["rx_ant"]], dtype=torch.long)
            RXA = len(set(rx_map.values()))
            rx_map_out = rx_map

    # Tag indexing
    tag_key = "EPC" if "EPC" in df.columns else "tag_name"
    _require_columns(df, [tag_key], context="tag indexing")

    if tag_map is None:
        tg_cat = pd.Categorical(df[tag_key])
        tag_idx = torch.tensor(tg_cat.codes, dtype=torch.long)
        T = len(tg_cat.categories)
        tag_map_out = {c: i for i, c in enumerate(tg_cat.categories)}
    else:
        tag_idx = torch.tensor([tag_map[t] for t in df[tag_key]], dtype=torch.long)
        T = len(set(tag_map.values()))
        tag_map_out = tag_map

    meta = dict(
        monostatic=monostatic,
        TXA=TXA, RXA=RXA, T=T,
        tx_map=tx_map_out,
        rx_map=rx_map_out,
        tag_map=tag_map_out,
        tag_key=tag_key,
    )

    return y_rssi, ptx_meas, lam, D, depth, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- PHYSICS PREDICTOR ------------------------------------------------------ #
def mu_dry_predictor(ptx_dbm: torch.Tensor, gtx_db: torch.Tensor, cl_db:  torch.Tensor, rcs_db: torch.Tensor, D: torch.Tensor,
                     lam: torch.Tensor, beta: torch.Tensor, lpol: torch.Tensor, alpha_dry: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """
    Dry-soil predictor (Eq. (5) + Eq. (8)):
        mu_dry = P_TX + 2G_TX - 2CL + RCS_tag - 40beta log10(4piD/lambda) - L_pol - 17.372 alpha_dry d
    """
    loss_dist = 40.0 * beta * torch.log10(D.clamp_min(EPS))
    loss_freq = 40.0 * beta * torch.log10((4.0 * torch.pi) / lam.clamp_min(EPS))
    loss_soil = 17.372 * alpha_dry * depth
    mu        = ptx_dbm + 2.0 * gtx_db - 2.0 * cl_db + rcs_db - (loss_dist + loss_freq) - lpol - loss_soil
    return mu
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- REGRESSION MODEL ------------------------------------------------------- #
def model_stage1_dry(y_rssi: torch.Tensor, ptx_meas: torch.Tensor, lam: torch.Tensor, D: torch.Tensor, depth: torch.Tensor,
                     sigma_emp, tx_idx: torch.Tensor, TXA: int, rx_idx: torch.Tensor, RXA: int, tag_idx: torch.Tensor, T: int, *,
                     tie_rx_to_tx: bool = True, learn_rssi_offset: bool = False, rssi_resolution_db: float = DEFAULT_RSSI_RESOLUTION_DB,
                     replica_M: int = 1):
    """
    Pyro model for Stage-1 dry-soil calibration (Sections 4 / 4.1 / 4.4).
    """
    N = y_rssi.shape[0]

    # ------------------------------ #
    # (1) Global priors (Table 1)
    # ------------------------------ #
    beta      = pyro.sample("beta",      dist.Normal(torch.tensor(1.0), torch.tensor(1.0)))
    lpol      = pyro.sample("L_pol",     dist.Normal(torch.tensor(6.0), torch.tensor(0.5)))
    alpha_dry = pyro.sample("alpha_dry", dist.HalfNormal(torch.tensor(0.2)))

    # ------------------------------ #
    # (2) Hierarchical priors
    # ------------------------------ #
    mu_gtx    = pyro.sample("mu_GTX",    dist.Normal(torch.tensor(6.0),  torch.tensor(2.0)))
    sigma_gtx = pyro.sample("sigma_GTX", dist.HalfNormal(torch.tensor(2.0)))

    mu_cl     = pyro.sample("mu_CL",     dist.Normal(torch.tensor(3.0),  torch.tensor(2.5)))
    sigma_cl  = pyro.sample("sigma_CL",  dist.HalfNormal(torch.tensor(2.5)))

    mu_rcs    = pyro.sample("mu_RCS",    dist.Normal(torch.tensor(-1.0), torch.tensor(5.0)))
    sigma_rcs = pyro.sample("sigma_RCS", dist.HalfNormal(torch.tensor(5.0)))

    with pyro.plate("tag_plate", T):
        RCS_tag = pyro.sample("RCS_tag", dist.Normal(mu_rcs, sigma_rcs))

    with pyro.plate("tx_ant_plate", TXA):
        G_TX = pyro.sample("G_TX", dist.Normal(mu_gtx, sigma_gtx))
        C_TX = pyro.sample("C_TX", dist.Normal(mu_cl, sigma_cl))

    # RX side (kept for future extensibility; Stage-1 uses Eq. (5) with 2x terms)
    with pyro.plate("rx_ant_plate", RXA):
        if tie_rx_to_tx:
            G_RX = G_TX
            C_RX = C_TX
        else:
            mu_grx    = pyro.sample("mu_GRX",    dist.Normal(torch.tensor(6.0), torch.tensor(2.0)))
            sigma_grx = pyro.sample("sigma_GRX", dist.HalfNormal(torch.tensor(2.0)))
            G_RX = pyro.sample("G_RX", dist.Normal(mu_grx, sigma_grx))
            C_RX = pyro.sample("C_RX", dist.Normal(mu_cl, sigma_cl))

    # ------------------------------ #
    # (3) Observation noise (Eq. 7)
    # ------------------------------ #
    M = max(int(replica_M), 1)
    sigma0 = float(rssi_resolution_db) / np.sqrt(12.0 * M)
    sigma_rx = pyro.sample("sigma_rx", dist.HalfNormal(torch.tensor(sigma0)))

    # Optional per-RX additive RSSI offset (disabled by default to stay close to Eq. (5))
    if learn_rssi_offset:
        with pyro.plate("rx_cal_plate", RXA):
            alpha_rx = pyro.sample("alpha_rx", dist.Normal(torch.tensor(0.0), torch.tensor(1.0)))
    else:
        alpha_rx = torch.zeros(RXA)

    # ------------------------------ #
    # (4) Likelihood (Eq. 6)
    # ------------------------------ #
    with pyro.plate("data_plate", N):
        P_TX_true = pyro.sample("P_TX", dist.Normal(ptx_meas, torch.tensor(1.0)))

        gtx = G_TX.index_select(0, tx_idx)
        clt = C_TX.index_select(0, tx_idx)
        rcs = RCS_tag.index_select(0, tag_idx)

        mu = mu_dry_predictor(
            ptx_dbm=P_TX_true, gtx_db=gtx, cl_db=clt, rcs_db=rcs,
            D=D, lam=lam, beta=beta, lpol=lpol, alpha_dry=alpha_dry, depth=depth
        )

        mu = mu + alpha_rx.index_select(0, rx_idx)

        if sigma_emp is not None:
            sigma_total = torch.sqrt(sigma_rx**2 + sigma_emp**2)
        else:
            sigma_total = sigma_rx

        pyro.sample("y", dist.Normal(mu, sigma_total), obs=y_rssi)
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------------ TRAINING CORE -------------------------------------------------------- #
def _build_stage1_model_closure(tensors, *, tie_rx_to_tx=True, learn_rssi_offset=False, rssi_resolution_db=DEFAULT_RSSI_RESOLUTION_DB,
                                replica_M=1):
    """
    Helper that returns a no-arg closure around model_stage1_dry().
    """
    (y, ptx, lam, D, depth, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T) = tensors

    def _model():
        return model_stage1_dry(
            y_rssi=y,
            ptx_meas=ptx,
            lam=lam,
            D=D,
            depth=depth,
            sigma_emp=sigma_emp,
            tx_idx=tx_idx, TXA=TXA,
            rx_idx=rx_idx, RXA=RXA,
            tag_idx=tag_idx, T=T,
            tie_rx_to_tx=tie_rx_to_tx,
            learn_rssi_offset=learn_rssi_offset,
            rssi_resolution_db=rssi_resolution_db,
            replica_M=replica_M,
        )

    return _model


def _run_svi_phase(model_closure, guide, *, steps, lr, clip_norm=5.0, verbose=True, phase_name="phase"):
    """
    One SVI phase (useful for multi-stage training schedules).
    """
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
    """
    Practical default schedule (heuristic) inspired by the notebook-style workflow:
      - Warm-up      : stable larger lr
      - Main fit     : standard lr
      - Fine-tuning  : lower lr
    """
    total_steps = int(total_steps)
    s1 = max(500, int(0.25 * total_steps))
    s2 = max(1000, int(0.50 * total_steps))
    s3 = max(500, total_steps - s1 - s2)

    # Correct any rounding mismatch
    rem = total_steps - (s1 + s2 + s3)
    s3 += rem

    return [
        {"name": "warmup",     "steps": s1, "lr": 1e-2},
        {"name": "main_fit",   "steps": s2, "lr": 5e-3},
        {"name": "fine_tune",  "steps": s3, "lr": 2e-3},
    ]


def fit_stage1_dry(df: pd.DataFrame,
                   *,
                   total_steps: int = 6000,
                   lr: float = 5e-3,
                   seed: int = 0,
                   tie_rx_to_tx: bool = True,
                   learn_rssi_offset: bool = False,
                   force_monostatic: bool = False,
                   keep_only_ant=None,
                   require_tx_eq_rx: bool = False,
                   tx_map=None, rx_map=None, tag_map=None,
                   clear_params: bool = True,
                   rssi_resolution_db: float = DEFAULT_RSSI_RESOLUTION_DB,
                   replica_M: int = 1,
                   training_scheme: str = "three_phase",
                   verbose: bool = True):
    """
    Train Stage-1 dry-soil model with SVI and return:
        - guide
        - mapping
        - tensors
        - train_info (loss curve + schedule used)
    """
    if clear_params:
        pyro.set_rng_seed(seed)
        pyro.clear_param_store()

    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    y, ptx, lam, D, depth, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta = make_tensors(
        df_use, tx_map=tx_map, rx_map=rx_map, tag_map=tag_map, force_monostatic=force_monostatic
    )
    tensors = (y, ptx, lam, D, depth, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)

    model_closure = _build_stage1_model_closure(
        tensors,
        tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=learn_rssi_offset,
        rssi_resolution_db=rssi_resolution_db,
        replica_M=replica_M,
    )

    guide = AutoNormal(model_closure)

    # Training schedule
    if training_scheme == "single":
        schedule = [{"name": "single", "steps": int(total_steps), "lr": float(lr)}]
    elif training_scheme == "three_phase":
        schedule = default_training_scheme(total_steps=total_steps)
        # If user provided --lr, scale the default schedule around that value
        # (preserving relative ratios approximately 2x, 1x, 0.4x).
        if lr is not None:
            schedule = [
                {"name": "warmup",    "steps": schedule[0]["steps"], "lr": float(2.0 * lr)},
                {"name": "main_fit",  "steps": schedule[1]["steps"], "lr": float(lr)},
                {"name": "fine_tune", "steps": schedule[2]["steps"], "lr": float(0.4 * lr)},
            ]
    else:
        raise ValueError(f"Unknown training_scheme='{training_scheme}'. Use 'single' or 'three_phase'.")

    all_losses = []
    phase_ranges = []
    global_step0 = 0

    for ph in schedule:
        if verbose:
            print("\n" + "-" * 120)
            print(f"Starting phase: {ph['name']} | steps={ph['steps']} | lr={ph['lr']}")
            print("-" * 120)

        phase_losses = _run_svi_phase(
            model_closure, guide,
            steps=ph["steps"], lr=ph["lr"], clip_norm=5.0,
            verbose=verbose, phase_name=ph["name"]
        )

        all_losses.extend(phase_losses)
        phase_ranges.append({
            "name": ph["name"],
            "start_step": global_step0 + 1,
            "end_step": global_step0 + len(phase_losses),
            "lr": ph["lr"],
            "steps": ph["steps"],
        })
        global_step0 += len(phase_losses)

    mapping = dict(
        tx=meta["tx_map"],
        rx=meta["rx_map"],
        tag=meta["tag_map"],
        tag_key=meta["tag_key"],
        TXA=meta["TXA"], RXA=meta["RXA"], T=meta["T"],
        monostatic=meta["monostatic"],
        keep_only_ant=keep_only_ant,
        require_tx_eq_rx=require_tx_eq_rx,
        force_monostatic=force_monostatic,
        rssi_resolution_db=float(rssi_resolution_db),
        replica_M=int(replica_M),
        model="stage1_dry_eq5_eq8",
        learn_rssi_offset=bool(learn_rssi_offset),
        tie_rx_to_tx=bool(tie_rx_to_tx),
        training_scheme=training_scheme,
    )

    train_info = dict(
        losses=all_losses,
        schedule=schedule,
        phase_ranges=phase_ranges,
        total_steps=len(all_losses),
        final_loss=(all_losses[-1] if len(all_losses) > 0 else None),
    )

    return guide, mapping, tensors, train_info
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------- POSTERIOR / PREDICTIVE TOOLS --------------------------------------------- #
def posterior_summary(guide, model_fn, model_args=tuple(), *, num_samples=3000, site_names=None, device="cpu"):
    """
    Draw posterior samples from the guide and compute mean/std per latent site.
    """
    predictive = Predictive(model_fn, guide=guide, num_samples=int(num_samples), return_sites=site_names)
    samples = predictive(*model_args)

    out = {}
    for k, v in samples.items():
        if (site_names is not None) and (k not in site_names):
            continue
        v = v.detach().to(device)
        out[k] = {
            "mean": v.mean(dim=0),
            "sd":   v.std(dim=0).clamp_min(1e-6),
        }
    return out


@torch.no_grad()
def sample_posterior_sites(guide, model_closure, *, num_samples=3000, site_names=None):
    """
    Convenience wrapper: raw posterior samples (from the guide) for selected sites.
    """
    predictive = Predictive(model_closure, guide=guide, num_samples=int(num_samples), return_sites=site_names)
    samples = predictive()
    return {k: v.detach().cpu() for k, v in samples.items()}


@torch.no_grad()
def posterior_predictive_stage1_dry(df: pd.DataFrame, guide, mapping: dict, *, ns: int = 500, force_monostatic=None,
                                    keep_only_ant=None, require_tx_eq_rx=None):
    """
    Posterior predictive for the Stage-1 dry model (RSSI), using guide samples and the Eq.(5)/(8) predictor.

    Returns:
        pred_dict with:
            - y_mean, y_lo, y_hi, y_stack
            - mu_mean, mu_lo, mu_hi, mu_stack
            - tensors (y, D, depth, lam, ...)
            - df_use (filtered dataframe)
    """
    if force_monostatic is None: force_monostatic = mapping.get("force_monostatic", False)
    if keep_only_ant is None:    keep_only_ant    = mapping.get("keep_only_ant", None)
    if require_tx_eq_rx is None: require_tx_eq_rx = mapping.get("require_tx_eq_rx", False)

    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    y, ptx, lam, D, depth, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
        df_use, mapping["tx"], mapping["rx"], mapping["tag"], force_monostatic=force_monostatic
    )

    wanted = {
        "beta", "L_pol", "alpha_dry", "sigma_rx",
        "G_TX", "C_TX", "RCS_tag",
    }
    if mapping.get("learn_rssi_offset", False):
        wanted.add("alpha_rx")

    mu_samples = []
    y_samples  = []

    for _ in range(int(ns)):
        tr = poutine.trace(guide).get_trace()

        beta      = tr.nodes["beta"]["value"]
        lpol      = tr.nodes["L_pol"]["value"]
        alpha_dry = tr.nodes["alpha_dry"]["value"]
        sigma_rx  = tr.nodes["sigma_rx"]["value"]

        G_TX   = tr.nodes["G_TX"]["value"]
        C_TX   = tr.nodes["C_TX"]["value"]
        RCStag = tr.nodes["RCS_tag"]["value"]

        gtx = G_TX.index_select(0, tx_idx)
        clt = C_TX.index_select(0, tx_idx)
        rcs = RCStag.index_select(0, tag_idx)

        # Use measured P_TX in posterior predictive mean (you could sample P_TX too, but this is cleaner for plotting)
        mu = mu_dry_predictor(
            ptx_dbm=ptx, gtx_db=gtx, cl_db=clt, rcs_db=rcs,
            D=D, lam=lam, beta=beta, lpol=lpol, alpha_dry=alpha_dry, depth=depth
        )

        if mapping.get("learn_rssi_offset", False) and ("alpha_rx" in tr.nodes):
            alpha_rx = tr.nodes["alpha_rx"]["value"].index_select(0, rx_idx)
            mu = mu + alpha_rx

        if sigma_emp is not None:
            sigma_total = torch.sqrt(sigma_rx**2 + sigma_emp**2)
        else:
            sigma_total = sigma_rx

        y_draw = dist.Normal(mu, sigma_total).sample()

        mu_samples.append(mu)
        y_samples.append(y_draw)

    mu_stack = torch.stack(mu_samples, dim=0)   # (ns, N)
    y_stack  = torch.stack(y_samples,  dim=0)   # (ns, N)

    def _mean_ci(stack, qlo=0.025, qhi=0.975):
        mean = stack.mean(dim=0)
        lo   = torch.quantile(stack, qlo, dim=0)
        hi   = torch.quantile(stack, qhi, dim=0)
        return mean, lo, hi

    mu_mean, mu_lo, mu_hi = _mean_ci(mu_stack)
    y_mean,  y_lo,  y_hi  = _mean_ci(y_stack)

    return {
        "df_use": df_use,
        "tensors": (y, ptx, lam, D, depth, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T),
        "mu_mean": mu_mean, "mu_lo": mu_lo, "mu_hi": mu_hi, "mu_stack": mu_stack,
        "y_mean": y_mean,   "y_lo": y_lo,   "y_hi": y_hi,   "y_stack": y_stack,
    }


def validation_metrics(y_true, y_mean, y_lo, y_hi):
    """
    Compute simple predictive metrics on the fitted dataset (training diagnostics).
    """
    y_true = y_true.detach().cpu().numpy()
    y_mean = y_mean.detach().cpu().numpy()
    y_lo   = y_lo.detach().cpu().numpy()
    y_hi   = y_hi.detach().cpu().numpy()

    resid  = y_true - y_mean
    mae    = float(np.mean(np.abs(resid)))
    rmse   = float(np.sqrt(np.mean(resid**2)))
    picp95 = float(np.mean((y_true >= y_lo) & (y_true <= y_hi)))

    return {"MAE": mae, "RMSE": rmse, "PICP_95": picp95}
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- POSTERIOR EXPORT -------------------------------------------------------- #
def save_posterior_for_next_stage(path, *, guide, mapping: dict, model_closure, num_samples: int = 5000, site_names=None):
    """
    Save Stage-1 posterior (summary stats) + mappings to a single torch file (.pt).
    """
    if site_names is None:
        site_names = [
            "beta", "L_pol", "alpha_dry", "sigma_rx",
            "mu_GTX", "sigma_GTX", "mu_CL", "sigma_CL", "mu_RCS", "sigma_RCS",
            "G_TX", "C_TX", "RCS_tag",
            "alpha_rx",
        ]

    summ = posterior_summary(
        guide=guide,
        model_fn=model_closure,
        model_args=tuple(),
        num_samples=int(num_samples),
        site_names=site_names,
        device="cpu",
    )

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


def export_posterior_samples_npz(path, *, guide, model_closure, num_samples: int = 10000, site_names=None):
    """
    OPTIONAL richer export: store raw posterior samples into a .npz for plotting / diagnostics.
    """
    predictive = Predictive(model_closure, guide=guide, num_samples=int(num_samples), return_sites=site_names)
    samples    = predictive()

    out = {}
    for k, v in samples.items():
        if (site_names is not None) and (k not in site_names):
            continue
        out[k] = v.detach().cpu().numpy()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return str(path)
# =================================================================================================================================== #


# =================================================================================================================================== #
# -------------------------------------------------------------- PLOTTING ----------------------------------------------------------- #
def _savefig(path: Path, dpi=180):
    """
    Small helper to save figures consistently.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_training_curve(losses, out_path: Path, phase_ranges=None, smoothing_window=100):
    """
    Plot raw ELBO loss and moving average (training diagnostic).
    """
    if len(losses) == 0:
        return

    x = np.arange(1, len(losses) + 1)
    y = np.asarray(losses, dtype=float)

    plt.figure(figsize=(9, 4.8))
    plt.plot(x, y, linewidth=1.0, alpha=0.4, label="ELBO loss (raw)")

    w = int(max(1, smoothing_window))
    if w > 1 and len(y) >= w:
        y_smooth = np.convolve(y, np.ones(w) / w, mode="valid")
        x_smooth = np.arange(w, len(y) + 1)
        plt.plot(x_smooth, y_smooth, linewidth=2.0, label=f"Moving average (w={w})")

    if phase_ranges is not None:
        for pr in phase_ranges:
            # Vertical line at phase start (except first)
            if pr["start_step"] > 1:
                plt.axvline(pr["start_step"], linestyle="--", linewidth=1.0, alpha=0.5)
            # Optional label near top-left of phase
            plt.text(pr["start_step"], np.nanmin(y), pr["name"], rotation=90, va="bottom", ha="left", fontsize=8)

    plt.xlabel("SVI step")
    plt.ylabel("ELBO loss")
    plt.title("Stage-1 training curve")
    plt.legend()
    plt.grid(True, alpha=0.25)
    _savefig(out_path)


def plot_posterior_predictive_vs_distance(pred_dict, out_path: Path, *, max_points_scatter=4000, color_by=None):
    """
    Plot posterior predictive RSSI vs distance D [m]:
        - observed RSSI scatter
        - posterior predictive mean + 95% CI
        - (optional) physics mean CI
    """
    df_use = pred_dict["df_use"]
    y_true = pred_dict["tensors"][0].detach().cpu().numpy()
    D      = pred_dict["tensors"][3].detach().cpu().numpy()

    y_mean = pred_dict["y_mean"].detach().cpu().numpy()
    y_lo   = pred_dict["y_lo"].detach().cpu().numpy()
    y_hi   = pred_dict["y_hi"].detach().cpu().numpy()

    mu_mean = pred_dict["mu_mean"].detach().cpu().numpy()
    mu_lo   = pred_dict["mu_lo"].detach().cpu().numpy()
    mu_hi   = pred_dict["mu_hi"].detach().cpu().numpy()

    # Sort by distance for nice lines/bands
    idx_sort = np.argsort(D)
    D_s      = D[idx_sort]
    y_mean_s = y_mean[idx_sort]
    y_lo_s   = y_lo[idx_sort]
    y_hi_s   = y_hi[idx_sort]
    mu_mean_s= mu_mean[idx_sort]
    mu_lo_s  = mu_lo[idx_sort]
    mu_hi_s  = mu_hi[idx_sort]

    # Downsample scatter for visual readability if needed
    n = len(D)
    if n > max_points_scatter:
        ii = np.linspace(0, n - 1, max_points_scatter).astype(int)
    else:
        ii = np.arange(n)

    plt.figure(figsize=(9.5, 5.6))

    # Observed data
    if color_by is not None and color_by in df_use.columns:
        c = df_use[color_by].values[ii]
        plt.scatter(D[ii], y_true[ii], c=c, s=10, alpha=0.35, label=f"Observed RSSI (colored by {color_by})")
    else:
        plt.scatter(D[ii], y_true[ii], s=10, alpha=0.35, label="Observed RSSI")

    # Posterior predictive band (RSSI)
    plt.fill_between(D_s, y_lo_s, y_hi_s, alpha=0.18, label="Posterior predictive 95% CI (RSSI)")
    plt.plot(D_s, y_mean_s, linewidth=2.0, label="Posterior predictive mean (RSSI)")

    # Physics mean (noise-free latent mean) band
    plt.fill_between(D_s, mu_lo_s, mu_hi_s, alpha=0.12, label="Posterior 95% CI (mu_dry)")
    plt.plot(D_s, mu_mean_s, linewidth=1.6, linestyle="--", label="Posterior mean (mu_dry)")

    plt.xlabel("Distance D [m]")
    plt.ylabel("RSSI [dBm]")
    plt.title("Posterior predictive check: RSSI vs distance")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best", fontsize=9)
    _savefig(out_path)


def plot_residuals_vs_distance(pred_dict, out_path: Path):
    """
    Residual diagnostic: y_true - E[y|x] vs D
    """
    y_true = pred_dict["tensors"][0].detach().cpu().numpy()
    D      = pred_dict["tensors"][3].detach().cpu().numpy()
    y_mean = pred_dict["y_mean"].detach().cpu().numpy()
    resid  = y_true - y_mean

    plt.figure(figsize=(9.0, 4.8))
    plt.scatter(D, resid, s=10, alpha=0.35)
    plt.axhline(0.0, linestyle="--", linewidth=1.2)
    plt.xlabel("Distance D [m]")
    plt.ylabel("Residual [dB] = RSSI_obs - RSSI_pred_mean")
    plt.title("Residuals vs distance (training diagnostic)")
    plt.grid(True, alpha=0.25)
    _savefig(out_path)


def _flatten_if_small(arr: np.ndarray):
    """
    For plotting:
      - scalars -> 1D length-1
      - vectors -> keep
      - matrices -> flatten (but caller can choose to skip if too large)
    """
    a = np.asarray(arr)
    return a.reshape(-1)


def plot_posterior_histograms(samples_np: dict, out_dir: Path, *, max_hist_sites=24, max_vector_elements_per_site=8):
    """
    Save individual posterior histograms for each site in `samples_np`.
    Also handles vector-valued sites (e.g., G_TX, C_TX, RCS_tag) by plotting first K elements.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    plotted = 0
    for site, vals in samples_np.items():
        if plotted >= max_hist_sites:
            break

        arr = np.asarray(vals)  # shape typically (ns, ...)
        if arr.ndim == 1:
            # Rare, but plot directly
            plt.figure(figsize=(6.0, 4.0))
            plt.hist(arr, bins=50, alpha=0.85, density=True)
            plt.xlabel(site)
            plt.ylabel("Density")
            plt.title(f"Posterior samples: {site}")
            plt.grid(True, alpha=0.25)
            _savefig(out_dir / f"{site}.png")
            plotted += 1
            continue

        # Typical case: first dim = num samples
        ns = arr.shape[0]
        elem_shape = arr.shape[1:]

        if np.prod(elem_shape) == 1:
            x = arr.reshape(ns)
            plt.figure(figsize=(6.0, 4.0))
            plt.hist(x, bins=50, alpha=0.85, density=True)
            plt.xlabel(site)
            plt.ylabel("Density")
            plt.title(f"Posterior samples: {site}")
            plt.grid(True, alpha=0.25)
            _savefig(out_dir / f"{site}.png")
            plotted += 1
            continue

        # Vector / tensor-valued site -> create a combined plot for first K flattened components
        k = int(min(max_vector_elements_per_site, np.prod(elem_shape)))
        flat = arr.reshape(ns, -1)

        plt.figure(figsize=(7.5, 4.8))
        for j in range(k):
            plt.hist(flat[:, j], bins=40, alpha=0.35, density=True, label=f"{site}[{j}]")
        plt.xlabel(site)
        plt.ylabel("Density")
        plt.title(f"Posterior samples (first {k} components): {site}")
        if k <= 6:
            plt.legend(fontsize=8)
        plt.grid(True, alpha=0.25)
        _savefig(out_dir / f"{site}.png")
        plotted += 1


def plot_posterior_summary_errorbars(samples_np: dict, out_path: Path):
    """
    Compact summary figure for scalar/global parameters: mean ± 2 std.
    """
    rows = []
    for site, vals in samples_np.items():
        arr = np.asarray(vals)
        if arr.ndim >= 2 and np.prod(arr.shape[1:]) != 1:
            # skip vector-valued parameters in compact summary
            continue
        x = arr.reshape(arr.shape[0]) if arr.ndim >= 1 else np.asarray([arr])
        rows.append((site, float(np.mean(x)), float(np.std(x))))

    if len(rows) == 0:
        return

    names = [r[0] for r in rows]
    means = np.array([r[1] for r in rows])
    stds  = np.array([r[2] for r in rows])

    y = np.arange(len(names))

    plt.figure(figsize=(8.5, max(4.0, 0.42 * len(names) + 1.2)))
    plt.errorbar(means, y, xerr=2.0 * stds, fmt='o', capsize=3)
    plt.yticks(y, names)
    plt.xlabel(r"Posterior mean $\pm$ 2$\sigma$")
    plt.ylabel("Parameter")
    plt.title("Posterior summary (global/scalar parameters)")
    plt.grid(True, axis="x", alpha=0.25)
    _savefig(out_path)

# Add these functions to baseline_regression.py after the existing plotting functions

def plot_beta_posterior_stage1(guide, model_closure, show_prior=True, ns=3000):
    """
    Plot the posterior distribution of beta parameter for Stage-1 model.
    """
    # Sample beta from the posterior
    with torch.no_grad():
        samples = sample_posterior_sites(guide, model_closure, num_samples=ns, site_names=["beta"])
    
    beta_samples = samples["beta"].numpy().flatten()
    
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Posterior
    from scipy.stats import gaussian_kde
    post_kde = gaussian_kde(beta_samples)
    post_mean = beta_samples.mean()
    post_sd = beta_samples.std()
    
    x_min = post_mean - 4*post_sd
    x_max = post_mean + 4*post_sd
    xs = np.linspace(x_min, x_max, 500)
    
    pdf_post = post_kde(xs)
    ax.plot(xs, pdf_post, label=f'Posterior ($\\mu={post_mean:.2f}, \\sigma={post_sd:.2f}$)', 
            linewidth=2.5, color='blue')
    ax.fill_between(xs, pdf_post, alpha=0.3, color='blue')
    
    # Prior: N(1.0, 1.0) from your model
    if show_prior:
        from scipy.stats import norm
        prior_mean, prior_std = 1.0, 1.0  # From your model priors
        xs_prior = np.linspace(xs.min(), xs.max(), 500)
        pdf_prior = norm.pdf(xs_prior, prior_mean, prior_std)
        ax.plot(xs_prior, pdf_prior, label=f'Prior N({prior_mean:.1f}, {prior_std:.1f})', 
                linewidth=2, linestyle='--', color='red', alpha=0.7)
    
    ax.set_xlabel(r'$\beta$ (path loss exponent)')
    ax.set_ylabel(r'Probability density')
    ax.set_title(r'Posterior Distribution of $\beta$')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_prior_vs_posterior_stage1(guide, model_closure, param_name, display_name, prior_params, ns=3000):
    """
    Plot prior vs posterior for Stage-1 parameters.
    """
    # Sample from posterior
    with torch.no_grad():
        samples = sample_posterior_sites(guide, model_closure, num_samples=ns, site_names=[param_name])
    
    post_samples = samples[param_name].numpy().flatten()
    
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Posterior
    from scipy.stats import gaussian_kde
    post_kde = gaussian_kde(post_samples)
    post_mean = post_samples.mean()
    post_sd = post_samples.std()
    
    x_min = post_mean - 4*post_sd
    x_max = post_mean + 4*post_sd
    xs = np.linspace(x_min, x_max, 500)
    
    pdf_post = post_kde(xs)
    ax.plot(xs, pdf_post, label=f'Posterior ($\\mu={post_mean:.2f}, \\sigma={post_sd:.2f}$)', 
            linewidth=2.5, color='blue')
    ax.fill_between(xs, pdf_post, alpha=0.3, color='blue')
    
    # Prior
    from scipy.stats import norm, halfnorm
    if prior_params['type'] == 'normal':
        pdf_prior = norm.pdf(xs, prior_params['loc'], prior_params['scale'])
        label = f"Prior N({prior_params['loc']:.1f}, {prior_params['scale']:.1f})"
    elif prior_params['type'] == 'halfnormal':
        pdf_prior = halfnorm.pdf(xs, scale=prior_params['scale'])
        label = f"Prior HalfN({prior_params['scale']:.1f})"
    
    ax.plot(xs, pdf_prior, label=label, linewidth=2, linestyle='--', color='red', alpha=0.7)
    
    ax.set_xlabel(f'${display_name}$')
    ax.set_ylabel(r'Probability Density')
    ax.set_title(f'Prior vs Posterior: {display_name}')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_predicted_vs_observed_stage1(y_true, y_mean):
    """
    Plot predicted vs observed for Stage-1.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    yt = y_true.detach().cpu().numpy()
    ym = y_mean.detach().cpu().numpy()
    
    ax.scatter(yt, ym, s=30, alpha=0.6, edgecolors='k', linewidth=0.25)
    
    # Perfect prediction line
    lo = min(yt.min(), ym.min())
    hi = max(yt.max(), ym.max())
    ax.plot([lo, hi], [lo, hi], 'r--', linewidth=2, label=r'Perfect prediction')
    
    # Compute R²
    from sklearn.metrics import r2_score
    r2 = r2_score(yt, ym)
    
    ax.set_xlabel(r'Observed RSSI (dBm)')
    ax.set_ylabel(r'Predicted mean (dBm)')
    ax.set_title(r'Stage-1 Calibration: Predicted vs Observed')
    ax.text(0.05, 0.95, f'$R^2 = {r2:.3f}$', transform=ax.transAxes, fontsize=11, 
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    return fig


def plot_distance_sweep_stage1(pred_dict, filter_power, filter_freq, antenna_id):
    """
    Plot RSSI vs distance sweep for Stage-1 with Friis comparison.
    """
    df_use = pred_dict["df_use"]
    y_true = pred_dict["tensors"][0].detach().cpu().numpy()
    D = pred_dict["tensors"][3].detach().cpu().numpy()
    
    y_mean = pred_dict["y_mean"].detach().cpu().numpy()
    y_lo = pred_dict["y_lo"].detach().cpu().numpy()
    y_hi = pred_dict["y_hi"].detach().cpu().numpy()
    
    mu_mean = pred_dict["mu_mean"].detach().cpu().numpy()
    mu_lo = pred_dict["mu_lo"].detach().cpu().numpy()
    mu_hi = pred_dict["mu_hi"].detach().cpu().numpy()
    
    # Sort by distance for plotting
    sort_idx = np.argsort(D)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Observed data
    ax.scatter(D, y_true, s=40, alpha=0.7, edgecolors='k', linewidths=0.5, 
               label='Observed', zorder=3)
    
    # Posterior predictive
    ax.plot(D[sort_idx], y_mean[sort_idx], linewidth=2.5, color='blue',
            label='Posterior predictive (mean)', zorder=2)
    ax.fill_between(D[sort_idx], y_lo[sort_idx], y_hi[sort_idx], 
                    alpha=0.3, color='blue', label='95% CI', zorder=1)
    
    # Physics mean (mu_dry)
    ax.plot(D[sort_idx], mu_mean[sort_idx], linewidth=1.6, linestyle='--', 
            color='orange', label=r'Physics mean ($\mu_{dry}$)', zorder=2, alpha=0.8)
    ax.fill_between(D[sort_idx], mu_lo[sort_idx], mu_hi[sort_idx], 
                    alpha=0.2, color='orange', label=r'$\mu_{dry}$ 95\% CI', zorder=1)
    
    ax.set_xlabel('Distance [m]')
    ax.set_ylabel('RSSI [dBm]')
    ax.set_title(f'Stage-1 RSSI vs Distance (Antenna {antenna_id}): '
                 f'$P_{{TX}}={filter_power:.1f}$ dBm, '
                 f'$f={filter_freq:.0f}$ MHz')
    ax.legend(frameon=True, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------------- IO HELPERS ---------------------------------------------------------- #
def _tensor_to_jsonable(obj):
    """
    Recursively convert torch tensors / numpy arrays to JSON-serializable objects.
    """
    if isinstance(obj, torch.Tensor):
        x = obj.detach().cpu().numpy()
        if x.ndim == 0:
            return float(x)
        return x.tolist()
    if isinstance(obj, np.ndarray):
        if obj.ndim == 0:
            return float(obj)
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _tensor_to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tensor_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def save_json(path: Path, payload: dict):
    """
    Save JSON with pretty formatting.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_tensor_to_jsonable(payload), f, indent=2, ensure_ascii=False)
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------------- CLI -------------------------------------------------------------- #
def _parse_args():
    p = argparse.ArgumentParser(
        description="Stage-1 dry-soil baseline regression (Sections 4 / 4.1 / 4.4) with training scheme + plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Core input/output
    p.add_argument("--csv", type=str, default=None,
                   help="Path to a single dry-soil dataset CSV (single-file mode).")
    p.add_argument("--data_dir", type=str, default=None,
                   help="Folder containing multiple CSVs to concatenate (notebook-style import mode).")
    p.add_argument("--csv_pattern", type=str, default="*.csv",
                   help="Glob pattern used with --data_dir (e.g., '*.csv', '*dry*.csv').")
    p.add_argument("--csv_recursive", action="store_true",
                   help="Recursively search subfolders when using --data_dir.")
    p.add_argument("--no_source_file_col", action="store_true",
                   help="Do not add `source_file` column when concatenating multiple CSVs.")
    p.add_argument("--out_dir", type=str, default="artifacts_stage1",
                   help="Output directory for posterior files, metrics, and figures.")

    # Training controls
    p.add_argument("--steps", type=int, default=6000, help="Total SVI steps (used by training scheme).")
    p.add_argument("--lr", type=float, default=5e-3, help="Base learning rate.")
    p.add_argument("--seed", type=int, default=0, help="Random seed.")
    p.add_argument("--training_scheme", type=str, default="three_phase", choices=["single", "three_phase"],
                   help="SVI training schedule.")
    p.add_argument("--quiet", action="store_true", help="Reduce console output.")

    # Data / schema
    p.add_argument("--force_monostatic", action="store_true", help="Treat as monostatic even if tx_ant/rx_ant exist.")
    p.add_argument("--keep_only_ant", type=int, default=None, help="If set, keep only this antenna id.")
    p.add_argument("--require_tx_eq_rx", action="store_true", help="If bistatic, require tx_ant==rx_ant==keep_only_ant.")

    # Likelihood knobs (Eq. 7)
    p.add_argument("--rssi_resolution_db", type=float, default=DEFAULT_RSSI_RESOLUTION_DB,
                   help="RSSI quantization step Δ in dB.")
    p.add_argument("--replica_M", type=int, default=1,
                   help="Replica averaging factor M used in sigma0 ≈ Δ/sqrt(12M).")

    # Model option
    p.add_argument("--learn_rssi_offset", action="store_true",
                   help="Learn per-RX additive RSSI offsets (OFF by default to stay close to Eq. (5)).")

    # Posterior / predictive sampling
    p.add_argument("--posterior_samples", type=int, default=5000,
                   help="Posterior samples for export summary / diagnostics.")
    p.add_argument("--ppc_samples", type=int, default=800,
                   help="Posterior predictive samples for PPC plots and metrics.")

    # Plot controls
    p.add_argument("--skip_plots", action="store_true", help="Skip figure generation (exports only).")
    p.add_argument("--ppc_color_by", type=str, default=None,
                   help="Optional dataframe column name to color the observed scatter in RSSI-vs-D plot.")
    p.add_argument("--write_flags_md", action="store_true",
                   help="Write a markdown file documenting execution flags into --out_dir.")

    args = p.parse_args()
    if args.csv is None and args.data_dir is None:
        p.error("You must provide either --csv (single file) or --data_dir (folder of CSVs).")
    return args
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------------- MAIN ------------------------------------------------------------- #
def main():
    args = _parse_args()
    verbose = not args.quiet

    out_dir = Path(args.out_dir)
    figs_dir = out_dir / "figures"
    post_dir = figs_dir / "posterior_histograms"
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    if args.write_flags_md:
        write_cli_flag_guide_markdown(out_dir / "EXECUTION_FLAGS.md")
        if verbose:
            print(f"[OK] Wrote CLI flag guide to: {out_dir / 'EXECUTION_FLAGS.md'}")

    # ------------------------------ #
    # Load data (single CSV or notebook-style multi-CSV concat)
    # ------------------------------ #
    df = load_experiment_dataframe(
        csv=args.csv,
        data_dir=args.data_dir,
        pattern=args.csv_pattern,
        recursive=args.csv_recursive,
        include_filename_col=(not args.no_source_file_col),
        verbose=verbose,
    )
    if verbose:
        if args.csv is not None:
            print(f"[INFO] Input mode: single CSV -> {args.csv}")
        else:
            print(f"[INFO] Input mode: folder concat -> {args.data_dir} | pattern={args.csv_pattern} | recursive={args.csv_recursive}")
        print(f"[INFO] Shape: {df.shape}")
        print(f"[INFO] Columns: {list(df.columns)}")

    # ------------------------------ #
    # Train Stage-1 (dry baseline)
    # ------------------------------ #
    guide, mapping, tensors, train_info = fit_stage1_dry(
        df,
        total_steps=args.steps,
        lr=args.lr,
        seed=args.seed,
        tie_rx_to_tx=True,
        learn_rssi_offset=args.learn_rssi_offset,
        force_monostatic=args.force_monostatic,
        keep_only_ant=args.keep_only_ant,
        require_tx_eq_rx=args.require_tx_eq_rx,
        rssi_resolution_db=args.rssi_resolution_db,
        replica_M=args.replica_M,
        training_scheme=args.training_scheme,
        verbose=verbose,
    )

    # Rebuild the same closure for posterior sampling / exports
    model_closure = _build_stage1_model_closure(
        tensors,
        tie_rx_to_tx=True,
        learn_rssi_offset=args.learn_rssi_offset,
        rssi_resolution_db=args.rssi_resolution_db,
        replica_M=args.replica_M,
    )

    # ------------------------------ #
    # Posterior exports for next stage
    # ------------------------------ #
    posterior_pt = out_dir / "posterior_stage1_dry.pt"
    save_posterior_for_next_stage(
        posterior_pt,
        guide=guide,
        mapping=mapping,
        model_closure=model_closure,
        num_samples=args.posterior_samples,
    )
    if verbose:
        print(f"[OK] Saved posterior summary to: {posterior_pt}")

    samples_npz = out_dir / "posterior_stage1_dry_samples.npz"
    export_sites = [
        "beta", "L_pol", "alpha_dry", "sigma_rx",
        "mu_GTX", "sigma_GTX", "mu_CL", "sigma_CL", "mu_RCS", "sigma_RCS",
        "G_TX", "C_TX", "RCS_tag", "alpha_rx",
    ]
    export_posterior_samples_npz(
        samples_npz,
        guide=guide,
        model_closure=model_closure,
        num_samples=max(args.posterior_samples, 4000),
        site_names=export_sites,
    )
    if verbose:
        print(f"[OK] Saved posterior raw samples to: {samples_npz}")

    # Also store a torch guide state / params snapshot (sometimes useful for reproducibility)
    param_store_path = out_dir / "pyro_param_store.pt"
    pyro.get_param_store().save(str(param_store_path))
    if verbose:
        print(f"[OK] Saved Pyro param store to: {param_store_path}")

    # ------------------------------ #
    # Posterior predictive diagnostics
    # ------------------------------ #
    ppc = posterior_predictive_stage1_dry(
        df=df,
        guide=guide,
        mapping=mapping,
        ns=args.ppc_samples,
    )
    y_true = ppc["tensors"][0]
    metrics = validation_metrics(y_true, ppc["y_mean"], ppc["y_lo"], ppc["y_hi"])

    # ------------------------------ #
    # Posterior summaries (JSON)
    # ------------------------------ #
    site_names_summary = [
        "beta", "L_pol", "alpha_dry", "sigma_rx",
        "mu_GTX", "sigma_GTX", "mu_CL", "sigma_CL", "mu_RCS", "sigma_RCS",
        "G_TX", "C_TX", "RCS_tag", "alpha_rx"
    ]
    post_summ = posterior_summary(
        guide=guide,
        model_fn=model_closure,
        model_args=tuple(),
        num_samples=min(args.posterior_samples, 4000),
        site_names=site_names_summary,
        device="cpu"
    )

    run_summary = {
        "args": vars(args),
        "mapping": mapping,
        "train_info": train_info,
        "metrics_train_set_ppc": metrics,
        "posterior_summary": post_summ,
        "data_summary": {
            "n_rows_total": int(df.shape[0]),
            "n_rows_used_after_filter": int(ppc["df_use"].shape[0]),
            "columns": list(df.columns),
        }
    }
    save_json(out_dir / "run_summary.json", run_summary)
    if verbose:
        print(f"[OK] Saved run summary JSON to: {out_dir / 'run_summary.json'}")
        print(f"[INFO] Training-set PPC metrics: {metrics}")

    # ------------------------------ #
    # Plots
    # ------------------------------ #
    if not args.skip_plots:
        # 1) Training curve
        plot_training_curve(
            train_info["losses"],
            figs_dir / "training_curve_elbo.png",
            phase_ranges=train_info.get("phase_ranges", None),
            smoothing_window=100,
        )

        # 2) PPC RSSI vs D
        plot_posterior_predictive_vs_distance(
            ppc,
            figs_dir / "posterior_predictive_rssi_vs_distance.png",
            color_by=args.ppc_color_by,
        )

        # 3) Residuals vs D
        plot_residuals_vs_distance(
            ppc,
            figs_dir / "residuals_vs_distance.png",
        )

        # 4) Posterior parameter histograms
        #    (we reuse raw guide samples directly, rather than reloading the npz)
        post_samples_for_plots = sample_posterior_sites(
            guide, model_closure,
            num_samples=min(max(args.posterior_samples, 2500), 8000),
            site_names=export_sites
        )
        post_samples_for_plots_np = {k: v.numpy() for k, v in post_samples_for_plots.items()}

        plot_posterior_histograms(
            post_samples_for_plots_np,
            post_dir,
            max_hist_sites=30,
            max_vector_elements_per_site=8,
        )

        # 5) Compact scalar summary
        plot_posterior_summary_errorbars(
            post_samples_for_plots_np,
            figs_dir / "posterior_summary_scalar_params.png",
        )

        # Additional plots matching your regression1 workflow
    
        # 1) Beta posterior
        fig_beta = plot_beta_posterior_stage1(guide, model_closure, show_prior=True)
        _savefig(figs_dir / "beta_posterior_stage1.png")
        
        # 2) Prior vs posterior plots for key parameters
        prior_configs = {
            "mu_GTX": {"type": "normal", "loc": 6.0, "scale": 2.0},
            "mu_CL": {"type": "normal", "loc": 3.0, "scale": 2.5}, 
            "mu_RCS": {"type": "normal", "loc": -1.0, "scale": 5.0},
            "sigma_GTX": {"type": "halfnormal", "scale": 2.0},
            "L_pol": {"type": "normal", "loc": 6.0, "scale": 0.5}
        }
        
        for param, config in prior_configs.items():
            try:
                fig = plot_prior_vs_posterior_stage1(guide, model_closure, param, 
                                                    param.replace("_", "_{") + "}", config)
                _savefig(figs_dir / f"prior_vs_posterior_{param}.png")
            except KeyError:
                continue  # Skip if parameter not found
        
        # 3) Predicted vs observed
        fig_pred = plot_predicted_vs_observed_stage1(y_true, ppc["y_mean"])
        _savefig(figs_dir / "predicted_vs_observed_stage1.png")
        
        # 4) Distance sweep for specific conditions
        antenna_id = args.keep_only_ant or 2
        fig_sweep = plot_distance_sweep_stage1(ppc, filter_power=29.0, filter_freq=865.7, antenna_id=antenna_id)
        _savefig(figs_dir / "distance_sweep_stage1.png")

        if verbose:
            print(f"[OK] Figures saved under: {figs_dir}")

    # ------------------------------ #
    # Friendly end message
    # ------------------------------ #
    print("\n" + "=" * 130)
    print("[DONE] Stage-1 dry baseline regression completed.")
    print(f"       Posterior summary : {posterior_pt}")
    print(f"       Posterior samples : {samples_npz}")
    print(f"       Run summary JSON  : {out_dir / 'run_summary.json'}")
    if not args.skip_plots:
        print(f"       Figures           : {figs_dir}")
    print("=" * 130)


if __name__ == "__main__":
    main()
# =================================================================================================================================== #
