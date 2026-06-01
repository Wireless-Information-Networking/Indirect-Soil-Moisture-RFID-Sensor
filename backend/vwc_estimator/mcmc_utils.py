"""
Sequential multi-chain MCMC utilities for Pyro (PyTorch-based).

DESIGN NOTE — divergences
    Pyro does NOT support extra_fields=("diverging",) — that is the NumPyro API.
    This module attempts to extract divergences via mcmc.diagnostics() and NUTS
    kernel internals; if neither path works in the installed Pyro version it
    reports "not_available" and continues.  It will NEVER crash on the divergence
    call.

DESIGN NOTE — multi-chain
    Pyro's MCMC(num_chains>1) uses multiprocessing/pickling, which fails for
    closure-based models on Windows.  We run N independent MCMC(num_chains=1)
    calls in a Python for-loop, each with a distinct seed, then stack the
    resulting sample dicts to shape [n_chains, n_samples, *event_shape].
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import torch
import pyro
from pyro.infer import MCMC, NUTS


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_mcmc_sequential(
    model_closure,
    *,
    num_chains: int = 4,
    num_samples: int = 2000,
    num_warmup: int = 1000,
    max_tree_depth: int = 10,
    base_seed: int = 0,
    verbose: bool = True,
    stage_name: str = "mcmc",
) -> Tuple[Dict[str, torch.Tensor], List[Dict]]:
    """
    Run *num_chains* independent chains sequentially, each seeded with
    base_seed + chain_index.

    Returns
    -------
    stacked_samples : dict  {site: tensor([n_chains, n_samples, *event_shape])}
    chain_meta      : list  [{chain, seed, divergences, sampling_time_s}, ...]
    """
    chain_samples: List[Dict[str, torch.Tensor]] = []
    chain_meta: List[Dict] = []

    for c in range(num_chains):
        seed = base_seed + c
        pyro.set_rng_seed(seed)
        pyro.clear_param_store()

        if verbose:
            print(f"\n[MCMC-{stage_name.upper()}] Chain {c + 1}/{num_chains}  seed={seed}")

        t0 = time.time()
        nuts = NUTS(
            model_closure,
            max_tree_depth=max_tree_depth,
            jit_compile=False,
            ignore_jit_warnings=True,
        )
        mcmc = MCMC(
            nuts,
            num_samples=num_samples,
            warmup_steps=num_warmup,
            num_chains=1,
            mp_context=None,
            disable_progbar=not verbose,
        )
        mcmc.run()
        t1 = time.time()

        chain_samples.append(mcmc.get_samples())
        divs = _safe_get_divergences(mcmc, c, verbose)

        chain_meta.append({
            "chain":           c,
            "seed":            seed,
            "divergences":     divs,
            "sampling_time_s": round(t1 - t0, 1),
        })

        if verbose:
            d_str = str(divs) if divs != "not_available" else "n/a"
            print(
                f"[MCMC-{stage_name.upper()}] Chain {c + 1} done in "
                f"{t1 - t0:.1f}s | divergences={d_str}"
            )

    # Stack to {site: [n_chains, n_samples, *event_shape]}
    stacked: Dict[str, torch.Tensor] = {
        site: torch.stack([ch[site] for ch in chain_samples], dim=0)
        for site in chain_samples[0]
    }
    return stacked, chain_meta


def pool_samples(stacked: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Flatten stacked [n_chains, n_samples, *shape] → [n_chains*n_samples, *shape]
    for use in posterior predictive, which expects a flat sample dict.
    """
    return {
        site: v.reshape(-1, *v.shape[2:]) if v.ndim > 2 else v.reshape(-1)
        for site, v in stacked.items()
    }


def compute_chain_diagnostics(
    stacked: Dict[str, torch.Tensor],
    chain_meta: List[Dict],
) -> Dict[str, Any]:
    """
    Compute per-site R-hat (split) and ESS from stacked chains, plus a
    scalar health summary.

    Parameters
    ----------
    stacked    : {site: tensor([n_chains, n_samples, *event_shape])}
    chain_meta : list returned by run_mcmc_sequential

    Returns
    -------
    dict suitable for JSON serialisation and inclusion in run_summary.
    """
    try:
        from pyro.ops.stats import effective_sample_size
        try:
            from pyro.ops.stats import split_gelman_rubin as _rhat_fn
        except ImportError:
            from pyro.ops.stats import gelman_rubin as _rhat_fn  # type: ignore
    except ImportError:
        return {
            "error": "pyro.ops.stats not available",
            "chain_count": len(chain_meta),
        }

    rhat_dict: Dict = {}
    ess_dict: Dict  = {}
    skipped: List   = []

    for site, samples in stacked.items():
        if samples.ndim < 2:
            skipped.append(site)
            continue
        try:
            rh = _rhat_fn(samples, chain_dim=0, sample_dim=1)
            es = effective_sample_size(samples, chain_dim=0, sample_dim=1)
            rhat_dict[site] = _scalar_or_list(rh)
            ess_dict[site]  = _scalar_or_list(es)
        except Exception as exc:
            skipped.append(f"{site}: {exc}")

    max_rhat = _extreme({k: v for k, v in rhat_dict.items()}, max, float("nan"))
    min_ess  = _extreme({k: v for k, v in ess_dict.items()},  min, float("nan"))

    div_vals = [m["divergences"] for m in chain_meta]
    if all(isinstance(d, int) for d in div_vals):
        total_divs: Any = int(sum(div_vals))
    else:
        total_divs = "not_available"

    n_chains  = len(chain_meta)
    n_samples = list(stacked.values())[0].shape[1] if stacked else 0

    print(
        f"[MCMC HEALTH] chains={n_chains} | max R-hat={max_rhat:.3f} | "
        f"min ESS={min_ess:.0f} | divergences={total_divs}"
    )

    return {
        "rhat":              rhat_dict,
        "ess":               ess_dict,
        "max_rhat":          max_rhat,
        "min_ess":           min_ess,
        "total_divergences": total_divs,
        "chain_count":       n_chains,
        "samples_per_chain": n_samples,
        "chain_meta":        chain_meta,
        "skipped_sites":     skipped,
    }


# ---------------------------------------------------------------------------
# Divergence helpers — no crashing allowed
# ---------------------------------------------------------------------------

def _safe_get_divergences(mcmc: MCMC, chain_idx: int, verbose: bool) -> Any:
    """Try to extract divergence count.  Returns int or 'not_available'."""

    # Method 1: mcmc.diagnostics() — Pyro 1.9 returns
    #   {'site': OrderedDict({'n_eff': ..., 'r_hat': ...}), ...,
    #    'divergences': {'chain 0': [divergence_indices...]},
    #    'acceptance rate': {'chain 0': float}}
    try:
        diags = mcmc.diagnostics()
        if isinstance(diags, dict) and "divergences" in diags:
            div_val = diags["divergences"]
            if isinstance(div_val, dict):
                # Sum up divergence counts across all chains
                total = sum(len(v) if isinstance(v, list) else int(v)
                            for v in div_val.values())
                return total
            return int(div_val)
    except Exception:
        pass

    # Method 2: NUTS kernel internal _divergences list / diagnostics()
    try:
        kernel = mcmc.kernel
        if hasattr(kernel, "_divergences") and kernel._divergences is not None:
            return int(len(kernel._divergences))
        if hasattr(kernel, "diagnostics"):
            k_diags = kernel.diagnostics()
            if isinstance(k_diags, dict):
                for key in ("divergences", "num_divergences"):
                    if key in k_diags:
                        return int(k_diags[key])
    except Exception:
        pass

    return "not_available"


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------

def _scalar_or_list(t: torch.Tensor) -> Any:
    a = t.detach().cpu().numpy()
    if a.ndim == 0 or a.size == 1:
        return float(a.flat[0])
    return a.tolist()


def _extreme(d: Dict, fn, default: float) -> float:
    vals: List[float] = []
    for v in d.values():
        if isinstance(v, list):
            vals.extend(_flat(v))
        else:
            vals.append(float(v))
    return fn(vals) if vals else default


def _flat(lst):
    for item in lst:
        if isinstance(item, list):
            yield from _flat(item)
        else:
            yield float(item)
