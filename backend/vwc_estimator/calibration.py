"""
Post-hoc recalibration module — B3.

Two methods, both fit on a CALIBRATION set and applied to a TEST set:

  variance_recalibration
      Finds scalar s so that the interval [mu ± z_{1-alpha/2} · s · sigma]
      achieves the target coverage on the calibration set (binary search).
      Stable at small N; well-defined at alpha=0.05 (95%) for any n_cal >= 2.

  split_conformal
      Returns q = (ceil((n+1)(1-alpha))/n)-th empirical quantile of normalised
      residuals r_i = |y_i - mu_i| / max(sigma_i, eps).
      Provably achieves marginal coverage >= 1-alpha when cal set is i.i.d.
      NOTE: requires n_cal >= ceil((1-alpha)^{-1} - 1).  For alpha=0.05
      (95%) that is n_cal >= 19.  With the 80/10/10 split the cal fold has
      ~24 rows, satisfying this.

Calibration set MUST be disjoint from both training and test.
With the 80/10/10 split: cal set = wet_cal.csv / baseline_cal.csv etc.

Usage
-----
    result = calibrate_and_report(
        mu_cal, sigma_cal, y_cal,
        mu_test, sigma_test, y_test,
        alpha=0.05, label="VWC (%VWC)", n_boot=2000, seed=42
    )
    # result["variance"]["test_metrics"]  — recalibrated test metrics
    # result["conformal"]["test_metrics"] — conformal test metrics
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    from metrics_utils import bootstrap_metric_cis
    _HAS_BOOTSTRAP = True
except ImportError:
    _HAS_BOOTSTRAP = False


# ---------------------------------------------------------------------------
# Core calibration routines
# ---------------------------------------------------------------------------

def variance_recalibration(
    mu_cal: np.ndarray,
    sigma_cal: np.ndarray,
    y_cal: np.ndarray,
    target_coverage: float = 0.95,
    eps: float = 1e-8,
) -> float:
    """
    Binary search for scalar s such that the fraction of calibration points
    in [mu ± z * s * sigma] equals target_coverage.

    Returns s (positive float).  If the search fails, returns 1.0.
    """
    z = _z_score(target_coverage)

    def _coverage(s: float) -> float:
        lo = mu_cal - z * s * np.maximum(sigma_cal, eps)
        hi = mu_cal + z * s * np.maximum(sigma_cal, eps)
        return float(np.mean((y_cal >= lo) & (y_cal <= hi)))

    # Binary search on [s_lo, s_hi]
    s_lo, s_hi = 1e-4, 50.0
    if _coverage(s_hi) < target_coverage:
        warnings.warn(
            f"variance_recalibration: even s={s_hi:.0f} misses target "
            f"{target_coverage:.2%}; returning s={s_hi:.0f}.",
            RuntimeWarning, stacklevel=2,
        )
        return s_hi

    for _ in range(60):
        s_mid = (s_lo + s_hi) / 2.0
        if _coverage(s_mid) >= target_coverage:
            s_hi = s_mid
        else:
            s_lo = s_mid
        if s_hi - s_lo < 1e-6:
            break

    return float(s_hi)


def split_conformal(
    mu_cal: np.ndarray,
    sigma_cal: np.ndarray,
    y_cal: np.ndarray,
    alpha: float = 0.05,
    eps: float = 1e-8,
) -> float:
    """
    Compute the split-conformal quantile q of normalised residuals.

    r_i = |y_i - mu_i| / max(sigma_i, eps)
    q   = ceil((n+1)(1-alpha)) / n -th empirical quantile of {r_i}

    For n_cal < ceil(1/(alpha) - 1) the interval is infinite (undefined).
    Returns float(np.inf) in that case with a warning.
    """
    n = len(y_cal)
    r = np.abs(y_cal - mu_cal) / np.maximum(sigma_cal, eps)

    q_idx = int(np.ceil((n + 1) * (1.0 - alpha)))
    if q_idx > n:
        warnings.warn(
            f"split_conformal: n_cal={n} is too small for alpha={alpha:.2f} "
            f"(need n_cal >= {int(np.ceil(1.0 / alpha - 1))}). "
            "Returning inf (interval undefined at this coverage).",
            RuntimeWarning, stacklevel=2,
        )
        return float("inf")

    q_level = float(q_idx) / float(n)
    return float(np.quantile(r, min(q_level, 1.0)))


# ---------------------------------------------------------------------------
# Apply & evaluate
# ---------------------------------------------------------------------------

def apply_variance(
    mu: np.ndarray,
    sigma: np.ndarray,
    s: float,
    alpha: float = 0.05,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lo, hi) for the recalibrated interval mu ± z * s * sigma."""
    z = _z_score(1.0 - alpha)
    margin = z * s * np.maximum(sigma, eps)
    return mu - margin, mu + margin


def apply_conformal(
    mu: np.ndarray,
    sigma: np.ndarray,
    q: float,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lo, hi) for the conformal interval mu ± q * sigma."""
    margin = q * np.maximum(sigma, eps)
    return mu - margin, mu + margin


def interval_metrics(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    mu: np.ndarray,
    confidence_levels=(0.50, 0.80, 0.90, 0.95),
) -> Dict:
    """Coverage (PICP), mean width, MAE, RMSE, R² for a given interval."""
    residuals = y_true - mu
    mae  = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    picp = float(np.mean((y_true >= lo) & (y_true <= hi)))
    width = float(np.mean(hi - lo))
    return {
        "N":     int(len(y_true)),
        "mae":   mae,
        "rmse":  rmse,
        "r2":    r2,
        "picp":  picp,
        "mean_interval_width": width,
    }


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def calibrate_and_report(
    mu_cal:    np.ndarray,
    sigma_cal: np.ndarray,
    y_cal:     np.ndarray,
    mu_test:   np.ndarray,
    sigma_test: np.ndarray,
    y_test:    np.ndarray,
    alpha: float = 0.05,
    label: str = "metric",
    n_boot: int = 2000,
    seed: int = 42,
    y_pred_samples_test: Optional[np.ndarray] = None,
) -> Dict:
    """
    Fit both recalibration methods on the cal set, apply to the test set,
    and return a structured results dict.

    Parameters
    ----------
    mu_cal, sigma_cal, y_cal        : calibration predictions + ground truth
    mu_test, sigma_test, y_test     : test predictions + ground truth
    alpha                           : error rate (0.05 → 95 % target)
    label                           : human-readable description for logs
    y_pred_samples_test             : [n_posterior_samples, N_test] optional,
                                      used to compute raw NLPD before calibration
    """
    y_cal   = np.asarray(y_cal,   dtype=float)
    mu_cal  = np.asarray(mu_cal,  dtype=float)
    s_cal   = np.asarray(sigma_cal, dtype=float)
    y_test  = np.asarray(y_test,  dtype=float)
    mu_test = np.asarray(mu_test, dtype=float)
    s_test  = np.asarray(sigma_test, dtype=float)

    n_cal  = len(y_cal)
    n_test = len(y_test)
    target = 1.0 - alpha

    # ── Variance recalibration ─────────────────────────────────────────────
    s_var = variance_recalibration(mu_cal, s_cal, y_cal, target_coverage=target)
    lo_var_cal, hi_var_cal   = apply_variance(mu_cal,  s_cal,  s_var, alpha)
    lo_var_test, hi_var_test = apply_variance(mu_test, s_test, s_var, alpha)

    # ── Split conformal ────────────────────────────────────────────────────
    q_conf = split_conformal(mu_cal, s_cal, y_cal, alpha=alpha)
    if np.isinf(q_conf):
        lo_conf_cal, hi_conf_cal   = np.full_like(mu_cal,  -np.inf), np.full_like(mu_cal,  np.inf)
        lo_conf_test, hi_conf_test = np.full_like(mu_test, -np.inf), np.full_like(mu_test, np.inf)
    else:
        lo_conf_cal, hi_conf_cal   = apply_conformal(mu_cal,  s_cal,  q_conf)
        lo_conf_test, hi_conf_test = apply_conformal(mu_test, s_test, q_conf)

    # ── Raw intervals (unadjusted, alpha = 0.05, z = 1.96) ────────────────
    z = _z_score(target)
    lo_raw_test = mu_test - z * s_test
    hi_raw_test = mu_test + z * s_test

    # ── Bootstrap CIs for all test metrics ────────────────────────────────
    boot_raw  = _maybe_boot(y_test, mu_test, lo_raw_test,  hi_raw_test,  n_boot, seed)
    boot_var  = _maybe_boot(y_test, mu_test, lo_var_test,  hi_var_test,  n_boot, seed)
    boot_conf = _maybe_boot(y_test, mu_test, lo_conf_test, hi_conf_test, n_boot, seed)

    raw_test_m  = interval_metrics(y_test, lo_raw_test,  hi_raw_test,  mu_test)
    var_test_m  = interval_metrics(y_test, lo_var_test,  hi_var_test,  mu_test)
    conf_test_m = interval_metrics(y_test, lo_conf_test, hi_conf_test, mu_test)

    _add_boots(raw_test_m,  boot_raw)
    _add_boots(var_test_m,  boot_var)
    _add_boots(conf_test_m, boot_conf)

    # Cal-set in-sample coverage (diagnostic only)
    raw_cal_picp  = float(np.mean((y_cal >= (mu_cal - z * s_cal)) & (y_cal <= (mu_cal + z * s_cal))))
    var_cal_picp  = float(np.mean((y_cal >= lo_var_cal)  & (y_cal <= hi_var_cal)))
    conf_cal_picp = float(np.mean((y_cal >= lo_conf_cal) & (y_cal <= hi_conf_cal)))

    # ── NLPD from raw posterior samples (before calibration) ──────────────
    raw_nlpd: Any = _nlpd_from_samples(y_test, y_pred_samples_test)

    headline = {
        "label":        label,
        "alpha":        alpha,
        "target_coverage_pct": round(target * 100, 1),
        "n_cal":        n_cal,
        "n_test":       n_test,
        "conformal_defined": not np.isinf(q_conf),
    }

    result = {
        "headline":  headline,
        "raw": {
            "test_metrics":    raw_test_m,
            "nlpd_from_posterior_samples": raw_nlpd,
        },
        "variance": {
            "s_scale":         s_var,
            "cal_picp":        raw_cal_picp,
            "cal_picp_recal":  var_cal_picp,
            "test_metrics":    var_test_m,
        },
        "conformal": {
            "q":               q_conf if not np.isinf(q_conf) else "inf",
            "cal_picp":        raw_cal_picp,
            "cal_picp_recal":  conf_cal_picp,
            "test_metrics":    conf_test_m,
            "note": (
                "Not defined (n_cal too small for target alpha)"
                if np.isinf(q_conf) else ""
            ),
        },
    }

    _print_summary(result, label)
    return result


def save_calibration_report(path: Path, report: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _z_score(coverage: float) -> float:
    """z for a two-sided interval with given coverage."""
    from scipy.stats import norm
    return float(norm.ppf((1.0 + coverage) / 2.0))


def _maybe_boot(y_true, mu, lo, hi, n_boot, seed):
    if not _HAS_BOOTSTRAP:
        return {}
    try:
        from metrics_utils import bootstrap_metric_cis
        m = bootstrap_metric_cis(y_true, mu, n_boot=n_boot, seed=seed)
        # Also bootstrap PICP
        rng = np.random.default_rng(seed)
        N = len(y_true)
        boot_picp = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, N, size=N)
            boot_picp[i] = np.mean((y_true[idx] >= lo[idx]) & (y_true[idx] <= hi[idx]))
        m["picp_ci95"] = [float(np.quantile(boot_picp, 0.025)),
                          float(np.quantile(boot_picp, 0.975))]
        return m
    except Exception:
        return {}


def _add_boots(metrics: Dict, boot: Dict) -> None:
    for k in ("mae_ci95", "rmse_ci95", "r2_ci95", "picp_ci95",
              "bootstrap_n_resamples", "bootstrap_seed"):
        if k in boot:
            metrics[k] = boot[k]


def _nlpd_from_samples(y_true, samples):
    if samples is None:
        return "not_available"
    try:
        samples = np.asarray(samples, dtype=float)
        mu = samples.mean(axis=0)
        sd = samples.std(axis=0)
        vals = [
            0.5 * np.log(2 * np.pi * sd[i] ** 2) + 0.5 * ((y_true[i] - mu[i]) / sd[i]) ** 2
            for i in range(len(y_true)) if sd[i] > 1e-8
        ]
        return float(np.mean(vals)) if vals else float("inf")
    except Exception:
        return "not_available"


def _print_summary(result: Dict, label: str) -> None:
    h   = result["headline"]
    raw = result["raw"]["test_metrics"]
    var = result["variance"]["test_metrics"]
    cnf = result["conformal"]["test_metrics"]
    print(
        f"\n[CALIBRATION] {label}  "
        f"n_cal={h['n_cal']}  n_test={h['n_test']}  "
        f"target={h['target_coverage_pct']:.0f}%"
    )
    print(
        f"  Raw:      PICP={raw['picp']:.3f}  MAE={raw['mae']:.4f}  "
        f"Width={raw['mean_interval_width']:.4f}"
    )
    print(
        f"  Variance: PICP={var['picp']:.3f}  s={result['variance']['s_scale']:.3f}  "
        f"Width={var['mean_interval_width']:.4f}"
    )
    if not np.isinf(float(result["conformal"]["q"] if result["conformal"]["q"] != "inf" else np.inf)):
        print(
            f"  Conformal:PICP={cnf['picp']:.3f}  q={result['conformal']['q']:.3f}  "
            f"Width={cnf['mean_interval_width']:.4f}"
        )
    else:
        print("  Conformal: not defined (n_cal too small)")
