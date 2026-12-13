"""Locally-Weighted Spatial Conformal Prediction and Gaussian UQ baselines.

Implements finite-sample split conformal, locally-scaled conformal, and
spatially-weighted conformal prediction intervals (Barber et al. 2023; Mao et al.
2024) using strictly out-of-fold calibration residuals inside each training fold.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm


def gaussian_interval(
    mean: np.ndarray, std: np.ndarray, alpha: float = 0.10
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric Gaussian (1 - alpha) prediction interval."""
    z = float(norm.ppf(1.0 - alpha / 2.0))
    half = z * np.maximum(std, 1e-6)
    return mean - half, mean + half


def split_conformal_interval(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    pred_test: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standard unweighted finite-sample split conformal interval."""
    n = len(y_cal)
    scores = np.abs(y_cal - pred_cal)
    level = min(1.0, (1.0 - alpha) * (n + 1.0) / max(n, 1))
    q = float(np.quantile(scores, level, method="higher")) if n > 0 else 1.0
    return pred_test - q, pred_test + q


def locally_scaled_conformal_interval(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    scale_cal: np.ndarray,
    pred_test: np.ndarray,
    scale_test: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Globally calibrated but locally scaled conformal interval: |y - yhat| / sigma(x)."""
    n = len(y_cal)
    s_cal = np.maximum(scale_cal, 1e-4)
    s_test = np.maximum(scale_test, 1e-4)
    scores = np.abs(y_cal - pred_cal) / s_cal
    level = min(1.0, (1.0 - alpha) * (n + 1.0) / max(n, 1))
    q = float(np.quantile(scores, level, method="higher")) if n > 0 else 1.645
    half = q * s_test
    return pred_test - half, pred_test + half


def _weighted_conformal_quantile(
    scores_sorted: np.ndarray,
    weights_sorted: np.ndarray,
    target_level: float,
) -> np.ndarray:
    """Vectorized weighted conformal quantile with +inf point mass weight=1.

    Parameters
    ----------
    scores_sorted : (N_cal,) ascending nonconformity scores.
    weights_sorted : (N_test, N_cal) non-negative weights aligned with scores_sorted.
    target_level : float in (0, 1), typically 1 - alpha.
    """
    # Total weight includes w_inf = 1.0 (exchangeable/locally-weighted finite-sample correction)
    total_w = np.sum(weights_sorted, axis=1, keepdims=True) + 1.0
    cdf = np.cumsum(weights_sorted, axis=1) / total_w
    # First index where cdf >= target_level
    hit = cdf >= target_level
    idx = np.argmax(hit, axis=1)
    no_hit = ~np.any(hit, axis=1)
    q = scores_sorted[idx].copy()
    if np.any(no_hit):
        q[no_hit] = scores_sorted[-1]
    return q


def locally_weighted_spatial_conformal(
    cal_xy: np.ndarray,
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    scale_cal: np.ndarray,
    test_xy: np.ndarray,
    pred_test: np.ndarray,
    scale_test: np.ndarray,
    alpha: float = 0.10,
    bandwidth_km: Optional[float] = None,
    uniform_mix: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locally-Weighted Spatial Conformal Prediction (LW-SCP).

    Combines normalized nonconformity scores |y - yhat| / scale(x) with spatial
    Gaussian kernel weights exp(-d^2 / (2 h^2)) + uniform_mix so intervals adapt
    both to local uncertainty scale and to regional residual regimes while preserving
    effective sample size in sparse regions.
    """
    n_cal = len(y_cal)
    if n_cal < 5:
        lo, hi = gaussian_interval(pred_test, scale_test, alpha=alpha)
        return lo, hi, np.full(len(pred_test), 1.645, dtype=np.float64)

    s_cal = np.maximum(scale_cal, 1e-4)
    s_test = np.maximum(scale_test, 1e-4)
    scores = np.abs(y_cal - pred_cal) / s_cal

    order = np.argsort(scores)
    scores_sorted = scores[order]
    cal_xy_sorted = cal_xy[order]

    D = cdist(test_xy, cal_xy_sorted)
    if bandwidth_km is None:
        # Adaptive bandwidth: ensure at least ~45 effective neighbors in kernel support
        k_ref = min(45, max(5, n_cal // 8))
        d_k = np.partition(D, kth=k_ref - 1, axis=1)[:, k_ref - 1]
        h = np.maximum(350.0, d_k)[:, None]
    else:
        h = float(bandwidth_km)

    W = np.exp(-0.5 * (D / h) ** 2) + float(uniform_mix)
    q_vec = _weighted_conformal_quantile(scores_sorted, W, target_level=1.0 - alpha)
    half = q_vec * s_test
    return pred_test - half, pred_test + half, q_vec


def interval_metrics(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Compute PICP, MPIW, and Winkler interval score."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    covered = (y >= lo) & (y <= hi)
    width = hi - lo
    below = y < lo
    above = y > hi
    winkler = width + (2.0 / alpha) * np.where(below, lo - y, 0.0) + (2.0 / alpha) * np.where(above, y - hi, 0.0)
    return {
        "picp": float(np.mean(covered)),
        "mpiw": float(np.mean(width)),
        "winkler": float(np.mean(winkler)),
    }


def evaluate_uq_fold(
    cal_xy: np.ndarray,
    y_cal: np.ndarray,
    oof_meta_pred: np.ndarray,
    oof_meta_std: np.ndarray,
    test_xy: np.ndarray,
    y_test: np.ndarray,
    meta_pred: np.ndarray,
    meta_std: np.ndarray,
    ok_pred: np.ndarray,
    ok_std: np.ndarray,
    rk_pred: np.ndarray,
    rk_std: np.ndarray,
    gp_pred: np.ndarray,
    gp_std: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute 90% intervals for Gaussian baselines and 3 conformal variants on a fold."""
    ok_lo, ok_hi = gaussian_interval(ok_pred, ok_std, alpha=alpha)
    rk_lo, rk_hi = gaussian_interval(rk_pred, rk_std, alpha=alpha)
    gp_lo, gp_hi = gaussian_interval(gp_pred, gp_std, alpha=alpha)

    c_unw_lo, c_unw_hi = split_conformal_interval(y_cal, oof_meta_pred, meta_pred, alpha=alpha)
    c_scl_lo, c_scl_hi = locally_scaled_conformal_interval(
        y_cal, oof_meta_pred, oof_meta_std, meta_pred, meta_std, alpha=alpha
    )
    c_lw_lo, c_lw_hi, _ = locally_weighted_spatial_conformal(
        cal_xy, y_cal, oof_meta_pred, oof_meta_std, test_xy, meta_pred, meta_std, alpha=alpha
    )

    return {
        "ok_gaussian": {"lo": ok_lo, "hi": ok_hi},
        "rk_gaussian": {"lo": rk_lo, "hi": rk_hi},
        "gp_gaussian": {"lo": gp_lo, "hi": gp_hi},
        "conformal_unweighted": {"lo": c_unw_lo, "hi": c_unw_hi},
        "conformal_scaled": {"lo": c_scl_lo, "hi": c_scl_hi},
        "conformal_spatial_lw": {"lo": c_lw_lo, "hi": c_lw_hi},
    }
