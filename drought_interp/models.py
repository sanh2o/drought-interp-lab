"""Spatial interpolation models across 4 tiers (2012 baselines to 2026 adaptive).

All feature scalers, variograms, spatial lags, and meta-learner weights are fit
strictly inside the training fold to prevent any spatial or target leakage.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.interpolate import RBFInterpolator
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from xgboost import XGBRegressor

METHOD_LIST: List[str] = [
    "idw",
    "idw_adapt",
    "tps",
    "ok",
    "rk_elev",
    "prism_local",
    "gp_ard",
    "rf_spatial",
    "lgbm_spatial",
    "xgb_spatial",
    "lgbm_rk",
    "deep_kriging",
    "adaptive_meta",
]

METHOD_TIERS: Dict[str, str] = {
    "idw": "Tier 1: 2012 Baselines",
    "idw_adapt": "Tier 1: 2012 Baselines",
    "tps": "Tier 1: 2012 Baselines",
    "ok": "Tier 1: 2012 Baselines",
    "rk_elev": "Tier 2: Terrain-Aware & GP",
    "prism_local": "Tier 2: Terrain-Aware & GP",
    "gp_ard": "Tier 2: Terrain-Aware & GP",
    "rf_spatial": "Tier 3: Modern Spatial ML",
    "lgbm_spatial": "Tier 3: Modern Spatial ML",
    "xgb_spatial": "Tier 3: Modern Spatial ML",
    "lgbm_rk": "Tier 3: Modern Spatial ML",
    "deep_kriging": "Tier 3: Modern Spatial ML",
    "adaptive_meta": "Tier 4: 2026 Adaptive + UQ",
}

META_BASE_MODELS: List[str] = ["ok", "rk_elev", "gp_ard", "lgbm_rk", "deep_kriging"]


@dataclass
class ModelPrediction:
    """Container for point predictions, optional predictive std, and metadata."""

    mean: np.ndarray
    std: Optional[np.ndarray] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _coords_km(df: pd.DataFrame) -> np.ndarray:
    return df[["x_km", "y_km"]].to_numpy(dtype=np.float64)


def _terrain_features(df: pd.DataFrame) -> np.ndarray:
    """10 static physiographic and coordinate features (zero target leakage)."""
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    elev = df["elev_m"].to_numpy(dtype=np.float64)
    coast = df["coast_dist_km"].to_numpy(dtype=np.float64)
    relief = df["relief_150km_m"].to_numpy(dtype=np.float64)
    aridity = df["aridity_idx"].to_numpy(dtype=np.float64)
    x_km = df["x_km"].to_numpy(dtype=np.float64)
    y_km = df["y_km"].to_numpy(dtype=np.float64)
    return np.column_stack(
        [
            x_km,
            y_km,
            lat,
            lon,
            elev,
            coast,
            relief,
            aridity,
            elev * lat,
            elev * lon,
        ]
    )


def _rk_trend_features(df: pd.DataFrame) -> np.ndarray:
    """Exact 7 RK trend covariates: lat, lon, elev_m, coast_dist_km, relief_150km_m, elev*lat, elev*lon."""
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    elev = df["elev_m"].to_numpy(dtype=np.float64)
    coast = df["coast_dist_km"].to_numpy(dtype=np.float64)
    relief = df["relief_150km_m"].to_numpy(dtype=np.float64)
    return np.column_stack([lat, lon, elev, coast, relief, elev * lat, elev * lon])


def _gp_ard_features(df: pd.DataFrame) -> np.ndarray:
    """5 ARD covariates: x_km, y_km, elev_km, coast_km, relief_km."""
    return np.column_stack(
        [
            df["x_km"].to_numpy(dtype=np.float64),
            df["y_km"].to_numpy(dtype=np.float64),
            df["elev_m"].to_numpy(dtype=np.float64) / 1000.0,
            df["coast_dist_km"].to_numpy(dtype=np.float64),
            df["relief_150km_m"].to_numpy(dtype=np.float64) / 1000.0,
        ]
    )


def compute_nn_dist_km(
    train_coords: np.ndarray, query_coords: Optional[np.ndarray] = None
) -> np.ndarray:
    """Compute distance to nearest training station (LOO when query_coords is None)."""
    if query_coords is None:
        D = cdist(train_coords, train_coords)
        np.fill_diagonal(D, np.inf)
        return np.min(D, axis=1)
    D = cdist(query_coords, train_coords)
    return np.min(D, axis=1)


# ---------------------------------------------------------------------------
# Tier 1: 2012 Baselines
# ---------------------------------------------------------------------------


def _idw_predict_from_dists(
    dists: np.ndarray, y_train: np.ndarray, power: float, k: int
) -> np.ndarray:
    k_eff = min(int(k), dists.shape[1])
    if k_eff <= 0:
        return np.full(dists.shape[0], float(np.mean(y_train)), dtype=np.float64)
    idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
    d_k = np.take_along_axis(dists, idx, axis=1)
    y_k = y_train[idx]
    exact = d_k < 1e-8
    has_exact = np.any(exact, axis=1)
    w = 1.0 / np.maximum(d_k, 1e-6) ** power
    w_sum = np.sum(w, axis=1)
    preds = np.sum(w * y_k, axis=1) / np.maximum(w_sum, 1e-12)
    if np.any(has_exact):
        for r in np.where(has_exact)[0]:
            preds[r] = float(np.mean(y_k[r, exact[r]]))
    return preds


def fit_predict_idw(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    power: float = 2.0,
    k: int = 12,
) -> ModelPrediction:
    D = cdist(_coords_km(test_df), _coords_km(train_df))
    preds = _idw_predict_from_dists(D, y_train, power=power, k=k)
    return ModelPrediction(mean=preds)


def fit_predict_idw_adapt(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    random_state: int = 42,
) -> ModelPrediction:
    tr_xy = _coords_km(train_df)
    te_xy = _coords_km(test_df)
    n = len(y_train)
    D_tt = cdist(tr_xy, tr_xy)

    powers = (1.0, 1.5, 2.0, 3.0)
    ks = (6, 12, 20)
    kf = KFold(n_splits=min(5, max(2, n // 10)), shuffle=True, random_state=random_state)
    splits = list(kf.split(tr_xy))

    best_mse = np.inf
    best_p, best_k = 2.0, 12

    # Pre-sort neighbor indices per fold once
    fold_sorted = []
    for tr_idx, va_idx in splits:
        D_vt = D_tt[np.ix_(va_idx, tr_idx)]
        order = np.argsort(D_vt, axis=1)[:, : max(ks)]
        d_sorted = np.take_along_axis(D_vt, order, axis=1)
        y_sorted = y_train[tr_idx][order]
        fold_sorted.append((va_idx, d_sorted, y_sorted))

    for p in powers:
        for k in ks:
            sq_err = 0.0
            cnt = 0
            for va_idx, d_sorted, y_sorted in fold_sorted:
                k_eff = min(k, d_sorted.shape[1])
                d_k = d_sorted[:, :k_eff]
                y_k = y_sorted[:, :k_eff]
                w = 1.0 / np.maximum(d_k, 1e-6) ** p
                pred_va = np.sum(w * y_k, axis=1) / np.maximum(np.sum(w, axis=1), 1e-12)
                diff = pred_va - y_train[va_idx]
                sq_err += float(np.dot(diff, diff))
                cnt += len(va_idx)
            mse = sq_err / max(cnt, 1)
            if mse < best_mse:
                best_mse = mse
                best_p, best_k = p, k

    D_te = cdist(te_xy, tr_xy)
    preds = _idw_predict_from_dists(D_te, y_train, power=best_p, k=best_k)
    return ModelPrediction(mean=preds, extra={"p": best_p, "k": best_k})


def fit_predict_tps(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    random_state: int = 42,
) -> ModelPrediction:
    tr_xy = _coords_km(train_df)
    te_xy = _coords_km(test_df)
    scaler = StandardScaler()
    tr_s = scaler.fit_transform(tr_xy)
    te_s = scaler.transform(te_xy)

    n = len(y_train)
    smooth_grid = (0.05, 0.5, 5.0)
    # Use up to 500 stratified stations for fast smoothing selection, then fit RBF on all N train stations
    if n > 500:
        sub_idx = np.linspace(0, n - 1, 500, dtype=int)
        tr_cv = tr_s[sub_idx]
        y_cv = y_train[sub_idx]
    else:
        tr_cv = tr_s
        y_cv = y_train
    kf = KFold(n_splits=min(3, max(2, len(y_cv) // 15)), shuffle=True, random_state=random_state)
    splits = list(kf.split(tr_cv))

    best_s = 0.5
    best_mse = np.inf
    for s in smooth_grid:
        sq_err = 0.0
        cnt = 0
        ok_flag = True
        for tr_idx, va_idx in splits:
            try:
                rbf = RBFInterpolator(
                    tr_cv[tr_idx],
                    y_cv[tr_idx],
                    kernel="thin_plate_spline",
                    degree=1,
                    smoothing=float(s * len(tr_idx) / 500.0),
                )
                pred_va = rbf(tr_cv[va_idx])
                diff = pred_va - y_cv[va_idx]
                sq_err += float(np.dot(diff, diff))
                cnt += len(va_idx)
            except Exception:
                ok_flag = False
                break
        if ok_flag and cnt > 0:
            mse = sq_err / cnt
            if mse < best_mse:
                best_mse = mse
                best_s = s

    try:
        rbf_full = RBFInterpolator(
            tr_s,
            y_train,
            kernel="thin_plate_spline",
            degree=1,
            smoothing=float(best_s * n / 500.0),
        )
        preds = rbf_full(te_s)
    except Exception:
        rbf_full = RBFInterpolator(
            tr_s,
            y_train,
            kernel="thin_plate_spline",
            degree=1,
            smoothing=float(max(best_s, 1.0) * n / 500.0 + 1.0),
        )
        preds = rbf_full(te_s)
    return ModelPrediction(mean=preds, extra={"smoothing": best_s})


# ---------------------------------------------------------------------------
# Variogram + Ordinary Kriging Core
# ---------------------------------------------------------------------------


def _variogram_model(h: np.ndarray, model_name: str, nugget: float, psill: float, vrange: float) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    r = np.maximum(h, 0.0) / max(vrange, 1e-3)
    if model_name == "spherical":
        g = np.where(r <= 1.0, 1.5 * r - 0.5 * r**3, 1.0)
    elif model_name == "exponential":
        g = 1.0 - np.exp(-3.0 * r)
    else:  # matern15 (effective range ~ 4.74 * a, scale so vrange is ~95% sill)
        u = 4.74386 * r
        g = 1.0 - (1.0 + u) * np.exp(-u)
    val = nugget + psill * g
    return np.where(h <= 1e-9, 0.0, val)


def _fit_variogram_and_ok(
    tr_xy: np.ndarray,
    y_train: np.ndarray,
    te_xy: np.ndarray,
    max_lag_km: float = 1800.0,
    n_lags: int = 18,
    D_tt_cache: Optional[np.ndarray] = None,
    D_qt_cache: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fit empirical variogram + Spherical/Matern1.5 and solve exact Cholesky OK."""
    n = len(y_train)
    var_y = float(np.var(y_train))
    if n < 5 or var_y < 1e-10:
        mean_val = float(np.mean(y_train)) if n > 0 else 0.0
        return (
            np.full(len(te_xy), mean_val, dtype=np.float64),
            np.full(len(te_xy), max(math.sqrt(max(var_y, 1e-6)), 1e-3), dtype=np.float64),
            {"family": "constant", "nugget": 0.0, "psill": var_y, "range_km": 500.0},
        )

    D_tt = D_tt_cache if D_tt_cache is not None else cdist(tr_xy, tr_xy)
    # Estimate empirical variogram on up to 300 evenly-strided stations for fast pair binning,
    # then solve the exact Cholesky OK system over all N training stations.
    if n > 300:
        v_idx = np.linspace(0, n - 1, 300, dtype=int)
        D_v = D_tt[np.ix_(v_idx, v_idx)]
        y_v = y_train[v_idx]
    else:
        D_v = D_tt
        y_v = y_train
    nv = len(y_v)
    iu, ju = np.triu_indices(nv, k=1)
    dists = D_v[iu, ju]
    semiv = 0.5 * (y_v[iu] - y_v[ju]) ** 2

    mask = dists <= max_lag_km
    if np.sum(mask) < 20:
        mask = np.ones_like(dists, dtype=bool)
        max_lag_km = float(np.max(dists)) if len(dists) > 0 else 1000.0

    d_m = dists[mask]
    s_m = semiv[mask]
    edges = np.linspace(0.0, max_lag_km, n_lags + 1)
    bin_idx = np.clip(np.digitize(d_m, edges) - 1, 0, n_lags - 1)
    counts = np.bincount(bin_idx, minlength=n_lags).astype(np.float64)
    valid = counts >= 5
    if np.sum(valid) < 4:
        h_emp = np.array([max_lag_km * 0.25, max_lag_km * 0.5, max_lag_km * 0.75])
        g_emp = np.array([0.4 * var_y, 0.8 * var_y, var_y])
        w_emp = np.array([1.0, 1.0, 1.0])
    else:
        sum_d = np.bincount(bin_idx, weights=d_m, minlength=n_lags)
        sum_s = np.bincount(bin_idx, weights=s_m, minlength=n_lags)
        h_emp = sum_d[valid] / counts[valid]
        g_emp = sum_s[valid] / counts[valid]
        w_emp = np.sqrt(counts[valid]) / np.maximum(g_emp, 0.05 * var_y)

    best_loss = np.inf
    best_params = ("matern15", 0.05 * var_y, 0.95 * var_y, 600.0)
    p0 = np.array([0.1 * var_y, 0.9 * var_y, min(600.0, 0.45 * max_lag_km)], dtype=np.float64)
    lb = np.array([0.005 * var_y, 0.01 * var_y, 25.0], dtype=np.float64)
    ub = np.array([2.0 * var_y, 4.0 * var_y, 4000.0], dtype=np.float64)

    for fam in ("spherical", "matern15"):
        try:
            res = least_squares(
                lambda p: w_emp * (_variogram_model(h_emp, fam, p[0], p[1], p[2]) - g_emp),
                x0=p0,
                bounds=(lb, ub),
                max_nfev=25,
                ftol=1e-4,
                xtol=1e-4,
            )
            loss = float(np.sum(res.fun**2))
            if loss < best_loss:
                best_loss = loss
                best_params = (fam, float(res.x[0]), float(res.x[1]), float(res.x[2]))
        except Exception:
            continue

    fam, nugget, psill, vrange = best_params
    sill = nugget + psill
    # Covariance matrix C(h) = sill - gamma(h); at h=0, C(0) = sill
    C_tt = sill - _variogram_model(D_tt, fam, nugget, psill, vrange)
    # Guarantee SPD via small nugget floor on diagonal
    diag_jitter = max(1e-5 * sill, 1e-6)
    C_tt[np.diag_indices(n)] = sill + diag_jitter

    try:
        L, low = cho_factor(C_tt, lower=True, check_finite=False)
    except Exception:
        C_tt[np.diag_indices(n)] = sill + 0.05 * sill + 1e-4
        L, low = cho_factor(C_tt, lower=True, check_finite=False)

    ones = np.ones(n, dtype=np.float64)
    Cinv_y = cho_solve((L, low), y_train, check_finite=False)
    Cinv_1 = cho_solve((L, low), ones, check_finite=False)
    denom = float(np.dot(ones, Cinv_1))
    if abs(denom) < 1e-12:
        denom = 1e-12
    mu = float(np.dot(ones, Cinv_y)) / denom

    D_qt = D_qt_cache if D_qt_cache is not None else cdist(te_xy, tr_xy)
    # Covariance between test and train: note test stations are never exact duplicates in CV,
    # if d==0 we still have C_qt = sill (without extra jitter)
    C_qt = sill - _variogram_model(D_qt, fam, nugget, psill, vrange)
    Cinv_c = cho_solve((L, low), C_qt.T, check_finite=False)  # (n, m)

    # OK prediction: c^T C^-1 y + mu * (1 - 1^T C^-1 c)
    # Equivalent and numerically clean: mu + c^T C^-1 (y - mu)
    resid_centered = y_train - mu
    Cinv_r = cho_solve((L, low), resid_centered, check_finite=False)
    preds = mu + C_qt @ Cinv_r

    # OK variance: C(0) - c^T C^-1 c + (1 - 1^T C^-1 c)^2 / (1^T C^-1 1)
    quad = np.sum(C_qt.T * Cinv_c, axis=0)
    lagrange_term = (1.0 - np.sum(Cinv_c, axis=0)) ** 2 / denom
    ok_var = np.maximum(sill - quad + lagrange_term, 1e-8)
    ok_std = np.sqrt(ok_var)

    info = {"family": fam, "nugget": nugget, "psill": psill, "range_km": vrange}
    return preds, ok_std, info


def fit_predict_ok(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    D_tt_cache: Optional[np.ndarray] = None,
    D_qt_cache: Optional[np.ndarray] = None,
) -> ModelPrediction:
    preds, std, info = _fit_variogram_and_ok(
        _coords_km(train_df),
        y_train,
        _coords_km(test_df),
        D_tt_cache=D_tt_cache,
        D_qt_cache=D_qt_cache,
    )
    return ModelPrediction(mean=preds, std=std, extra=info)


# ---------------------------------------------------------------------------
# Tier 2: Terrain-Aware & GP
# ---------------------------------------------------------------------------


def fit_predict_rk_elev(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    D_tt_cache: Optional[np.ndarray] = None,
    D_qt_cache: Optional[np.ndarray] = None,
) -> ModelPrediction:
    X_tr = _rk_trend_features(train_df)
    X_te = _rk_trend_features(test_df)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    ridge = RidgeCV(alphas=np.array([0.1, 1.0, 10.0, 50.0, 250.0]))
    ridge.fit(X_tr_s, y_train)
    trend_tr = ridge.predict(X_tr_s)
    trend_te = ridge.predict(X_te_s)
    resid_tr = y_train - trend_tr

    ok_res_pred, ok_res_std, info = _fit_variogram_and_ok(
        _coords_km(train_df),
        resid_tr,
        _coords_km(test_df),
        D_tt_cache=D_tt_cache,
        D_qt_cache=D_qt_cache,
    )
    info["alpha"] = float(ridge.alpha_)
    return ModelPrediction(mean=trend_te + ok_res_pred, std=ok_res_std, extra=info)


def _compute_terrain_facets(
    train_xy: np.ndarray, train_elev: np.ndarray, query_xy: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate local topographic slope vector (dz/dx, dz/dy) using k=8 nearest train stations' elevations."""
    n_tr = len(train_elev)
    k = min(8, max(3, n_tr - 1))

    def _grad_for_points(pts_xy: np.ndarray, exclude_self: bool) -> np.ndarray:
        D = cdist(pts_xy, train_xy)
        if exclude_self:
            np.fill_diagonal(D, np.inf)
        idx = np.argpartition(D, kth=k - 1, axis=1)[:, :k]
        grads = np.zeros((len(pts_xy), 2), dtype=np.float64)
        for i in range(len(pts_xy)):
            nb = idx[i]
            dx = train_xy[nb, 0] - pts_xy[i, 0]
            dy = train_xy[nb, 1] - pts_xy[i, 1]
            dz = train_elev[nb] - (train_elev[i] if exclude_self else np.mean(train_elev[nb]))
            A = np.column_stack([dx, dy])
            # Regularized slope fit (m/km)
            ATA = A.T @ A + 50.0 * np.eye(2)
            grads[i] = np.linalg.solve(ATA, A.T @ dz)
        return grads

    tr_grad = _grad_for_points(train_xy, exclude_self=True)
    te_grad = _grad_for_points(query_xy, exclude_self=False)
    return tr_grad, te_grad


def fit_predict_prism_local(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
) -> ModelPrediction:
    """PRISM-style distance x elevation-difference x topographic-facet weighted local linear regression on elevation."""
    tr_xy = _coords_km(train_df)
    te_xy = _coords_km(test_df)
    tr_z = train_df["elev_m"].to_numpy(dtype=np.float64)
    te_z = test_df["elev_m"].to_numpy(dtype=np.float64)

    tr_grad, te_grad = _compute_terrain_facets(tr_xy, tr_z, te_xy)
    D_qt = cdist(te_xy, tr_xy)

    n_te = len(te_z)
    n_tr = len(tr_z)
    k_loc = min(35, n_tr)
    preds = np.empty(n_te, dtype=np.float64)

    # Facet scale in m/km
    facet_scale = 2.0
    elev_scale_m = 300.0
    slope_reg = 0.25  # ridge penalty on elevation slope (in z_km)

    idx_top = np.argpartition(D_qt, kth=k_loc - 1, axis=1)[:, :k_loc]
    for i in range(n_te):
        nb = idx_top[i]
        d = D_qt[i, nb]
        # Adaptive radius tied to 18th nearest neighbor, clamped to [75, 350] km
        r_d = float(np.clip(np.sort(d)[min(17, len(d) - 1)], 75.0, 350.0))
        w_d = np.exp(-0.5 * (d / r_d) ** 2)
        dz = np.abs(tr_z[nb] - te_z[i])
        w_z = np.exp(-dz / elev_scale_m)
        g_diff = np.sum((tr_grad[nb] - te_grad[i]) ** 2, axis=1)
        w_f = np.exp(-0.5 * g_diff / (facet_scale**2))
        w = w_d * w_z * w_f
        w_sum = float(np.sum(w))
        if w_sum < 1e-12:
            w = 1.0 / np.maximum(d, 1.0) ** 2
        else:
            w = w / w_sum

        # Local weighted linear regression: y ~ b0 + b1 * (z_i - z_*) / 1000
        # Centered at target elevation so prediction at z_* is simply b0!
        x_loc = (tr_z[nb] - te_z[i]) / 1000.0
        y_loc = y_train[nb]
        sw = np.sqrt(w)
        # Normal equations for [1, x_loc] with ridge penalty on slope b1
        s00 = float(np.sum(w))
        s01 = float(np.sum(w * x_loc))
        s11 = float(np.sum(w * x_loc * x_loc)) + slope_reg
        r0 = float(np.sum(w * y_loc))
        r1 = float(np.sum(w * x_loc * y_loc))
        det = s00 * s11 - s01 * s01
        if det < 1e-12:
            preds[i] = r0 / max(s00, 1e-12)
        else:
            b0 = (s11 * r0 - s01 * r1) / det
            preds[i] = b0

    return ModelPrediction(mean=preds)


def _bounded_gp_optimizer(maxiter: int = 18):
    def _opt(obj_func, initial_theta, bounds):
        res = minimize(
            obj_func,
            initial_theta,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-3},
        )
        return res.x, res.fun

    return _opt


def fit_predict_gp_ard(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    subsample_mle: int = 130,
    maxiter_mle: int = 10,
    random_state: int = 42,
    fixed_kernel: Optional[Any] = None,
) -> ModelPrediction:
    """Anisotropic ARD Matern-3/2 + WhiteKernel GP over (x_km, y_km, elev_km, coast_km, relief_km)."""
    X_tr = _gp_ard_features(train_df)
    X_te = _gp_ard_features(test_df)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))
    if y_std < 1e-8:
        return ModelPrediction(
            mean=np.full(len(X_te_s), y_mean, dtype=np.float64),
            std=np.full(len(X_te_s), 1e-3, dtype=np.float64),
        )
    y_tr_s = (y_train - y_mean) / y_std

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        if fixed_kernel is not None:
            gp = GaussianProcessRegressor(
                kernel=fixed_kernel,
                optimizer=None,
                alpha=1e-5,
                normalize_y=False,
            )
            gp.fit(X_tr_s, y_tr_s)
        else:
            base_kernel = ConstantKernel(1.0, (0.05, 10.0)) * Matern(
                length_scale=np.array([1.2, 1.2, 1.5, 2.0, 1.5]),
                length_scale_bounds=(0.05, 100.0),
                nu=1.5,
            ) + WhiteKernel(noise_level=0.2, noise_level_bounds=(1e-3, 3.0))

            n = len(X_tr_s)
            gp_opt = _bounded_gp_optimizer(maxiter=maxiter_mle)
            if n > subsample_mle:
                rng = np.random.default_rng(random_state)
                sub_idx = rng.choice(n, size=subsample_mle, replace=False)
                gp_mle = GaussianProcessRegressor(
                    kernel=base_kernel,
                    optimizer=gp_opt,
                    n_restarts_optimizer=0,
                    alpha=1e-5,
                    normalize_y=False,
                    random_state=random_state,
                )
                gp_mle.fit(X_tr_s[sub_idx], y_tr_s[sub_idx])
                gp = GaussianProcessRegressor(
                    kernel=gp_mle.kernel_,
                    optimizer=None,
                    alpha=1e-5,
                    normalize_y=False,
                )
                gp.fit(X_tr_s, y_tr_s)
            else:
                gp = GaussianProcessRegressor(
                    kernel=base_kernel,
                    optimizer=gp_opt,
                    n_restarts_optimizer=0,
                    alpha=1e-5,
                    normalize_y=False,
                    random_state=random_state,
                )
                gp.fit(X_tr_s, y_tr_s)

    pred_s, std_s = gp.predict(X_te_s, return_std=True)
    mean = pred_s * y_std + y_mean
    std = np.maximum(std_s * y_std, 1e-6)
    return ModelPrediction(mean=mean, std=std, extra={"kernel": gp.kernel_})


# ---------------------------------------------------------------------------
# Tier 3: Modern Spatial ML (LOO-safe Spatial Lags + Hybrid + DeepKriging)
# ---------------------------------------------------------------------------


def build_spatial_lag_features(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    D_tt_cache: Optional[np.ndarray] = None,
    D_qt_cache: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute coords + terrain + strictly LOO-safe multi-scale spatial lag features.

    For training rows, self is ALWAYS excluded (distance diagonal set to +inf) so
    tree ensembles cannot memorize distance=0 targets.
    """
    tr_xy = _coords_km(train_df)
    te_xy = _coords_km(test_df)
    tr_z = train_df["elev_m"].to_numpy(dtype=np.float64)
    te_z = test_df["elev_m"].to_numpy(dtype=np.float64)

    D_tt = (D_tt_cache.copy() if D_tt_cache is not None else cdist(tr_xy, tr_xy))
    np.fill_diagonal(D_tt, np.inf)
    D_qt = D_qt_cache if D_qt_cache is not None else cdist(te_xy, tr_xy)

    def _lags_from_D(D: np.ndarray, query_z: np.ndarray) -> np.ndarray:
        n_t = D.shape[1]
        kmax = min(20, n_t)
        part_idx = np.argpartition(D, kth=kmax - 1, axis=1)[:, :kmax]
        d_part = np.take_along_axis(D, part_idx, axis=1)
        sub_ord = np.argsort(d_part, axis=1)
        order = np.take_along_axis(part_idx, sub_ord, axis=1)
        d_ord = np.take_along_axis(d_part, sub_ord, axis=1)
        y_ord = y_train[order]
        z_ord = tr_z[order]

        def _idw_k(k: int) -> np.ndarray:
            ke = min(k, kmax)
            dk = d_ord[:, :ke]
            yk = y_ord[:, :ke]
            w = 1.0 / np.maximum(dk, 1e-3) ** 2
            return np.sum(w * yk, axis=1) / np.maximum(np.sum(w, axis=1), 1e-12)

        def _gauss(sigma_km: float) -> np.ndarray:
            # Use full D so long-range kernels capture all neighbors smoothly
            w = np.exp(-0.5 * (D / sigma_km) ** 2)
            w_sum = np.sum(w, axis=1)
            fallback = y_ord[:, 0]
            num = w @ y_train
            return np.where(w_sum > 1e-10, num / np.maximum(w_sum, 1e-10), fallback)

        lag_idw_k3 = _idw_k(3)
        lag_idw_k8 = _idw_k(8)
        lag_idw_k20 = _idw_k(20)
        lag_g75 = _gauss(75.0)
        lag_g200 = _gauss(200.0)
        lag_g500 = _gauss(500.0)

        nn1 = d_ord[:, 0]
        nn5 = np.mean(d_ord[:, : min(5, kmax)], axis=1)
        k8 = min(8, kmax)
        k20 = min(20, kmax)
        std8 = np.std(y_ord[:, :k8], axis=1)
        std20 = np.std(y_ord[:, :k20], axis=1)
        elev_diff_k8 = query_z - np.mean(z_ord[:, :k8], axis=1)

        # Local neighbor y vs elevation difference
        dz_nb = z_ord[:, :k8] - np.mean(z_ord[:, :k8], axis=1, keepdims=True)
        dy_nb = y_ord[:, :k8] - np.mean(y_ord[:, :k8], axis=1, keepdims=True)
        denom_z = np.sum(dz_nb**2, axis=1) + 1e5
        local_slope = np.sum(dz_nb * dy_nb, axis=1) / denom_z
        lag_elev_adj_k8 = lag_idw_k8 + local_slope * elev_diff_k8

        return np.column_stack(
            [
                lag_idw_k3,
                lag_idw_k8,
                lag_idw_k20,
                lag_g75,
                lag_g200,
                lag_g500,
                nn1,
                nn5,
                std8,
                std20,
                elev_diff_k8,
                lag_elev_adj_k8,
            ]
        )

    X_tr = np.hstack([_terrain_features(train_df), _lags_from_D(D_tt, tr_z)])
    X_te = np.hstack([_terrain_features(test_df), _lags_from_D(D_qt, te_z)])
    return X_tr, X_te


def fit_predict_rf_spatial(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    lag_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    random_state: int = 42,
) -> ModelPrediction:
    X_tr, X_te = (
        lag_cache if lag_cache is not None else build_spatial_lag_features(train_df, y_train, test_df)
    )
    rf = RandomForestRegressor(
        n_estimators=30,
        max_depth=9,
        max_features=0.5,
        min_samples_leaf=3,
        n_jobs=1,
        random_state=random_state,
    )
    rf.fit(X_tr, y_train)
    return ModelPrediction(mean=rf.predict(X_te))


def fit_predict_lgbm_spatial(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    lag_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    random_state: int = 42,
) -> ModelPrediction:
    X_tr, X_te = (
        lag_cache if lag_cache is not None else build_spatial_lag_features(train_df, y_train, test_df)
    )
    model = LGBMRegressor(
        n_estimators=65,
        learning_rate=0.08,
        num_leaves=23,
        min_child_samples=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=1,
        random_state=random_state,
        verbose=-1,
    )
    model.fit(X_tr, y_train)
    return ModelPrediction(mean=model.predict(X_te))


def fit_predict_xgb_spatial(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    lag_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    random_state: int = 42,
) -> ModelPrediction:
    X_tr, X_te = (
        lag_cache if lag_cache is not None else build_spatial_lag_features(train_df, y_train, test_df)
    )
    model = XGBRegressor(
        n_estimators=65,
        learning_rate=0.08,
        max_depth=4,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.5,
        tree_method="hist",
        n_jobs=1,
        random_state=random_state,
        verbosity=0,
    )
    model.fit(X_tr, y_train)
    return ModelPrediction(mean=model.predict(X_te))


def fit_predict_lgbm_rk(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    inner_oof_folds: int = 2,
    n_estimators: int = 55,
    random_state: int = 42,
    D_tt_cache: Optional[np.ndarray] = None,
    D_qt_cache: Optional[np.ndarray] = None,
) -> ModelPrediction:
    """Hybrid LightGBM terrain/physiographic trend + Ordinary Kriging of OOF spatial residuals."""
    X_tr = _terrain_features(train_df)
    X_te = _terrain_features(test_df)
    n = len(y_train)

    def _make_lgb() -> LGBMRegressor:
        return LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=0.06,
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=2.0,
            n_jobs=1,
            random_state=random_state,
            verbose=-1,
        )

    # Inner OOF trend residuals prevent LightGBM overfitting from starving OK variogram
    kf = KFold(n_splits=min(inner_oof_folds, max(2, n // 10)), shuffle=True, random_state=random_state)
    oof_trend = np.zeros(n, dtype=np.float64)
    for tr_i, va_i in kf.split(X_tr):
        m = _make_lgb()
        m.fit(X_tr[tr_i], y_train[tr_i])
        oof_trend[va_i] = m.predict(X_tr[va_i])

    resid_oof = y_train - oof_trend
    m_full = _make_lgb()
    m_full.fit(X_tr, y_train)
    trend_te = m_full.predict(X_te)

    ok_res_pred, ok_res_std, info = _fit_variogram_and_ok(
        _coords_km(train_df),
        resid_oof,
        _coords_km(test_df),
        D_tt_cache=D_tt_cache,
        D_qt_cache=D_qt_cache,
    )
    return ModelPrediction(mean=trend_te + ok_res_pred, std=ok_res_std, extra=info)


# ---------------------------------------------------------------------------
# DeepKriging (Chen et al. 2024 JASA): Multi-res Wendland Basis + PyTorch MLP
# ---------------------------------------------------------------------------


def _wendland_c2_basis(
    tr_xy: np.ndarray, te_xy: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 3-resolution compactly-supported Wendland C2 basis matrices."""
    xmin, ymin = np.min(tr_xy, axis=0)
    xmax, ymax = np.max(tr_xy, axis=0)
    span = float(max(xmax - xmin, ymax - ymin, 500.0))

    specs = [
        (5, 3, 0.55 * span),
        (8, 5, 0.25 * span),
        (13, 8, 0.13 * span),
    ]
    tr_blocks = []
    te_blocks = []
    for nx, ny, theta in specs:
        gx = np.linspace(xmin, xmax, nx)
        gy = np.linspace(ymin, ymax, ny)
        xx, yy = np.meshgrid(gx, gy)
        knots = np.column_stack([xx.ravel(), yy.ravel()])
        d_tr = cdist(tr_xy, knots) / max(theta, 1e-3)
        active = np.sum(d_tr < 1.0, axis=0) >= 3
        if not np.any(active):
            continue
        knots = knots[active]
        r_tr = d_tr[:, active]
        r_te = cdist(te_xy, knots) / max(theta, 1e-3)
        phi_tr = np.where(r_tr < 1.0, ((1.0 - r_tr) ** 4) * (4.0 * r_tr + 1.0), 0.0)
        phi_te = np.where(r_te < 1.0, ((1.0 - r_te) ** 4) * (4.0 * r_te + 1.0), 0.0)
        tr_blocks.append(phi_tr)
        te_blocks.append(phi_te)

    if not tr_blocks:
        return np.zeros((len(tr_xy), 1)), np.zeros((len(te_xy), 1))
    return np.hstack(tr_blocks), np.hstack(te_blocks)


class _DeepKrigingResNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h).squeeze(-1)


def fit_predict_deep_kriging(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    hidden: int = 32,
    max_epochs: int = 26,
    random_state: int = 42,
) -> ModelPrediction:
    """Chen et al. (2024, JASA) DeepKriging: 3-scale Wendland basis + terrain covariates -> ResMLP."""
    torch.set_num_threads(1)
    torch.manual_seed(random_state)
    rng = np.random.default_rng(random_state)

    tr_xy = _coords_km(train_df)
    te_xy = _coords_km(test_df)
    phi_tr, phi_te = _wendland_c2_basis(tr_xy, te_xy)

    cov_cols = ["x_km", "y_km", "elev_m", "coast_dist_km", "relief_150km_m", "aridity_idx"]
    cov_tr = train_df[cov_cols].to_numpy(dtype=np.float64)
    cov_te = test_df[cov_cols].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    cov_tr_s = scaler.fit_transform(cov_tr)
    cov_te_s = scaler.transform(cov_te)

    X_tr = np.hstack([cov_tr_s, phi_tr]).astype(np.float32)
    X_te = np.hstack([cov_te_s, phi_te]).astype(np.float32)

    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))
    if y_std < 1e-8:
        return ModelPrediction(mean=np.full(len(X_te), y_mean, dtype=np.float64))
    y_s = ((y_train - y_mean) / y_std).astype(np.float32)

    n = len(X_tr)
    perm = rng.permutation(n)
    n_val = max(12, int(0.15 * n))
    if n <= 30:
        n_val = max(2, n // 5)
    va_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    x_t = torch.from_numpy(X_tr[tr_idx])
    y_t = torch.from_numpy(y_s[tr_idx])
    x_v = torch.from_numpy(X_tr[va_idx])
    y_v = torch.from_numpy(y_s[va_idx])
    x_q = torch.from_numpy(X_te)

    model = _DeepKrigingResNet(in_dim=X_tr.shape[1], hidden=hidden, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-2, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    patience = 6
    stale = 0

    for ep in range(max_epochs):
        model.train()
        opt.zero_grad()
        pred = model(x_t)
        loss = loss_fn(pred, y_t)
        loss.backward()
        opt.step()
        sched.step()

        if ep % 2 == 1 or ep == max_epochs - 1:
            model.eval()
            with torch.inference_mode():
                v_loss = float(loss_fn(model(x_v), y_v).item())
            if v_loss < best_val - 1e-5:
                best_val = v_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        pred_te_s = model(x_q).numpy().astype(np.float64)
    return ModelPrediction(mean=pred_te_s * y_std + y_mean)


# ---------------------------------------------------------------------------
# Tier 4: 2026 Adaptive Meta-Learner
# ---------------------------------------------------------------------------


def _regime_features(
    df: pd.DataFrame, nn_dist_km: np.ndarray, month: int
) -> np.ndarray:
    """Local regime features: nn_dist_km, relief_150km_m, elev_m, aridity_idx, season_sin, season_cos."""
    angle = 2.0 * math.pi * (float(month) / 12.0)
    s_sin = np.full(len(df), math.sin(angle), dtype=np.float64)
    s_cos = np.full(len(df), math.cos(angle), dtype=np.float64)
    return np.column_stack(
        [
            nn_dist_km,
            df["relief_150km_m"].to_numpy(dtype=np.float64),
            df["elev_m"].to_numpy(dtype=np.float64),
            df["aridity_idx"].to_numpy(dtype=np.float64),
            s_sin,
            s_cos,
        ]
    )


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_adaptive_meta_from_oof(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    oof_preds: np.ndarray,
    test_df: pd.DataFrame,
    base_test_preds: np.ndarray,
    base_test_stds: np.ndarray,
    month: int,
    reg_lambda: float = 0.02,
) -> ModelPrediction:
    """Fit softmax gating weights strictly on inner OOF base predictions and regime features."""
    tr_xy = _coords_km(train_df)
    te_xy = _coords_km(test_df)
    nn_tr = compute_nn_dist_km(tr_xy, None)
    nn_te = compute_nn_dist_km(tr_xy, te_xy)

    Z_tr_raw = _regime_features(train_df, nn_tr, month)
    Z_te_raw = _regime_features(test_df, nn_te, month)
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(Z_tr_raw)
    Z_te = scaler.transform(Z_te_raw)

    n_models = oof_preds.shape[1]
    n_feat = Z_tr.shape[1]
    # Parameterize W (n_feat, n_models) and b (n_models,)
    # Initialize b proportionally to negative log OOF MSE
    oof_mse = np.mean((oof_preds - y_train[:, None]) ** 2, axis=0)
    b0 = -0.5 * np.log(np.maximum(oof_mse, 1e-6))
    b0 = b0 - np.mean(b0)
    theta0 = np.concatenate([np.zeros(n_feat * n_models, dtype=np.float64), b0])

    n_tr = len(y_train)

    def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        W = theta[: n_feat * n_models].reshape(n_feat, n_models)
        b = theta[n_feat * n_models :]
        logits = Z_tr @ W + b
        w = _softmax_rows(logits)
        y_hat = np.sum(w * oof_preds, axis=1)
        err = y_hat - y_train
        mse = float(np.mean(err**2))
        reg = reg_lambda * float(np.sum(W**2))
        loss = mse + reg

        # Analytic gradient
        d_yhat = (2.0 / n_tr) * err[:, None]
        d_w = d_yhat * oof_preds
        dot_dw = np.sum(d_w * w, axis=1, keepdims=True)
        d_logits = w * (d_w - dot_dw)
        dW = Z_tr.T @ d_logits + 2.0 * reg_lambda * W
        db = np.sum(d_logits, axis=0)
        return loss, np.concatenate([dW.ravel(), db])

    res = minimize(
        _loss_and_grad,
        x0=theta0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-9},
    )
    W_opt = res.x[: n_feat * n_models].reshape(n_feat, n_models)
    b_opt = res.x[n_feat * n_models :]

    w_tr = _softmax_rows(Z_tr @ W_opt + b_opt)
    w_te = _softmax_rows(Z_te @ W_opt + b_opt)

    oof_meta = np.sum(w_tr * oof_preds, axis=1)
    pred_te = np.sum(w_te * base_test_preds, axis=1)

    # Mixture-of-experts predictive std (aleatoric + epistemic model disagreement)
    var_mix = np.sum(
        w_te * (base_test_stds**2 + (base_test_preds - pred_te[:, None]) ** 2),
        axis=1,
    )
    std_te = np.sqrt(np.maximum(var_mix, 1e-8))

    return ModelPrediction(
        mean=pred_te,
        std=std_te,
        extra={
            "weights_test": w_te,
            "weights_train": w_tr,
            "oof_meta": oof_meta,
            "base_models": META_BASE_MODELS,
            "mean_weights": np.mean(w_te, axis=0).tolist(),
        },
    )


def _inner_cv_splits(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    cv_mode: str = "random",
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build inner CV splits respecting either random or spatial-block grouping."""
    n = len(train_df)
    if cv_mode == "block" and "spatial_block" in train_df.columns:
        blocks = train_df["spatial_block"].to_numpy()
        unique_b = np.unique(blocks)
        if len(unique_b) >= n_splits:
            # Partition blocks deterministically into n_splits inner folds
            rng = np.random.default_rng(random_state)
            perm_b = rng.permutation(unique_b)
            splits = []
            for k in range(n_splits):
                va_blocks = perm_b[k::n_splits]
                va_mask = np.isin(blocks, va_blocks)
                tr_idx = np.where(~va_mask)[0]
                va_idx = np.where(va_mask)[0]
                if len(tr_idx) > 0 and len(va_idx) > 0:
                    splits.append((tr_idx, va_idx))
            if len(splits) >= 2:
                return splits

    kf = KFold(n_splits=min(n_splits, max(2, n // 10)), shuffle=True, random_state=random_state)
    return list(kf.split(np.arange(n)))


def run_all_models_fold(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    month: int,
    cv_mode: str = "random",
    methods: Optional[Sequence[str]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run requested subset (or all 13) models cleanly on one CV fold without leakage.

    Reuses LOO spatial-lag features across RF/LGBM/XGB and reuses the 5 base model
    full-train fits between standalone evaluation and adaptive_meta. Also returns
    inner-OOF residuals for leak-free conformal calibration.
    """
    active = set(METHOD_LIST if methods is None else methods)
    results: Dict[str, ModelPrediction] = {}

    tr_xy = _coords_km(train_df)
    te_xy = _coords_km(test_df)
    D_tt = cdist(tr_xy, tr_xy)
    D_qt = cdist(te_xy, tr_xy)

    # Tier 1
    if "idw" in active:
        results["idw"] = ModelPrediction(mean=_idw_predict_from_dists(D_qt, y_train, power=2.0, k=12))
    if "idw_adapt" in active:
        results["idw_adapt"] = fit_predict_idw_adapt(train_df, y_train, test_df, random_state=random_state)
    if "tps" in active:
        results["tps"] = fit_predict_tps(train_df, y_train, test_df, random_state=random_state)
    if "ok" in active or "adaptive_meta" in active:
        results["ok"] = fit_predict_ok(train_df, y_train, test_df, D_tt_cache=D_tt, D_qt_cache=D_qt)

    # Tier 2
    if "rk_elev" in active or "adaptive_meta" in active:
        results["rk_elev"] = fit_predict_rk_elev(
            train_df, y_train, test_df, D_tt_cache=D_tt, D_qt_cache=D_qt
        )
    if "prism_local" in active:
        results["prism_local"] = fit_predict_prism_local(train_df, y_train, test_df)
    if "gp_ard" in active or "adaptive_meta" in active:
        results["gp_ard"] = fit_predict_gp_ard(train_df, y_train, test_df, random_state=random_state)

    # Tier 3: Tree spatial lag models (shared LOO lag cache)
    if active.intersection({"rf_spatial", "lgbm_spatial", "xgb_spatial"}):
        lag_cache = build_spatial_lag_features(
            train_df, y_train, test_df, D_tt_cache=D_tt, D_qt_cache=D_qt
        )
        if "rf_spatial" in active:
            results["rf_spatial"] = fit_predict_rf_spatial(
                train_df, y_train, test_df, lag_cache=lag_cache, random_state=random_state
            )
        if "lgbm_spatial" in active:
            results["lgbm_spatial"] = fit_predict_lgbm_spatial(
                train_df, y_train, test_df, lag_cache=lag_cache, random_state=random_state
            )
        if "xgb_spatial" in active:
            results["xgb_spatial"] = fit_predict_xgb_spatial(
                train_df, y_train, test_df, lag_cache=lag_cache, random_state=random_state
            )

    if "lgbm_rk" in active or "adaptive_meta" in active:
        results["lgbm_rk"] = fit_predict_lgbm_rk(
            train_df, y_train, test_df, random_state=random_state, D_tt_cache=D_tt, D_qt_cache=D_qt
        )
    if "deep_kriging" in active or "adaptive_meta" in active:
        results["deep_kriging"] = fit_predict_deep_kriging(
            train_df, y_train, test_df, random_state=random_state
        )

    # Tier 4: Adaptive Meta-Learner (inner OOF stacking)
    oof_info: Dict[str, Any] = {}
    if "adaptive_meta" in active:
        n_tr = len(train_df)
        splits = _inner_cv_splits(train_df, n_splits=3, cv_mode=cv_mode, random_state=random_state)
        oof_preds = np.zeros((n_tr, len(META_BASE_MODELS)), dtype=np.float64)
        oof_stds = np.zeros((n_tr, len(META_BASE_MODELS)), dtype=np.float64)
        gp_train_kernel = results["gp_ard"].extra.get("kernel")

        for f_idx, (tr_i, va_i) in enumerate(splits):
            df_in_tr = train_df.iloc[tr_i]
            df_in_va = train_df.iloc[va_i]
            y_in_tr = y_train[tr_i]
            D_in_tt = D_tt[np.ix_(tr_i, tr_i)]
            D_in_qt = D_tt[np.ix_(va_i, tr_i)]

            p_ok = fit_predict_ok(
                df_in_tr, y_in_tr, df_in_va, D_tt_cache=D_in_tt, D_qt_cache=D_in_qt
            )
            p_rk = fit_predict_rk_elev(
                df_in_tr, y_in_tr, df_in_va, D_tt_cache=D_in_tt, D_qt_cache=D_in_qt
            )
            p_gp = fit_predict_gp_ard(
                df_in_tr,
                y_in_tr,
                df_in_va,
                fixed_kernel=gp_train_kernel,
                random_state=random_state + f_idx,
            )
            p_lgrk = fit_predict_lgbm_rk(
                df_in_tr,
                y_in_tr,
                df_in_va,
                inner_oof_folds=2,
                n_estimators=35,
                random_state=random_state + f_idx,
                D_tt_cache=D_in_tt,
                D_qt_cache=D_in_qt,
            )
            p_dk = fit_predict_deep_kriging(
                df_in_tr,
                y_in_tr,
                df_in_va,
                hidden=28,
                max_epochs=22,
                random_state=random_state + f_idx,
            )

            oof_preds[va_i, 0] = p_ok.mean
            oof_preds[va_i, 1] = p_rk.mean
            oof_preds[va_i, 2] = p_gp.mean
            oof_preds[va_i, 3] = p_lgrk.mean
            oof_preds[va_i, 4] = p_dk.mean

            oof_stds[va_i, 0] = p_ok.std
            oof_stds[va_i, 1] = p_rk.std
            oof_stds[va_i, 2] = p_gp.std
            oof_stds[va_i, 3] = p_lgrk.std
            # DeepKriging residual std estimated per fold below

        dk_rmse = float(np.sqrt(np.mean((oof_preds[:, 4] - y_train) ** 2)))
        oof_stds[:, 4] = max(dk_rmse, 1e-4)

        base_test_preds = np.column_stack(
            [results[m].mean for m in META_BASE_MODELS]
        )
        base_test_stds = np.column_stack(
            [
                results["ok"].std,
                results["rk_elev"].std,
                results["gp_ard"].std,
                results["lgbm_rk"].std,
                np.full(len(test_df), max(dk_rmse, 1e-4), dtype=np.float64),
            ]
        )

        meta_pred = fit_adaptive_meta_from_oof(
            train_df=train_df,
            y_train=y_train,
            oof_preds=oof_preds,
            test_df=test_df,
            base_test_preds=base_test_preds,
            base_test_stds=base_test_stds,
            month=month,
        )
        results["adaptive_meta"] = meta_pred

        # Mixture std on OOF for leak-free conformal calibration
        w_tr = meta_pred.extra["weights_train"]
        oof_meta = meta_pred.extra["oof_meta"]
        oof_meta_var = np.sum(
            w_tr * (oof_stds**2 + (oof_preds - oof_meta[:, None]) ** 2),
            axis=1,
        )
        oof_info = {
            "oof_meta_pred": oof_meta,
            "oof_meta_std": np.sqrt(np.maximum(oof_meta_var, 1e-8)),
            "oof_base_preds": oof_preds,
            "oof_base_stds": oof_stds,
        }

    # Filter results strictly to requested active methods
    filtered = {k: v for k, v in results.items() if k in active}
    return {"predictions": filtered, "oof_info": oof_info}
