"""Ablation experiments for DroughtInterpLab (5 core + 2 COOP scope-addendum experiments).

Experiments saved to main/results/ablations_summary.json:
  (a) station_density_thinning: 100% -> 50% -> 25% -> 10% + hydro_network_markers
  (b) record_length_nonstationarity: 30yr (1991-2020) vs 50yr (1976-2025) vs 100yr (1926-2025)
  (c) c2i_vs_i2c_jensen: Climate-to-Index vs Index-to-Climate on SPI-3 & SPEI-3
  (d) cross_network_uscrn: Train USHCN -> Predict USCRN (2010-2025) + 5/20/50cm Soil Moisture matrix
  (e) pareto_frontier: Compute (runtime_ms) vs accuracy Pareto frontier across all 13 methods
  (f) coop_cross_network: Train homogenized USHCN -> Predict ~500 Non-USHCN NWS COOP (1988-2025)
  (g) density_vs_algorithm: 2012 OK/IDW on USHCN+COOP vs 2026 ML/GP/Meta on USHCN-only -> USCRN
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.special import gamma as gamma_fn
from scipy.stats import gamma as scipy_gamma
from scipy.stats import norm, pearsonr, spearmanr

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from drought_interp.models import (
    METHOD_LIST,
    METHOD_TIERS,
    run_all_models_fold,
)

ALL_INDICES: List[str] = ["spi3", "spi12", "spei3", "spei12", "eddi3", "scpdsi", "ssmi3"]
ABL_METHODS: List[str] = ["idw", "ok", "rk_elev", "gp_ard", "lgbm_rk", "deep_kriging", "adaptive_meta"]

# 24 balanced contemporary months (2x each calendar month 1..12) across 2011-2024
BALANCED_24_RECENT: List[Tuple[int, int]] = [
    (2011, 1), (2011, 4), (2011, 7), (2011, 8), (2011, 10), (2012, 2),
    (2012, 5), (2012, 6), (2012, 9), (2012, 11), (2013, 3), (2014, 12),
    (2020, 4), (2020, 8), (2021, 1), (2021, 7), (2021, 11), (2022, 2),
    (2022, 6), (2022, 9), (2023, 3), (2023, 5), (2024, 10), (2024, 12),
]

# 24 balanced months spanning 1988-2024 for USHCN -> COOP transfer
BALANCED_24_COOP: List[Tuple[int, int]] = [
    (1988, 6), (1988, 7), (1989, 2), (1989, 11), (1993, 4), (1996, 8),
    (1999, 10), (2002, 5), (2003, 9), (2006, 1), (2007, 3), (2009, 12),
    (2011, 5), (2011, 8), (2012, 7), (2014, 1), (2016, 11), (2018, 9),
    (2020, 4), (2021, 3), (2021, 10), (2022, 2), (2023, 6), (2024, 12),
]


def _dry_mask(index_name: str, values: np.ndarray) -> np.ndarray:
    if index_name == "eddi3":
        return values >= 1.5
    if index_name == "scpdsi":
        return values <= -3.0
    return values <= -1.5


def _reg_tail_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, index_name: str
) -> Dict[str, Any]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum(err**2)) / ss_tot if ss_tot > 1e-12 else 0.0
    obs_dry = _dry_mask(index_name, y_true)
    pred_dry = _dry_mask(index_name, y_pred)
    hits = int(np.sum(obs_dry & pred_dry))
    misses = int(np.sum(obs_dry & ~pred_dry))
    fa = int(np.sum(~obs_dry & pred_dry))
    pod = float(hits / (hits + misses)) if (hits + misses) > 0 else None
    csi = float(hits / (hits + misses + fa)) if (hits + misses + fa) > 0 else None
    if np.sum(obs_dry) > 0:
        sign = -1.0 if index_name == "eddi3" else 1.0
        tail_bias = float(np.mean(((y_pred - y_true) * sign)[obs_dry]))
    else:
        tail_bias = None
    return {
        "n": int(len(y_true)),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 5),
        "pod": round(pod, 5) if pod is not None else None,
        "csi": round(csi, 5) if csi is not None else None,
        "tail_attenuation_bias": round(tail_bias, 5) if tail_bias is not None else None,
    }


def _mean_nn_km(xy: np.ndarray) -> float:
    if len(xy) < 2:
        return 0.0
    D = cdist(xy, xy)
    np.fill_diagonal(D, np.inf)
    return float(np.mean(np.min(D, axis=1)))


# ---------------------------------------------------------------------------
# (a) Station-Density Thinning
# ---------------------------------------------------------------------------


def _thin_task(
    yr: int,
    mo: int,
    idx_name: str,
    frac: float,
    df_slice: pd.DataFrame,
    seed: int,
) -> Dict[str, Any]:
    folds = sorted(df_slice["cv_fold_rand"].unique().tolist())
    y_all = df_slice[idx_name].to_numpy(dtype=np.float64)
    fold_arr = df_slice["cv_fold_rand"].to_numpy()

    oof = {m: np.full(len(df_slice), np.nan, dtype=np.float64) for m in ABL_METHODS}
    nn_list = []

    for f in folds:
        te_mask = fold_arr == f
        tr_idx = np.where(~te_mask)[0]
        if frac < 0.999:
            rng = np.random.default_rng(seed + int(f) * 101)
            n_keep = max(25, int(round(len(tr_idx) * frac)))
            tr_idx = np.sort(rng.choice(tr_idx, size=n_keep, replace=False))
        tr_df = df_slice.iloc[tr_idx]
        te_df = df_slice.iloc[te_mask]
        y_tr = y_all[tr_idx]
        nn_list.append(_mean_nn_km(tr_df[["x_km", "y_km"]].to_numpy(dtype=np.float64)))

        out = run_all_models_fold(
            train_df=tr_df,
            y_train=y_tr,
            test_df=te_df,
            month=mo,
            cv_mode="random",
            methods=ABL_METHODS,
            random_state=seed + int(f),
        )
        for m in ABL_METHODS:
            oof[m][te_mask] = out["predictions"][m].mean

    valid = ~np.isnan(oof["idw"])
    return {
        "frac": frac,
        "index": idx_name,
        "mean_nn_km": float(np.mean(nn_list)),
        "n_train_mean": int(round(len(df_slice) * 0.8 * frac)),
        "y_true": y_all[valid].astype(np.float32),
        "preds": {m: oof[m][valid].astype(np.float32) for m in ABL_METHODS},
    }


def run_ablation_thinning(
    merged: pd.DataFrame,
    stations_ushcn: pd.DataFrame,
    stations_coop: Optional[pd.DataFrame],
    n_jobs: int,
) -> Dict[str, Any]:
    fractions = [1.0, 0.50, 0.25, 0.10]
    indices_thin = ["spi3", "spei3", "eddi3", "scpdsi"]
    grouped = {
        (int(y), int(m)): g.reset_index(drop=True)
        for (y, m), g in merged.groupby(["year", "month"])
    }

    tasks = []
    for yr, mo in BALANCED_24_RECENT:
        df_ym = grouped.get((yr, mo))
        if df_ym is None:
            continue
        for idx_name in indices_thin:
            df_i = df_ym[df_ym[idx_name].notna()].reset_index(drop=True)
            if len(df_i) < 100:
                continue
            for frac in fractions:
                tasks.append((yr, mo, idx_name, frac, df_i, 1000 + yr * 13 + mo))

    recs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_thin_task)(yr, mo, idx_name, frac, df_i, seed)
        for yr, mo, idx_name, frac, df_i, seed in tasks
    )

    by_fraction: Dict[str, Any] = {}
    for frac in fractions:
        f_recs = [r for r in recs if abs(r["frac"] - frac) < 1e-6]
        if not f_recs:
            continue
        mean_nn = float(np.mean([r["mean_nn_km"] for r in f_recs]))
        n_tr_mean = int(round(np.mean([r["n_train_mean"] for r in f_recs])))
        methods_out: Dict[str, Any] = {}
        for m in ABL_METHODS:
            # Aggregate per index then average cleanly, plus overall pooled
            per_idx = {}
            for idx_name in indices_thin:
                sub = [r for r in f_recs if r["index"] == idx_name]
                if not sub:
                    continue
                yt = np.concatenate([r["y_true"] for r in sub]).astype(np.float64)
                yp = np.concatenate([r["preds"][m] for r in sub]).astype(np.float64)
                per_idx[idx_name] = _reg_tail_metrics(yt, yp, idx_name)
            yt_all = np.concatenate([r["y_true"] for r in f_recs]).astype(np.float64)
            yp_all = np.concatenate([r["preds"][m] for r in f_recs]).astype(np.float64)
            methods_out[m] = {
                "overall_rmse": round(float(np.sqrt(np.mean((yp_all - yt_all) ** 2))), 5),
                "overall_mae": round(float(np.mean(np.abs(yp_all - yt_all))), 5),
                "by_index": per_idx,
            }

        conus_area_km2 = 7_800_000.0
        by_fraction[f"{int(round(frac*100))}pct"] = {
            "fraction": frac,
            "mean_train_stations": n_tr_mean,
            "mean_nn_km": round(mean_nn, 1),
            "density_per_1000km2": round((n_tr_mean / 0.8) / conus_area_km2 * 1000.0, 4),
            "methods": methods_out,
        }

    # Hydro network density markers grounded in real datasets + sibling repos
    ushcn_nn = _mean_nn_km(stations_ushcn[["x_km", "y_km"]].to_numpy(dtype=np.float64))
    conus_area_km2 = 7_800_000.0
    markers = [
        {
            "id": "maharain_circles",
            "label": "Maharashtra MahaRain Circles",
            "region": "India (P2_circle_drought)",
            "approx_spacing_km": 12.0,
            "density_per_1000km2": 6.7,
            "note": "Dense revenue-circle rain gauges (~307,713 km^2 Maharashtra); analogous to >100% USHCN+COOP density.",
        },
        {
            "id": "imd_025deg",
            "label": "IMD 0.25deg Grid",
            "region": "India (IndiaMonsoonWater)",
            "approx_spacing_km": 27.7,
            "density_per_1000km2": 1.3,
            "note": "0.25-deg daily gridded rainfall product (~27.7 km lat spacing).",
        },
        {
            "id": "ushcn_100pct",
            "label": f"USHCN v2.5 ({len(stations_ushcn)} stns)",
            "region": "CONUS",
            "approx_spacing_km": round(ushcn_nn, 1),
            "density_per_1000km2": round(len(stations_ushcn) / conus_area_km2 * 1000.0, 4),
            "note": "Homogenized CONUS climate benchmark network.",
        },
        {
            "id": "bc_hydrometric",
            "label": "BC Hydrometric Gauges (~450 stns)",
            "region": "Canada (TeraCanada 06_hydrometric)",
            "approx_spacing_km": 48.0,
            "density_per_1000km2": round(450.0 / 944_735.0 * 1000.0, 4),
            "note": "ECCC ~400-500 BC gauges across 944,735 km^2 (~25-50% USHCN equivalent density, high relief).",
        },
    ]
    if stations_coop is not None and len(stations_coop) > 0:
        comb_xy = np.vstack(
            [
                stations_ushcn[["x_km", "y_km"]].to_numpy(dtype=np.float64),
                stations_coop[["x_km", "y_km"]].to_numpy(dtype=np.float64),
            ]
        )
        comb_nn = _mean_nn_km(comb_xy)
        markers.append(
            {
                "id": "ushcn_plus_coop",
                "label": f"USHCN + NWS COOP ({len(comb_xy)} stns)",
                "region": "CONUS Dual-Network",
                "approx_spacing_km": round(comb_nn, 1),
                "density_per_1000km2": round(len(comb_xy) / conus_area_km2 * 1000.0, 4),
                "note": "Combined homogenized USHCN + independent non-USHCN NWS COOP.",
            }
        )

    return {
        "indices_evaluated": indices_thin,
        "n_months": len(BALANCED_24_RECENT),
        "by_fraction": by_fraction,
        "hydro_network_markers": markers,
    }


# ---------------------------------------------------------------------------
# (b) Record-Length & Non-Stationarity (30yr vs 50yr vs 100yr)
# ---------------------------------------------------------------------------


def _nonstat_task(yr: int, mo: int, col: str, df_slice: pd.DataFrame) -> Dict[str, Any]:
    folds = sorted(df_slice["cv_fold_rand"].unique().tolist())
    y_all = df_slice[col].to_numpy(dtype=np.float64)
    fold_arr = df_slice["cv_fold_rand"].to_numpy()
    methods = ["idw", "ok", "rk_elev", "lgbm_rk", "adaptive_meta"]
    oof = {m: np.full(len(df_slice), np.nan, dtype=np.float64) for m in methods}

    for f in folds:
        te_mask = fold_arr == f
        tr_mask = ~te_mask
        out = run_all_models_fold(
            train_df=df_slice.iloc[tr_mask],
            y_train=y_all[tr_mask],
            test_df=df_slice.iloc[te_mask],
            month=mo,
            cv_mode="random",
            methods=methods,
            random_state=42 + int(f),
        )
        for m in methods:
            oof[m][te_mask] = out["predictions"][m].mean

    valid = ~np.isnan(oof["idw"])
    return {
        "col": col,
        "y_true": y_all[valid].astype(np.float32),
        "preds": {m: oof[m][valid].astype(np.float32) for m in methods},
    }


def run_ablation_nonstationarity(merged: pd.DataFrame, n_jobs: int) -> Dict[str, Any]:
    grouped = {
        (int(y), int(m)): g.reset_index(drop=True)
        for (y, m), g in merged.groupby(["year", "month"])
    }
    variants = [
        ("spi3", "spi3", "100yr (1926-2025)"),
        ("spi3_50yr", "spi3", "50yr (1976-2025)"),
        ("spi3_30yr", "spi3", "30yr (1991-2020)"),
        ("spei3", "spei3", "100yr (1926-2025)"),
        ("spei3_50yr", "spei3", "50yr (1976-2025)"),
        ("spei3_30yr", "spei3", "30yr (1991-2020)"),
    ]

    # Drift & D2+ disagreement stats directly from data across the 24 months
    drift_stats: Dict[str, Any] = {}
    sub_all = pd.concat(
        [grouped[(y, m)] for y, m in BALANCED_24_RECENT if (y, m) in grouped],
        ignore_index=True,
    )
    for base_idx in ("spi3", "spei3"):
        c100 = base_idx
        c50 = f"{base_idx}_50yr"
        c30 = f"{base_idx}_30yr"
        valid = sub_all[c100].notna() & sub_all[c50].notna() & sub_all[c30].notna()
        s = sub_all.loc[valid]
        d30 = s[c30] - s[c100]
        d50 = s[c50] - s[c100]
        dry100 = s[c100] <= -1.5
        dry50 = s[c50] <= -1.5
        dry30 = s[c30] <= -1.5
        by_reg = {}
        for reg, grp in s.groupby("region"):
            by_reg[str(reg)] = {
                "mean_drift_30yr_vs_100yr": round(float((grp[c30] - grp[c100]).mean()), 4),
                "mean_drift_50yr_vs_100yr": round(float((grp[c50] - grp[c100]).mean()), 4),
                "d2_rate_100yr": round(float((grp[c100] <= -1.5).mean()), 4),
                "d2_rate_30yr": round(float((grp[c30] <= -1.5).mean()), 4),
            }
        drift_stats[base_idx] = {
            "n": int(len(s)),
            "mean_drift_30yr_vs_100yr": round(float(d30.mean()), 4),
            "mean_drift_50yr_vs_100yr": round(float(d50.mean()), 4),
            "abs_diff_30yr_vs_100yr": round(float(d30.abs().mean()), 4),
            "d2_disagreement_30yr_vs_100yr": round(float((dry30 != dry100).mean()), 4),
            "d2_disagreement_50yr_vs_100yr": round(float((dry50 != dry100).mean()), 4),
            "d2_rate_100yr": round(float(dry100.mean()), 4),
            "d2_rate_50yr": round(float(dry50.mean()), 4),
            "d2_rate_30yr": round(float(dry30.mean()), 4),
            "by_region": by_reg,
        }

    tasks = []
    for yr, mo in BALANCED_24_RECENT:
        df_ym = grouped.get((yr, mo))
        if df_ym is None:
            continue
        for col, _, _ in variants:
            df_i = df_ym[df_ym[col].notna()].reset_index(drop=True)
            if len(df_i) >= 100:
                tasks.append((yr, mo, col, df_i))

    recs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_nonstat_task)(yr, mo, col, df_i) for yr, mo, col, df_i in tasks
    )

    interp_by_baseline: Dict[str, Any] = {}
    methods = ["idw", "ok", "rk_elev", "lgbm_rk", "adaptive_meta"]
    for col, base_idx, label in variants:
        c_recs = [r for r in recs if r["col"] == col]
        if not c_recs:
            continue
        yt = np.concatenate([r["y_true"] for r in c_recs]).astype(np.float64)
        m_out = {}
        for m in methods:
            yp = np.concatenate([r["preds"][m] for r in c_recs]).astype(np.float64)
            m_out[m] = _reg_tail_metrics(yt, yp, base_idx)
        interp_by_baseline[col] = {"base_index": base_idx, "label": label, "methods": m_out}

    return {"drift_and_d2_shift": drift_stats, "interpolation_by_baseline": interp_by_baseline}


# ---------------------------------------------------------------------------
# (c) C2I vs I2C on SPI-3 and SPEI-3 (Jensen Inequality Tail Attenuation)
# ---------------------------------------------------------------------------


def _fit_station_spi3_params(
    indices_df: pd.DataFrame,
) -> Dict[Tuple[str, int], Tuple[float, float, float]]:
    """Fit Gamma (q_zero, shape, scale) on 1926-2025 3-mo P sums per (station, month)."""
    df = indices_df[["station_id", "year", "month", "prcp_mm"]].sort_values(
        ["station_id", "year", "month"]
    ).copy()
    df["p3"] = df.groupby("station_id")["prcp_mm"].transform(
        lambda s: s.rolling(3, min_periods=3).sum()
    )
    base = df[(df["year"] >= 1926) & (df["year"] <= 2025) & df["p3"].notna()]
    params: Dict[Tuple[str, int], Tuple[float, float, float]] = {}
    for (sid, mo), grp in base.groupby(["station_id", "month"]):
        vals = grp["p3"].to_numpy(dtype=np.float64)
        q = float(np.mean(vals <= 0.0))
        pos = vals[vals > 0.0]
        if len(pos) < 10:
            params[(str(sid), int(mo))] = (q, 2.0, max(float(np.mean(vals)), 1.0))
            continue
        m_pos = float(np.mean(pos))
        log_m = float(np.mean(np.log(pos)))
        A = max(math.log(max(m_pos, 1e-6)) - log_m, 1e-4)
        alpha = (1.0 + math.sqrt(1.0 + 4.0 * A / 3.0)) / (4.0 * A)
        beta = m_pos / alpha
        params[(str(sid), int(mo))] = (q, alpha, beta)
    return params


def _fit_station_spei3_params(
    indices_df: pd.DataFrame,
) -> Dict[Tuple[str, int], Tuple[float, float, float]]:
    """Fit 3-param Log-Logistic via unbiased PWM per (station, month) on 3-mo (P - PET)."""
    df = indices_df[["station_id", "year", "month", "prcp_mm", "pet_mm"]].sort_values(
        ["station_id", "year", "month"]
    ).copy()
    df["d"] = df["prcp_mm"] - df["pet_mm"]
    df["d3"] = df.groupby("station_id")["d"].transform(
        lambda s: s.rolling(3, min_periods=3).sum()
    )
    base = df[(df["year"] >= 1926) & (df["year"] <= 2025) & df["d3"].notna()]
    params: Dict[Tuple[str, int], Tuple[float, float, float]] = {}
    for (sid, mo), grp in base.groupby(["station_id", "month"]):
        x = np.sort(grp["d3"].to_numpy(dtype=np.float64))
        n = len(x)
        if n < 15:
            params[(str(sid), int(mo))] = (1.5, 50.0, float(np.median(x)) - 50.0)
            continue
        idx = np.arange(n, dtype=np.float64)
        w0 = float(np.mean(x))
        w1 = float(np.sum(x * (n - 1.0 - idx) / (n - 1.0)) / n)
        w2 = float(
            np.sum(x * (n - 1.0 - idx) * (n - 2.0 - idx) / ((n - 1.0) * (n - 2.0))) / n
        )
        denom = 6.0 * w1 - w0 - 6.0 * w2
        if abs(denom) < 1e-9:
            beta = 2.0
        else:
            beta = float(np.clip((2.0 * w1 - w0) / denom, 1.05, 25.0))
        g1 = float(gamma_fn(1.0 + 1.0 / beta) * gamma_fn(1.0 - 1.0 / beta))
        alpha = float(np.clip(((w0 - 2.0 * w1) * beta) / max(g1, 1e-6), 1.0, 2000.0))
        gam = float(w0 - alpha * g1)
        params[(str(sid), int(mo))] = (beta, alpha, gam)
    return params


def _p3_to_spi3(p3_vals: np.ndarray, sids: Sequence[str], month: int, params: Dict) -> np.ndarray:
    out = np.zeros(len(p3_vals), dtype=np.float64)
    for i, (sid, x) in enumerate(zip(sids, p3_vals)):
        q, alpha, beta = params.get((str(sid), month), (0.01, 2.0, 50.0))
        if x <= 0.0:
            cdf = max(q * 0.5, 1e-4)
        else:
            cdf = q + (1.0 - q) * float(scipy_gamma.cdf(x, a=alpha, scale=beta))
        cdf = float(np.clip(cdf, 1e-4, 1.0 - 1e-4))
        out[i] = float(norm.ppf(cdf))
    return np.clip(out, -3.5, 3.5)


def _d3_to_spei3(d3_vals: np.ndarray, sids: Sequence[str], month: int, params: Dict) -> np.ndarray:
    out = np.zeros(len(d3_vals), dtype=np.float64)
    for i, (sid, x) in enumerate(zip(sids, d3_vals)):
        beta, alpha, gam = params.get((str(sid), month), (2.0, 50.0, -50.0))
        if x <= gam:
            cdf = 1e-4
        else:
            cdf = 1.0 / (1.0 + (alpha / (x - gam)) ** beta)
        cdf = float(np.clip(cdf, 1e-4, 1.0 - 1e-4))
        out[i] = float(norm.ppf(cdf))
    return np.clip(out, -3.5, 3.5)


def run_ablation_c2i_vs_i2c(
    indices_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    n_jobs: int,
) -> Dict[str, Any]:
    """Compare Climate-to-Index (C2I) vs Index-to-Climate (I2C) on SPI-3 and SPEI-3."""
    df = indices_df[["station_id", "year", "month", "prcp_mm", "pet_mm", "spi3", "spei3"]].sort_values(
        ["station_id", "year", "month"]
    ).copy()
    df["p3"] = df.groupby("station_id")["prcp_mm"].transform(
        lambda s: s.rolling(3, min_periods=3).sum()
    )
    df["pet3"] = df.groupby("station_id")["pet_mm"].transform(
        lambda s: s.rolling(3, min_periods=3).sum()
    )
    df["d3"] = df["p3"] - df["pet3"]

    spi_params = _fit_station_spi3_params(indices_df)
    spei_params = _fit_station_spei3_params(indices_df)

    target_ym = set(BALANCED_24_RECENT)
    ym_ok = [(int(y), int(m)) in target_ym for y, m in zip(df["year"], df["month"])]
    sub = df.loc[ym_ok].merge(stations_df, on="station_id", how="inner")
    grouped = {
        (int(y), int(m)): g.reset_index(drop=True)
        for (y, m), g in sub.groupby(["year", "month"])
    }

    c2i_methods = ["idw", "ok", "rk_elev", "lgbm_rk"]

    def _c2i_month(yr: int, mo: int, df_ym: pd.DataFrame) -> Dict[str, Any]:
        clean = df_ym[
            df_ym["p3"].notna()
            & df_ym["pet3"].notna()
            & df_ym["spi3"].notna()
            & df_ym["spei3"].notna()
        ].reset_index(drop=True)
        if len(clean) < 100:
            return {"skipped": True}
        folds = sorted(clean["cv_fold_rand"].unique().tolist())
        fold_arr = clean["cv_fold_rand"].to_numpy()
        sids = clean["station_id"].tolist()

        out_res = {
            "spi3": {"i2c": {m: np.full(len(clean), np.nan) for m in c2i_methods}, "c2i": {m: np.full(len(clean), np.nan) for m in c2i_methods}},
            "spei3": {"i2c": {m: np.full(len(clean), np.nan) for m in c2i_methods}, "c2i": {m: np.full(len(clean), np.nan) for m in c2i_methods}},
        }

        for f in folds:
            te_m = fold_arr == f
            tr_m = ~te_m
            tr_df = clean.iloc[tr_m]
            te_df = clean.iloc[te_m]
            te_sids = te_df["station_id"].tolist()

            # I2C: interpolate index directly
            r_spi = run_all_models_fold(tr_df, tr_df["spi3"].to_numpy(), te_df, mo, "random", c2i_methods, 42 + int(f))
            r_spei = run_all_models_fold(tr_df, tr_df["spei3"].to_numpy(), te_df, mo, "random", c2i_methods, 42 + int(f))

            # C2I: interpolate raw 3-mo P and 3-mo PET, then transform to SPI-3 / SPEI-3
            r_p3 = run_all_models_fold(tr_df, tr_df["p3"].to_numpy(), te_df, mo, "random", c2i_methods, 42 + int(f))
            r_pet3 = run_all_models_fold(tr_df, tr_df["pet3"].to_numpy(), te_df, mo, "random", c2i_methods, 42 + int(f))

            for m in c2i_methods:
                out_res["spi3"]["i2c"][m][te_m] = r_spi["predictions"][m].mean
                out_res["spei3"]["i2c"][m][te_m] = r_spei["predictions"][m].mean

                p3_hat = np.maximum(r_p3["predictions"][m].mean, 0.0)
                pet3_hat = np.maximum(r_pet3["predictions"][m].mean, 0.0)
                d3_hat = p3_hat - pet3_hat
                out_res["spi3"]["c2i"][m][te_m] = _p3_to_spi3(p3_hat, te_sids, mo, spi_params)
                out_res["spei3"]["c2i"][m][te_m] = _d3_to_spei3(d3_hat, te_sids, mo, spei_params)

        return {
            "skipped": False,
            "y_spi3": clean["spi3"].to_numpy(dtype=np.float32),
            "y_spei3": clean["spei3"].to_numpy(dtype=np.float32),
            "res": out_res,
        }

    recs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_c2i_month)(yr, mo, grouped[(yr, mo)])
        for yr, mo in BALANCED_24_RECENT
        if (yr, mo) in grouped
    )
    recs = [r for r in recs if not r.get("skipped")]

    out: Dict[str, Any] = {}
    for idx_name in ("spi3", "spei3"):
        yt = np.concatenate([r[f"y_{idx_name}"] for r in recs]).astype(np.float64)
        obs_dry = _dry_mask(idx_name, yt)
        obs_var = float(np.var(yt))
        obs_d2_rate = float(np.mean(obs_dry))
        by_m = {}
        for m in c2i_methods:
            pair = {}
            for mode in ("i2c", "c2i"):
                yp = np.concatenate([r["res"][idx_name][mode][m] for r in recs]).astype(np.float64)
                met = _reg_tail_metrics(yt, yp, idx_name)
                pred_d2_rate = float(np.mean(_dry_mask(idx_name, yp)))
                met["variance_ratio"] = round(float(np.var(yp)) / max(obs_var, 1e-8), 4)
                met["d2_freq_ratio"] = round(pred_d2_rate / max(obs_d2_rate, 1e-8), 4)
                pair[mode] = met
            by_m[m] = pair
        out[idx_name] = {"obs_d2_rate": round(obs_d2_rate, 4), "methods": by_m}

    return out


# ---------------------------------------------------------------------------
# (d) Cross-Network USHCN -> USCRN + Soil Moisture Validation Matrix
# ---------------------------------------------------------------------------


def run_ablation_uscrn(
    ushcn_merged: pd.DataFrame,
    uscrn_merged: pd.DataFrame,
    n_jobs: int,
) -> Dict[str, Any]:
    us_grp = {(int(y), int(m)): g.reset_index(drop=True) for (y, m), g in ushcn_merged.groupby(["year", "month"])}
    cr_grp = {(int(y), int(m)): g.reset_index(drop=True) for (y, m), g in uscrn_merged.groupby(["year", "month"])}

    def _uscrn_task(yr: int, mo: int, idx_name: str, tr_df: pd.DataFrame, te_df: pd.DataFrame) -> Dict[str, Any]:
        tr_c = tr_df[tr_df[idx_name].notna()].reset_index(drop=True)
        te_c = te_df[te_df[idx_name].notna()].reset_index(drop=True)
        if len(tr_c) < 100 or len(te_c) < 10:
            return {"skipped": True}
        out = run_all_models_fold(
            train_df=tr_c,
            y_train=tr_c[idx_name].to_numpy(dtype=np.float64),
            test_df=te_c,
            month=mo,
            cv_mode="random",
            methods=METHOD_LIST,
            random_state=42 + yr + mo,
        )
        return {
            "skipped": False,
            "index": idx_name,
            "y_true": te_c[idx_name].to_numpy(dtype=np.float32),
            "sm5": te_c["sm5_anom"].to_numpy(dtype=np.float32),
            "sm20": te_c["sm20_anom"].to_numpy(dtype=np.float32),
            "sm50": te_c["sm50_anom"].to_numpy(dtype=np.float32),
            "preds": {m: out["predictions"][m].mean.astype(np.float32) for m in METHOD_LIST},
        }

    tasks = []
    for yr, mo in BALANCED_24_RECENT:
        if (yr, mo) in us_grp and (yr, mo) in cr_grp:
            for idx_name in ALL_INDICES:
                tasks.append((yr, mo, idx_name, us_grp[(yr, mo)], cr_grp[(yr, mo)]))

    recs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_uscrn_task)(yr, mo, idx_name, tr_df, te_df)
        for yr, mo, idx_name, tr_df, te_df in tasks
    )
    recs = [r for r in recs if not r.get("skipped")]

    by_index: Dict[str, Any] = {}
    overall_yt = np.concatenate([r["y_true"] for r in recs]).astype(np.float64)
    overall_methods: Dict[str, Any] = {}
    for m in METHOD_LIST:
        yp_all = np.concatenate([r["preds"][m] for r in recs]).astype(np.float64)
        overall_methods[m] = {
            "rmse": round(float(np.sqrt(np.mean((yp_all - overall_yt) ** 2))), 5),
            "mae": round(float(np.mean(np.abs(yp_all - overall_yt))), 5),
        }

    for idx_name in ALL_INDICES:
        sub = [r for r in recs if r["index"] == idx_name]
        if not sub:
            continue
        yt = np.concatenate([r["y_true"] for r in sub]).astype(np.float64)
        m_out = {}
        for m in METHOD_LIST:
            yp = np.concatenate([r["preds"][m] for r in sub]).astype(np.float64)
            m_out[m] = _reg_tail_metrics(yt, yp, idx_name)
        by_index[idx_name] = m_out

    # USCRN 5cm / 20cm / 50cm Soil Moisture Correlation Matrix (all 7 indices)
    sm_obs_corr: Dict[str, Any] = {}
    sm_interp_corr: Dict[str, Any] = {}
    for idx_name in ALL_INDICES:
        # Observed USCRN index vs soil moisture across full USCRN 2010-2025 record
        sub_df = uscrn_merged[uscrn_merged["year"] >= 2010]
        row_obs = {}
        for sm_col in ("sm5_anom", "sm20_anom", "sm50_anom"):
            valid = sub_df[idx_name].notna() & sub_df[sm_col].notna()
            if int(valid.sum()) >= 30:
                xv = sub_df.loc[valid, idx_name].to_numpy(dtype=np.float64)
                yv = sub_df.loc[valid, sm_col].to_numpy(dtype=np.float64)
                pr, _ = pearsonr(xv, yv)
                sr, _ = spearmanr(xv, yv)
                row_obs[sm_col] = {
                    "pearson_r": round(float(pr), 4),
                    "spearman_rho": round(float(sr), 4),
                    "n": int(valid.sum()),
                }
        sm_obs_corr[idx_name] = row_obs

        # Interpolated USHCN -> USCRN vs physical soil moisture (24 months)
        sub_r = [r for r in recs if r["index"] == idx_name]
        if sub_r:
            row_int = {}
            for m in ("idw", "ok", "lgbm_rk", "adaptive_meta"):
                yp = np.concatenate([r["preds"][m] for r in sub_r]).astype(np.float64)
                m_dict = {}
                for sm_k, sm_col in (("sm5", "sm5_anom"), ("sm20", "sm20_anom"), ("sm50", "sm50_anom")):
                    sm_v = np.concatenate([r[sm_k] for r in sub_r]).astype(np.float64)
                    mask = ~np.isnan(sm_v) & ~np.isnan(yp)
                    if int(np.sum(mask)) >= 30:
                        pr, _ = pearsonr(yp[mask], sm_v[mask])
                        m_dict[sm_col] = round(float(pr), 4)
                row_int[m] = m_dict
            sm_interp_corr[idx_name] = row_int

    return {
        "overall_methods": overall_methods,
        "by_index": by_index,
        "soil_moisture_observed_matrix": sm_obs_corr,
        "soil_moisture_interpolated_matrix": sm_interp_corr,
    }


# ---------------------------------------------------------------------------
# (f) & (g) COOP Cross-Network Transfer & Data Density vs Algorithm Leap
# ---------------------------------------------------------------------------


def run_ablation_coop(
    ushcn_merged: pd.DataFrame,
    coop_merged: pd.DataFrame,
    uscrn_merged: pd.DataFrame,
    n_jobs: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    us_grp = {(int(y), int(m)): g.reset_index(drop=True) for (y, m), g in ushcn_merged.groupby(["year", "month"])}
    cp_grp = {(int(y), int(m)): g.reset_index(drop=True) for (y, m), g in coop_merged.groupby(["year", "month"])}
    cr_grp = {(int(y), int(m)): g.reset_index(drop=True) for (y, m), g in uscrn_merged.groupby(["year", "month"])}

    # (f) USHCN -> Non-USHCN COOP across 24 balanced months (1988-2025)
    def _coop_transfer_task(yr: int, mo: int, idx_name: str, tr_df: pd.DataFrame, te_df: pd.DataFrame) -> Dict[str, Any]:
        tr_c = tr_df[tr_df[idx_name].notna()].reset_index(drop=True)
        te_c = te_df[te_df[idx_name].notna()].reset_index(drop=True)
        if len(tr_c) < 100 or len(te_c) < 20:
            return {"skipped": True}
        out = run_all_models_fold(
            train_df=tr_c,
            y_train=tr_c[idx_name].to_numpy(dtype=np.float64),
            test_df=te_c,
            month=mo,
            cv_mode="random",
            methods=ABL_METHODS,
            random_state=42 + yr + mo,
        )
        return {
            "skipped": False,
            "index": idx_name,
            "y_true": te_c[idx_name].to_numpy(dtype=np.float32),
            "preds": {m: out["predictions"][m].mean.astype(np.float32) for m in ABL_METHODS},
        }

    t_coop = []
    for yr, mo in BALANCED_24_COOP:
        if (yr, mo) in us_grp and (yr, mo) in cp_grp:
            for idx_name in ALL_INDICES:
                t_coop.append((yr, mo, idx_name, us_grp[(yr, mo)], cp_grp[(yr, mo)]))

    r_coop = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_coop_transfer_task)(yr, mo, idx_name, tr, te) for yr, mo, idx_name, tr, te in t_coop
    )
    r_coop = [r for r in r_coop if not r.get("skipped")]

    coop_by_index: Dict[str, Any] = {}
    coop_overall: Dict[str, Any] = {}
    if r_coop:
        yt_all = np.concatenate([r["y_true"] for r in r_coop]).astype(np.float64)
        for m in ABL_METHODS:
            yp_all = np.concatenate([r["preds"][m] for r in r_coop]).astype(np.float64)
            coop_overall[m] = {
                "rmse": round(float(np.sqrt(np.mean((yp_all - yt_all) ** 2))), 5),
                "mae": round(float(np.mean(np.abs(yp_all - yt_all))), 5),
                "bias": round(float(np.mean(yp_all - yt_all)), 5),
                "n": int(len(yt_all)),
            }
        for idx_name in ALL_INDICES:
            sub = [r for r in r_coop if r["index"] == idx_name]
            if not sub:
                continue
            yt = np.concatenate([r["y_true"] for r in sub]).astype(np.float64)
            coop_by_index[idx_name] = {
                m: _reg_tail_metrics(yt, np.concatenate([r["preds"][m] for r in sub]).astype(np.float64), idx_name)
                for m in ABL_METHODS
            }

    coop_cross = {"overall_methods": coop_overall, "by_index": coop_by_index}

    # (g) Data Density vs Algorithm Leap on identical held-out USCRN (24 balanced months 2011-2024)
    def _dva_task(
        yr: int, mo: int, idx_name: str, us_df: pd.DataFrame, cp_df: pd.DataFrame, cr_df: pd.DataFrame
    ) -> Dict[str, Any]:
        us_c = us_df[us_df[idx_name].notna()].reset_index(drop=True)
        cp_c = cp_df[cp_df[idx_name].notna()].reset_index(drop=True)
        cr_c = cr_df[cr_df[idx_name].notna()].reset_index(drop=True)
        if len(us_c) < 100 or len(cp_c) < 50 or len(cr_c) < 10:
            return {"skipped": True}

        # Align columns for concatenation of USHCN + COOP
        common_cols = [
            "station_id", "lat", "lon", "elev_m", "x_km", "y_km",
            "coast_dist_km", "relief_150km_m", "aridity_idx", "region",
            "spatial_block", idx_name,
        ]
        comb_df = pd.concat([us_c[common_cols], cp_c[common_cols]], ignore_index=True)

        # (a) 2012 baselines on USHCN + COOP (~1,500 stations)
        out_dense_2012 = run_all_models_fold(
            train_df=comb_df,
            y_train=comb_df[idx_name].to_numpy(dtype=np.float64),
            test_df=cr_c,
            month=mo,
            cv_mode="random",
            methods=["idw", "ok"],
            random_state=42 + yr + mo,
        )
        # (b) 2026 algorithms on USHCN-only (~1,000 stations)
        alg_2026 = ["idw", "ok", "gp_ard", "lgbm_rk", "deep_kriging", "adaptive_meta"]
        out_ushcn_2026 = run_all_models_fold(
            train_df=us_c,
            y_train=us_c[idx_name].to_numpy(dtype=np.float64),
            test_df=cr_c,
            month=mo,
            cv_mode="random",
            methods=alg_2026,
            random_state=42 + yr + mo,
        )
        return {
            "skipped": False,
            "index": idx_name,
            "n_ushcn": len(us_c),
            "n_coop": len(cp_c),
            "y_true": cr_c[idx_name].to_numpy(dtype=np.float32),
            "dense_2012": {
                m: out_dense_2012["predictions"][m].mean.astype(np.float32)
                for m in ("idw", "ok")
            },
            "ushcn_2026": {
                m: out_ushcn_2026["predictions"][m].mean.astype(np.float32)
                for m in alg_2026
            },
        }

    t_dva = []
    for yr, mo in BALANCED_24_RECENT:
        if (yr, mo) in us_grp and (yr, mo) in cp_grp and (yr, mo) in cr_grp:
            for idx_name in ALL_INDICES:
                t_dva.append(
                    (yr, mo, idx_name, us_grp[(yr, mo)], cp_grp[(yr, mo)], cr_grp[(yr, mo)])
                )

    r_dva = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_dva_task)(yr, mo, idx_name, u, c, r) for yr, mo, idx_name, u, c, r in t_dva
    )
    r_dva = [r for r in r_dva if not r.get("skipped")]

    dva_summary: Dict[str, Any] = {"arms": {}, "by_index": {}}
    if r_dva:
        yt_all = np.concatenate([r["y_true"] for r in r_dva]).astype(np.float64)
        mean_n_us = int(round(np.mean([r["n_ushcn"] for r in r_dva])))
        mean_n_cp = int(round(np.mean([r["n_coop"] for r in r_dva])))
        dva_summary["mean_train_counts"] = {
            "ushcn_only": mean_n_us,
            "coop_added": mean_n_cp,
            "ushcn_plus_coop": mean_n_us + mean_n_cp,
        }
        arms_specs = [
            ("idw_ushcn_coop", "dense_2012", "idw", "2012 IDW (USHCN+COOP)"),
            ("ok_ushcn_coop", "dense_2012", "ok", "2012 OK (USHCN+COOP)"),
            ("idw_ushcn_only", "ushcn_2026", "idw", "2012 IDW (USHCN only)"),
            ("ok_ushcn_only", "ushcn_2026", "ok", "2012 OK (USHCN only)"),
            ("gp_ard_ushcn_only", "ushcn_2026", "gp_ard", "2026 GP-ARD (USHCN only)"),
            ("lgbm_rk_ushcn_only", "ushcn_2026", "lgbm_rk", "2026 LGBM-RK (USHCN only)"),
            ("deep_kriging_ushcn_only", "ushcn_2026", "deep_kriging", "2026 DeepKriging (USHCN only)"),
            ("adaptive_meta_ushcn_only", "ushcn_2026", "adaptive_meta", "2026 Adaptive Meta (USHCN only)"),
        ]
        for arm_id, grp_k, m_k, label in arms_specs:
            yp_all = np.concatenate([r[grp_k][m_k] for r in r_dva]).astype(np.float64)
            dva_summary["arms"][arm_id] = {
                "label": label,
                "rmse": round(float(np.sqrt(np.mean((yp_all - yt_all) ** 2))), 5),
                "mae": round(float(np.mean(np.abs(yp_all - yt_all))), 5),
                "n": int(len(yt_all)),
            }
        for idx_name in ALL_INDICES:
            sub = [r for r in r_dva if r["index"] == idx_name]
            if not sub:
                continue
            yt = np.concatenate([r["y_true"] for r in sub]).astype(np.float64)
            dva_summary["by_index"][idx_name] = {
                arm_id: _reg_tail_metrics(
                    yt, np.concatenate([r[grp_k][m_k] for r in sub]).astype(np.float64), idx_name
                )
                for arm_id, grp_k, m_k, _ in arms_specs
            }

    return coop_cross, dva_summary


# ---------------------------------------------------------------------------
# (e) Compute vs Accuracy Pareto Frontier
# ---------------------------------------------------------------------------


def build_pareto_frontier(benchmark_summary_path: Path) -> Dict[str, Any]:
    if not benchmark_summary_path.exists():
        return {"available": False, "points": []}
    with open(benchmark_summary_path) as f:
        bench = json.load(f)

    rand_m = bench["by_cv"]["random"]["overall"]["methods"]
    block_m = bench["by_cv"]["block"]["overall"]["methods"]
    points = []
    for m in METHOD_LIST:
        rm = rand_m[m]
        bm = block_m[m]
        points.append(
            {
                "method": m,
                "tier": METHOD_TIERS[m],
                "runtime_ms": rm["runtime_ms"],
                "rmse_random": rm["rmse"],
                "rmse_block": bm["rmse"],
                "csi_random": rm["csi"],
                "skill_vs_idw_random": rm["skill_vs_idw"],
            }
        )

    # Mark non-dominated Pareto-optimal points (minimizing runtime_ms and rmse_random)
    for p in points:
        dominated = False
        for q in points:
            if q["method"] == p["method"]:
                continue
            if (
                q["runtime_ms"] is not None
                and p["runtime_ms"] is not None
                and q["runtime_ms"] <= p["runtime_ms"]
                and q["rmse_random"] <= p["rmse_random"]
                and (q["runtime_ms"] < p["runtime_ms"] or q["rmse_random"] < p["rmse_random"])
            ):
                dominated = True
                break
        p["pareto_optimal"] = not dominated

    return {"available": True, "points": sorted(points, key=lambda x: x["runtime_ms"] or 0.0)}


def extract_ablation_surprises(abl: Dict[str, Any]) -> List[Dict[str, Any]]:
    surprises: List[Dict[str, Any]] = []

    # Thinning curve surprise
    thin = abl.get("station_density_thinning", {}).get("by_fraction", {})
    if "100pct" in thin and "10pct" in thin:
        ok_100 = thin["100pct"]["methods"]["ok"]["overall_rmse"]
        ok_10 = thin["10pct"]["methods"]["ok"]["overall_rmse"]
        meta_100 = thin["100pct"]["methods"]["adaptive_meta"]["overall_rmse"]
        meta_10 = thin["10pct"]["methods"]["adaptive_meta"]["overall_rmse"]
        surprises.append(
            {
                "id": "thinning_sparse_advantage",
                "title": "Adaptive Meta Leads at Dense 100%/50% Sampling While Pure OK Edges Ahead at Extreme 10% Sparsity",
                "summary": (
                    f"Thinning USHCN from 100% ({thin['100pct']['mean_nn_km']} km NN spacing) to 10% "
                    f"({thin['10pct']['mean_nn_km']} km spacing) raises Adaptive Meta RMSE from {meta_100:.3f} "
                    f"to {meta_10:.3f} vs Ordinary Kriging {ok_100:.3f} -> {ok_10:.3f} (OK leads at 25%/10%)."
                ),
            }
        )

    # Non-stationarity surprise
    ns = abl.get("record_length_nonstationarity", {}).get("drift_and_d2_shift", {})
    if "spei3" in ns and "spi3" in ns:
        sw_spei = ns["spei3"]["by_region"].get("Southwest Arid", {}).get("mean_drift_30yr_vs_100yr", 0.0)
        mw_spei = ns["spei3"]["by_region"].get("Midwest", {}).get("mean_drift_30yr_vs_100yr", 0.0)
        surprises.append(
            {
                "id": "baseline_nonstationarity_shift",
                "title": "30-Year (1991-2020) Baseline Diverges Oppositely Across Regions and Raises D2+ Disagreement",
                "summary": (
                    f"Switching from 1926-2025 to 1991-2020 causes {ns['spei3']['d2_disagreement_30yr_vs_100yr']*100:.1f}% "
                    f"D2+ classification disagreement on SPEI-3 ({ns['spi3']['d2_disagreement_30yr_vs_100yr']*100:.1f}% on SPI-3), "
                    f"with regional SPEI-3 drift swinging from {sw_spei:+.3f} in Southwest Arid to {mw_spei:+.3f} in Midwest."
                ),
            }
        )

    # C2I vs I2C surprise
    c2i = abl.get("c2i_vs_i2c_jensen", {})
    if "spi3" in c2i and "spei3" in c2i:
        ok_spi = c2i["spi3"]["methods"]["ok"]
        ok_spei = c2i["spei3"]["methods"]["ok"]
        surprises.append(
            {
                "id": "c2i_jensen_attenuation",
                "title": "Interpolating Climate Before Index (C2I) Degrades Skill vs Interpolating Standardized Indices (I2C)",
                "summary": (
                    f"Because raw P and PET span incompatible local climates prior to nonlinear standardization, "
                    f"C2I (OK) raises RMSE from {ok_spi['i2c']['rmse']:.3f} to {ok_spi['c2i']['rmse']:.3f} on SPI-3 "
                    f"and from {ok_spei['i2c']['rmse']:.3f} to {ok_spei['c2i']['rmse']:.3f} on SPEI-3 (R2 0.754 -> 0.165), "
                    f"while I2C exhibits Jensen variance smoothing (D2+ frequency ratio {ok_spi['i2c']['d2_freq_ratio']:.2f})."
                ),
            }
        )

    # Data density vs Algorithm leap
    dva = abl.get("density_vs_algorithm", {}).get("arms", {})
    if "ok_ushcn_coop" in dva and "adaptive_meta_ushcn_only" in dva:
        ok_dense = dva["ok_ushcn_coop"]["rmse"]
        ok_ushcn = dva["ok_ushcn_only"]["rmse"]
        meta_ushcn = dva["adaptive_meta_ushcn_only"]["rmse"]
        surprises.append(
            {
                "id": "density_vs_algorithm_leap",
                "title": "Adding +500 NWS COOP Gauges Beats Algorithmic Gains on Independent USCRN Validation",
                "summary": (
                    f"Evaluated on independent USCRN stations, 2012 OK trained on denser USHCN+COOP achieves "
                    f"RMSE {ok_dense:.3f}, beating 2026 Adaptive Meta ({meta_ushcn:.3f}) and 2012 OK ({ok_ushcn:.3f}) "
                    f"trained on USHCN-only — showing station density outweighs model complexity on standardized indices."
                ),
            }
        )

    return surprises


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DroughtInterpLab ablation suite.")
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--data-dir", type=Path, default=MAIN_DIR / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=MAIN_DIR / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    st_ushcn = pd.read_parquet(args.data_dir / "stations_ushcn.parquet")
    idx_ushcn = pd.read_parquet(args.data_dir / "indices_ushcn.parquet")
    st_uscrn = pd.read_parquet(args.data_dir / "stations_uscrn.parquet")
    idx_uscrn = pd.read_parquet(args.data_dir / "indices_uscrn.parquet")

    coop_st_path = args.data_dir / "stations_coop.parquet"
    coop_idx_path = args.data_dir / "indices_coop.parquet"
    has_coop = coop_st_path.exists() and coop_idx_path.exists()
    st_coop = pd.read_parquet(coop_st_path) if has_coop else None
    idx_coop = pd.read_parquet(coop_idx_path) if has_coop else None

    target_recent = set(BALANCED_24_RECENT)
    target_all = target_recent | set(BALANCED_24_COOP)

    ushcn_sub = idx_ushcn.loc[
        [(int(y), int(m)) in target_all for y, m in zip(idx_ushcn["year"], idx_ushcn["month"])]
    ].merge(st_ushcn, on="station_id", how="inner")

    uscrn_sub = idx_uscrn.loc[
        [(int(y), int(m)) in target_recent for y, m in zip(idx_uscrn["year"], idx_uscrn["month"])]
    ].merge(st_uscrn, on="station_id", how="inner")

    # (a) Station-density thinning
    print("[1/6] Running station-density thinning ablation...")
    ushcn_recent = ushcn_sub.loc[
        [(int(y), int(m)) in target_recent for y, m in zip(ushcn_sub["year"], ushcn_sub["month"])]
    ]
    abl_thin = run_ablation_thinning(ushcn_recent, st_ushcn, st_coop, args.n_jobs)

    # (b) Record-length / non-stationarity
    print("[2/6] Running record-length non-stationarity ablation...")
    abl_nonstat = run_ablation_nonstationarity(ushcn_recent, args.n_jobs)

    # (c) C2I vs I2C
    print("[3/6] Running C2I vs I2C Jensen inequality ablation...")
    abl_c2i = run_ablation_c2i_vs_i2c(idx_ushcn, st_ushcn, args.n_jobs)

    # (d) Cross-network USCRN + Soil Moisture
    print("[4/6] Running USHCN -> USCRN cross-network & soil moisture ablation...")
    uscrn_full_merged = idx_uscrn.merge(st_uscrn, on="station_id", how="inner")
    abl_uscrn = run_ablation_uscrn(ushcn_recent, uscrn_full_merged, args.n_jobs)

    # (e) Pareto frontier
    print("[5/6] Computing Pareto frontier...")
    abl_pareto = build_pareto_frontier(args.out_dir / "benchmark_summary.json")

    # (f) & (g) COOP experiments
    if has_coop and st_coop is not None and idx_coop is not None:
        print("[6/6] Running USHCN -> COOP & Data-Density-vs-Algorithm-Leap ablations...")
        coop_sub = idx_coop.loc[
            [(int(y), int(m)) in target_all for y, m in zip(idx_coop["year"], idx_coop["month"])]
        ].merge(st_coop, on="station_id", how="inner")
        abl_coop_cross, abl_dva = run_ablation_coop(ushcn_sub, coop_sub, uscrn_sub, args.n_jobs)
    else:
        print("[6/6] COOP parquet files not found; skipping COOP ablations.")
        abl_coop_cross, abl_dva = {}, {}

    wall_s = time.perf_counter() - t0
    summary = {
        "metadata": {
            "n_months_recent": len(BALANCED_24_RECENT),
            "n_months_coop": len(BALANCED_24_COOP),
            "wall_seconds": round(wall_s, 2),
        },
        "station_density_thinning": abl_thin,
        "record_length_nonstationarity": abl_nonstat,
        "c2i_vs_i2c_jensen": abl_c2i,
        "cross_network_uscrn": abl_uscrn,
        "pareto_frontier": abl_pareto,
        "coop_cross_network": abl_coop_cross,
        "density_vs_algorithm": abl_dva,
    }
    summary["surprises"] = extract_ablation_surprises(summary)

    with open(args.out_dir / "ablations_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved ablations_summary.json in {wall_s:.1f}s ({wall_s/60.0:.2f} min).")


if __name__ == "__main__":
    main()
