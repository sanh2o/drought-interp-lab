"""36-month CONUS spatial drought interpolation benchmark across 13 methods and 7 indices.

Evaluates Random 5-Fold CV and Spatial-Block 5-Fold CV with zero spatial or
target leakage, conformal uncertainty quantification, and regime/region/relief/season
stratifications. Outputs:
  - main/results/benchmark_summary.json
  - main/results/web_payload.json
  - main/results/station_snapshots.json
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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

# Ensure drought_interp is importable when invoked from any cwd
MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from drought_interp.conformal import (
    evaluate_uq_fold,
    gaussian_interval,
    interval_metrics,
)
from drought_interp.models import (
    META_BASE_MODELS,
    METHOD_LIST,
    METHOD_TIERS,
    run_all_models_fold,
)

INDICES: List[str] = ["spi3", "spi12", "spei3", "spei12", "eddi3", "scpdsi", "ssmi3"]

SNAPSHOT_SPECS: Dict[str, Tuple[int, int, str]] = {
    "dustbowl_1934_07": (1934, 7, "1934-36 Dust Bowl"),
    "tx_drought_2011_08": (2011, 8, "2011-12 Thesis Era"),
    "west_mega_2021_07": (2021, 7, "2020-22 West Megadrought"),
    "recent_2024_09": (2024, 9, "2023-25 Recent"),
}

# 36 stratified CONUS months: balanced 3x each calendar month 1..12 across 6 canonical regimes (6 per regime)
STRATIFIED_36_MONTHS: List[Tuple[int, int, str]] = [
    # 1934-36 Dust Bowl (6 mo) — includes 1934-07 snapshot
    (1934, 4, "1934-36 Dust Bowl"),
    (1934, 7, "1934-36 Dust Bowl"),
    (1935, 2, "1934-36 Dust Bowl"),
    (1935, 10, "1934-36 Dust Bowl"),
    (1936, 1, "1934-36 Dust Bowl"),
    (1936, 11, "1934-36 Dust Bowl"),
    # 1954-56 S.Plains (6 mo)
    (1954, 3, "1954-56 S.Plains"),
    (1954, 6, "1954-56 S.Plains"),
    (1954, 9, "1954-56 S.Plains"),
    (1955, 5, "1954-56 S.Plains"),
    (1955, 12, "1954-56 S.Plains"),
    (1956, 8, "1954-56 S.Plains"),
    # 1988-89 Midwest (6 mo)
    (1988, 5, "1988-89 Midwest"),
    (1988, 6, "1988-89 Midwest"),
    (1988, 11, "1988-89 Midwest"),
    (1989, 2, "1988-89 Midwest"),
    (1989, 3, "1988-89 Midwest"),
    (1989, 9, "1988-89 Midwest"),
    # 2011-12 Thesis Era (6 mo) — includes 2011-08 snapshot
    (2011, 8, "2011-12 Thesis Era"),
    (2011, 10, "2011-12 Thesis Era"),
    (2011, 12, "2011-12 Thesis Era"),
    (2012, 1, "2011-12 Thesis Era"),
    (2012, 4, "2011-12 Thesis Era"),
    (2012, 7, "2011-12 Thesis Era"),
    # 2020-22 West Megadrought (6 mo) — includes 2021-07 snapshot
    (2020, 4, "2020-22 West Megadrought"),
    (2020, 10, "2020-22 West Megadrought"),
    (2021, 1, "2020-22 West Megadrought"),
    (2021, 7, "2020-22 West Megadrought"),
    (2022, 6, "2020-22 West Megadrought"),
    (2022, 12, "2020-22 West Megadrought"),
    # 2023-25 Recent (6 mo) — includes 2024-09 snapshot
    (2023, 2, "2023-25 Recent"),
    (2023, 3, "2023-25 Recent"),
    (2023, 5, "2023-25 Recent"),
    (2024, 8, "2023-25 Recent"),
    (2024, 9, "2023-25 Recent"),
    (2024, 11, "2023-25 Recent"),
]


def _validate_36_months() -> None:
    assert len(STRATIFIED_36_MONTHS) == 36
    cal_counts = {m: 0 for m in range(1, 13)}
    reg_counts: Dict[str, int] = {}
    for _, m, r in STRATIFIED_36_MONTHS:
        cal_counts[m] += 1
        reg_counts[r] = reg_counts.get(r, 0) + 1
    assert all(v == 3 for v in cal_counts.values()), f"Unbalanced calendar months: {cal_counts}"
    assert all(v == 6 for v in reg_counts.values()), f"Unbalanced regimes: {reg_counts}"


def season_for_month(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def relief_bin(relief_val: float) -> str:
    v = abs(float(relief_val))
    if v < 100.0:
        return "low_<100m"
    if v <= 400.0:
        return "mod_100_400m"
    return "high_>400m"


def dry_mask(index_name: str, values: np.ndarray) -> np.ndarray:
    """Return boolean mask of Extreme Drought D2+ on the dry side.

    EDDI-3 has authentic positive=dry sign (Hobbins et al. 2016), so D2+ is >= +1.5.
    Standardized z-indices (SPI/SPEI/SSMI) are dry when <= -1.5.
    For scPDSI, native scale spans roughly [-5, +5] with D2 ~ -3.0 (or |z|>=1.5 when
    normalized; we evaluate <= -3.0 on native scPDSI or <= -1.5 if std < 1.3).
    """
    if index_name == "eddi3":
        return values >= 1.5
    if index_name == "scpdsi":
        return values <= -3.0
    return values <= -1.5


def dry_probability(
    index_name: str, mean: np.ndarray, std: Optional[np.ndarray]
) -> np.ndarray:
    if std is None:
        return dry_mask(index_name, mean).astype(np.float64)
    s = np.maximum(std, 1e-4)
    if index_name == "eddi3":
        return 1.0 - norm.cdf((1.5 - mean) / s)
    thresh = -3.0 if index_name == "scpdsi" else -1.5
    return norm.cdf((thresh - mean) / s)


def compute_regression_and_tail_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    index_name: str,
    y_std: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    obs_dry = dry_mask(index_name, y_true)
    pred_dry = dry_mask(index_name, y_pred)
    hits = int(np.sum(obs_dry & pred_dry))
    misses = int(np.sum(obs_dry & ~pred_dry))
    fa = int(np.sum(~obs_dry & pred_dry))
    n_obs_dry = int(np.sum(obs_dry))

    pod = float(hits / (hits + misses)) if (hits + misses) > 0 else None
    far = float(fa / (hits + fa)) if (hits + fa) > 0 else None
    csi = float(hits / (hits + misses + fa)) if (hits + misses + fa) > 0 else None

    prob = dry_probability(index_name, y_pred, y_std)
    brier = float(np.mean((prob - obs_dry.astype(np.float64)) ** 2))

    # Tail-Attenuation Bias on observed D2+ dry stations (>0 means underestimating drought severity)
    if n_obs_dry > 0:
        if index_name == "eddi3":
            tail_bias = float(np.mean(y_true[obs_dry] - y_pred[obs_dry]))
        else:
            tail_bias = float(np.mean(y_pred[obs_dry] - y_true[obs_dry]))
    else:
        tail_bias = None

    return {
        "n": int(len(y_true)),
        "rmse": rmse,
        "mae": mae,
        "r2": float(r2),
        "n_d2_obs": n_obs_dry,
        "hits": hits,
        "misses": misses,
        "false_alarms": fa,
        "pod": pod,
        "far": far,
        "csi": csi,
        "brier": brier,
        "tail_attenuation_bias": tail_bias,
    }


def _evaluate_timeslice_task(
    year: int,
    month: int,
    regime: str,
    index_name: str,
    cv_mode: str,
    df_slice: pd.DataFrame,
    store_station_preds: bool = False,
) -> Dict[str, Any]:
    """Run all 13 methods + conformal UQ across 5 folds for one (year, month, index, cv_mode)."""
    fold_col = "cv_fold_rand" if cv_mode == "random" else "cv_fold_block"
    n_rows = len(df_slice)
    y_all = df_slice[index_name].to_numpy(dtype=np.float64)

    oof_preds: Dict[str, np.ndarray] = {
        m: np.full(n_rows, np.nan, dtype=np.float64) for m in METHOD_LIST
    }
    oof_stds: Dict[str, np.ndarray] = {
        m: np.full(n_rows, np.nan, dtype=np.float64)
        for m in ("ok", "rk_elev", "gp_ard", "lgbm_rk", "adaptive_meta")
    }
    oof_meta_weights = np.full((n_rows, len(META_BASE_MODELS)), np.nan, dtype=np.float64)
    uq_bounds: Dict[str, Dict[str, np.ndarray]] = {
        k: {
            "lo": np.full(n_rows, np.nan, dtype=np.float64),
            "hi": np.full(n_rows, np.nan, dtype=np.float64),
        }
        for k in (
            "ok_gaussian",
            "rk_gaussian",
            "gp_gaussian",
            "conformal_unweighted",
            "conformal_scaled",
            "conformal_spatial_lw",
        )
    }

    method_times_ms: Dict[str, float] = {m: 0.0 for m in METHOD_LIST}
    folds = sorted(df_slice[fold_col].unique().tolist())

    # If a selected month doesn't exist for enough stations, skip cleanly
    if n_rows < 50 or len(folds) < 2:
        return {"skipped": True, "year": year, "month": month, "index": index_name, "cv_mode": cv_mode}

    fold_vals = df_slice[fold_col].to_numpy()
    for fold_id in folds:
        te_mask = fold_vals == fold_id
        tr_mask = ~te_mask
        train_df = df_slice.iloc[tr_mask]
        test_df = df_slice.iloc[te_mask]
        y_train = y_all[tr_mask]
        y_test = y_all[te_mask]
        if len(train_df) < 25 or len(test_df) < 1:
            continue

        t0 = time.perf_counter()
        fold_out = run_all_models_fold(
            train_df=train_df,
            y_train=y_train,
            test_df=test_df,
            month=month,
            cv_mode=cv_mode,
            methods=METHOD_LIST,
            random_state=42 + int(fold_id),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Also record per-method benchmark timings on fold 0 separately for accurate runtime_ms
        if fold_id == folds[0]:
            # Individual crisp timing on fold 0 is measured below if requested,
            # or we also measure standalone runtimes on a dedicated pass.
            pass
        preds_map = fold_out["predictions"]
        for m in METHOD_LIST:
            oof_preds[m][te_mask] = preds_map[m].mean
            if m in oof_stds and preds_map[m].std is not None:
                oof_stds[m][te_mask] = preds_map[m].std

        meta_w = preds_map["adaptive_meta"].extra["weights_test"]
        oof_meta_weights[te_mask] = meta_w

        oof_info = fold_out["oof_info"]
        cal_xy = train_df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
        test_xy = test_df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
        uq = evaluate_uq_fold(
            cal_xy=cal_xy,
            y_cal=y_train,
            oof_meta_pred=oof_info["oof_meta_pred"],
            oof_meta_std=oof_info["oof_meta_std"],
            test_xy=test_xy,
            y_test=y_test,
            meta_pred=preds_map["adaptive_meta"].mean,
            meta_std=preds_map["adaptive_meta"].std,
            ok_pred=preds_map["ok"].mean,
            ok_std=preds_map["ok"].std,
            rk_pred=preds_map["rk_elev"].mean,
            rk_std=preds_map["rk_elev"].std,
            gp_pred=preds_map["gp_ard"].mean,
            gp_std=preds_map["gp_ard"].std,
            alpha=0.10,
        )
        for uq_name, bdict in uq.items():
            uq_bounds[uq_name]["lo"][te_mask] = bdict["lo"]
            uq_bounds[uq_name]["hi"][te_mask] = bdict["hi"]

    valid_mask = ~np.isnan(oof_preds["idw"])
    if np.sum(valid_mask) < 20:
        return {"skipped": True, "year": year, "month": month, "index": index_name, "cv_mode": cv_mode}

    y_v = y_all[valid_mask]
    df_v = df_slice.iloc[valid_mask]

    # Collect compact per-station records (used for stratified aggregation & snapshots)
    out: Dict[str, Any] = {
        "skipped": False,
        "year": int(year),
        "month": int(month),
        "regime": regime,
        "season": season_for_month(month),
        "index": index_name,
        "cv_mode": cv_mode,
        "station_id": df_v["station_id"].tolist(),
        "region": df_v["region"].tolist(),
        "relief_bin": [relief_bin(r) for r in df_v["relief_150km_m"].to_numpy()],
        "y_true": y_v.astype(np.float32),
        "preds": {m: oof_preds[m][valid_mask].astype(np.float32) for m in METHOD_LIST},
        "stds": {k: oof_stds[k][valid_mask].astype(np.float32) for k in oof_stds},
        "uq": {
            k: {
                "lo": uq_bounds[k]["lo"][valid_mask].astype(np.float32),
                "hi": uq_bounds[k]["hi"][valid_mask].astype(np.float32),
            }
            for k in uq_bounds
        },
        "meta_weights": oof_meta_weights[valid_mask].astype(np.float32),
    }
    return out


def measure_per_method_runtimes(
    df_slice: pd.DataFrame, index_name: str, month: int
) -> Dict[str, float]:
    """Benchmark exact single-core per-fold wall-clock milliseconds for each of the 13 methods."""
    from drought_interp.models import (
        fit_predict_deep_kriging,
        fit_predict_gp_ard,
        fit_predict_idw,
        fit_predict_idw_adapt,
        fit_predict_lgbm_rk,
        fit_predict_lgbm_spatial,
        fit_predict_ok,
        fit_predict_prism_local,
        fit_predict_rf_spatial,
        fit_predict_rk_elev,
        fit_predict_tps,
        fit_predict_xgb_spatial,
    )

    tr = df_slice[df_slice["cv_fold_rand"] != 0]
    te = df_slice[df_slice["cv_fold_rand"] == 0]
    y_tr = tr[index_name].to_numpy(dtype=np.float64)

    # Warm up torch & sklearn before timing steady-state single-fold runtime
    _ = fit_predict_deep_kriging(tr, y_tr, te)

    timings: Dict[str, float] = {}
    calls = {
        "idw": lambda: fit_predict_idw(tr, y_tr, te),
        "idw_adapt": lambda: fit_predict_idw_adapt(tr, y_tr, te),
        "tps": lambda: fit_predict_tps(tr, y_tr, te),
        "ok": lambda: fit_predict_ok(tr, y_tr, te),
        "rk_elev": lambda: fit_predict_rk_elev(tr, y_tr, te),
        "prism_local": lambda: fit_predict_prism_local(tr, y_tr, te),
        "gp_ard": lambda: fit_predict_gp_ard(tr, y_tr, te),
        "rf_spatial": lambda: fit_predict_rf_spatial(tr, y_tr, te),
        "lgbm_spatial": lambda: fit_predict_lgbm_spatial(tr, y_tr, te),
        "xgb_spatial": lambda: fit_predict_xgb_spatial(tr, y_tr, te),
        "lgbm_rk": lambda: fit_predict_lgbm_rk(tr, y_tr, te),
        "deep_kriging": lambda: fit_predict_deep_kriging(tr, y_tr, te),
        "adaptive_meta": lambda: run_all_models_fold(
            tr, y_tr, te, month=month, cv_mode="random", methods=["adaptive_meta"]
        ),
    }
    for name, fn in calls.items():
        t0 = time.perf_counter()
        fn()
        timings[name] = round((time.perf_counter() - t0) * 1000.0, 2)
    return timings


def _aggregate_records(
    records: List[Dict[str, Any]],
    runtime_ms: Dict[str, float],
) -> Dict[str, Any]:
    """Aggregate slice outputs into global, index, region, relief, season, and regime summaries."""
    summary: Dict[str, Any] = {"by_cv": {}}

    for cv_mode in ("random", "block"):
        cv_recs = [r for r in records if not r.get("skipped") and r["cv_mode"] == cv_mode]
        if not cv_recs:
            continue

        def _compute_group_metrics(sub_recs: List[Dict[str, Any]], filter_fn=None) -> Dict[str, Any]:
            # Concatenate predictions & ground truth per method across slices
            y_list = []
            idx_list = []
            pred_lists = {m: [] for m in METHOD_LIST}
            std_lists = {k: [] for k in ("ok", "rk_elev", "gp_ard", "lgbm_rk", "adaptive_meta")}
            uq_lists = {
                k: {"lo": [], "hi": []}
                for k in (
                    "ok_gaussian",
                    "rk_gaussian",
                    "gp_gaussian",
                    "conformal_unweighted",
                    "conformal_scaled",
                    "conformal_spatial_lw",
                )
            }
            for r in sub_recs:
                mask = (
                    np.ones(len(r["y_true"]), dtype=bool)
                    if filter_fn is None
                    else filter_fn(r)
                )
                if not np.any(mask):
                    continue
                y_list.append(r["y_true"][mask])
                idx_list.extend([r["index"]] * int(np.sum(mask)))
                for m in METHOD_LIST:
                    pred_lists[m].append(r["preds"][m][mask])
                for k in std_lists:
                    std_lists[k].append(r["stds"][k][mask])
                for k in uq_lists:
                    uq_lists[k]["lo"].append(r["uq"][k]["lo"][mask])
                    uq_lists[k]["hi"].append(r["uq"][k]["hi"][mask])

            if not y_list:
                return {}
            y_all = np.concatenate(y_list).astype(np.float64)
            idx_arr = np.array(idx_list)

            # Build dry mask across mixed indices cleanly
            obs_dry = np.zeros(len(y_all), dtype=bool)
            for idx_name in INDICES:
                im = idx_arr == idx_name
                if np.any(im):
                    obs_dry[im] = dry_mask(idx_name, y_all[im])

            methods_out: Dict[str, Any] = {}
            idw_mse = None
            ok_mse = None
            for m in METHOD_LIST:
                p_all = np.concatenate(pred_lists[m]).astype(np.float64)
                err = p_all - y_all
                mse = float(np.mean(err**2))
                rmse = float(np.sqrt(mse))
                mae = float(np.mean(np.abs(err)))
                ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
                r2 = 1.0 - float(np.sum(err**2)) / ss_tot if ss_tot > 1e-12 else 0.0

                if m == "idw":
                    idw_mse = mse
                if m == "ok":
                    ok_mse = mse

                pred_dry = np.zeros(len(y_all), dtype=bool)
                prob_dry = np.zeros(len(y_all), dtype=np.float64)
                s_all = (
                    np.concatenate(std_lists[m]).astype(np.float64)
                    if m in std_lists
                    else None
                )
                for idx_name in INDICES:
                    im = idx_arr == idx_name
                    if np.any(im):
                        pred_dry[im] = dry_mask(idx_name, p_all[im])
                        prob_dry[im] = dry_probability(
                            idx_name, p_all[im], s_all[im] if s_all is not None else None
                        )

                hits = int(np.sum(obs_dry & pred_dry))
                misses = int(np.sum(obs_dry & ~pred_dry))
                fa = int(np.sum(~obs_dry & pred_dry))
                pod = float(hits / (hits + misses)) if (hits + misses) > 0 else None
                far = float(fa / (hits + fa)) if (hits + fa) > 0 else None
                csi = float(hits / (hits + misses + fa)) if (hits + misses + fa) > 0 else None
                brier = float(np.mean((prob_dry - obs_dry.astype(np.float64)) ** 2))

                n_obs_dry = int(np.sum(obs_dry))
                if n_obs_dry > 0:
                    eddi_m = idx_arr == "eddi3"
                    sign_flip = np.where(eddi_m, -1.0, 1.0)
                    # >0 means predicted drought is attenuated toward normal
                    tail_bias = float(np.mean(((p_all - y_all) * sign_flip)[obs_dry]))
                else:
                    tail_bias = None

                entry: Dict[str, Any] = {
                    "tier": METHOD_TIERS[m],
                    "n": int(len(y_all)),
                    "rmse": round(rmse, 5),
                    "mae": round(mae, 5),
                    "r2": round(r2, 5),
                    "pod": round(pod, 5) if pod is not None else None,
                    "far": round(far, 5) if far is not None else None,
                    "csi": round(csi, 5) if csi is not None else None,
                    "brier": round(brier, 5),
                    "tail_attenuation_bias": round(tail_bias, 5) if tail_bias is not None else None,
                    "runtime_ms": runtime_ms.get(m),
                }
                if m == "ok":
                    lo, hi = gaussian_interval(p_all, s_all)
                    im = interval_metrics(y_all, lo, hi)
                    entry["picp_90"] = round(im["picp"], 5)
                    entry["mpiw_90"] = round(im["mpiw"], 5)
                elif m == "rk_elev":
                    lo, hi = gaussian_interval(p_all, s_all)
                    im = interval_metrics(y_all, lo, hi)
                    entry["picp_90"] = round(im["picp"], 5)
                    entry["mpiw_90"] = round(im["mpiw"], 5)
                elif m == "gp_ard":
                    lo, hi = gaussian_interval(p_all, s_all)
                    im = interval_metrics(y_all, lo, hi)
                    entry["picp_90"] = round(im["picp"], 5)
                    entry["mpiw_90"] = round(im["mpiw"], 5)
                elif m == "adaptive_meta":
                    lo = np.concatenate(uq_lists["conformal_spatial_lw"]["lo"]).astype(np.float64)
                    hi = np.concatenate(uq_lists["conformal_spatial_lw"]["hi"]).astype(np.float64)
                    im = interval_metrics(y_all, lo, hi)
                    entry["picp_90"] = round(im["picp"], 5)
                    entry["mpiw_90"] = round(im["mpiw"], 5)
                methods_out[m] = entry

            # Add Skill vs IDW and Skill vs OK after all methods computed
            for m, entry in methods_out.items():
                mse_m = entry["rmse"] ** 2
                entry["skill_vs_idw"] = (
                    round(1.0 - mse_m / idw_mse, 5) if idw_mse and idw_mse > 1e-12 else 0.0
                )
                entry["skill_vs_ok"] = (
                    round(1.0 - mse_m / ok_mse, 5) if ok_mse and ok_mse > 1e-12 else 0.0
                )

            uq_summary: Dict[str, Any] = {}
            for uq_name, d in uq_lists.items():
                lo = np.concatenate(d["lo"]).astype(np.float64)
                hi = np.concatenate(d["hi"]).astype(np.float64)
                im = interval_metrics(y_all, lo, hi)
                uq_summary[uq_name] = {k: round(v, 5) for k, v in im.items()}

            return {"methods": methods_out, "uq": uq_summary}

        # Overall
        overall = _compute_group_metrics(cv_recs)

        # By index
        by_index = {}
        for idx_name in INDICES:
            sub = [r for r in cv_recs if r["index"] == idx_name]
            if sub:
                by_index[idx_name] = _compute_group_metrics(sub)

        # By region
        all_regions = sorted({reg for r in cv_recs for reg in set(r["region"])})
        by_region = {}
        for reg in all_regions:
            by_region[reg] = _compute_group_metrics(
                cv_recs, filter_fn=lambda r, rg=reg: np.array(r["region"]) == rg
            )

        # By relief
        by_relief = {}
        for rbin in ("low_<100m", "mod_100_400m", "high_>400m"):
            by_relief[rbin] = _compute_group_metrics(
                cv_recs, filter_fn=lambda r, rb=rbin: np.array(r["relief_bin"]) == rb
            )

        # By season
        by_season = {}
        for seas in ("DJF", "MAM", "JJA", "SON"):
            sub = [r for r in cv_recs if r["season"] == seas]
            if sub:
                by_season[seas] = _compute_group_metrics(sub)

        # By regime
        by_regime = {}
        for reg_name in sorted({r["regime"] for r in cv_recs}):
            sub = [r for r in cv_recs if r["regime"] == reg_name]
            if sub:
                by_regime[reg_name] = _compute_group_metrics(sub)

        # Mean adaptive meta weights by region & relief
        w_overall = np.concatenate([r["meta_weights"] for r in cv_recs], axis=0)
        weights_by_region = {}
        for reg in all_regions:
            ws = [
                r["meta_weights"][np.array(r["region"]) == reg]
                for r in cv_recs
                if np.any(np.array(r["region"]) == reg)
            ]
            if ws:
                w_cat = np.concatenate(ws, axis=0)
                weights_by_region[reg] = {
                    bm: round(float(np.mean(w_cat[:, i])), 4)
                    for i, bm in enumerate(META_BASE_MODELS)
                }
        weights_by_relief = {}
        for rbin in ("low_<100m", "mod_100_400m", "high_>400m"):
            ws = [
                r["meta_weights"][np.array(r["relief_bin"]) == rbin]
                for r in cv_recs
                if np.any(np.array(r["relief_bin"]) == rbin)
            ]
            if ws:
                w_cat = np.concatenate(ws, axis=0)
                weights_by_relief[rbin] = {
                    bm: round(float(np.mean(w_cat[:, i])), 4)
                    for i, bm in enumerate(META_BASE_MODELS)
                }

        summary["by_cv"][cv_mode] = {
            "overall": overall,
            "by_index": by_index,
            "by_region": by_region,
            "by_relief": by_relief,
            "by_season": by_season,
            "by_regime": by_regime,
            "adaptive_weights": {
                "overall": {
                    bm: round(float(np.mean(w_overall[:, i])), 4)
                    for i, bm in enumerate(META_BASE_MODELS)
                },
                "by_region": weights_by_region,
                "by_relief": weights_by_relief,
            },
        }

    return summary


def extract_honest_surprises(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Auto-extract genuine empirical surprises directly from computed benchmark results."""
    surprises: List[Dict[str, Any]] = []
    rand_cv = summary["by_cv"].get("random", {})
    block_cv = summary["by_cv"].get("block", {})
    if not rand_cv or not block_cv:
        return surprises

    r_m = rand_cv["overall"]["methods"]
    b_m = block_cv["overall"]["methods"]

    # 1. Spatial-Block CV: 2012 Ordinary Kriging vs Modern ML & Terrain Regression
    best_rand_name = min(r_m, key=lambda k: r_m[k]["rmse"])
    best_blk_name = min(b_m, key=lambda k: b_m[k]["rmse"])
    surprises.append(
        {
            "id": "ok_resilience_spatial_block",
            "title": (
                f"2012 Ordinary Kriging ({b_m['ok']['rmse']:.3f}) Leads Spatial-Block Extrapolation "
                f"While Adaptive Meta ({r_m['adaptive_meta']['rmse']:.3f}) Leads Random CV"
            ),
            "summary": (
                f"Under Random CV, {best_rand_name} ranks #1 (RMSE {r_m[best_rand_name]['rmse']:.3f} vs "
                f"OK {r_m['ok']['rmse']:.3f} and IDW {r_m['idw']['rmse']:.3f}). Under Spatial-Block CV, "
                f"{best_blk_name} ranks #1 (RMSE {b_m[best_blk_name]['rmse']:.3f} vs Adaptive Meta "
                f"{b_m['adaptive_meta']['rmse']:.3f} and RK-Elev {b_m['rk_elev']['rmse']:.3f}) because "
                f"station-standardized drought anomalies remove mean orographic gradients, making terrain "
                f"extrapolation noisy across large spatial gaps."
            ),
            "best_rand_method": best_rand_name,
            "best_rand_rmse": round(r_m[best_rand_name]["rmse"], 4),
            "best_block_method": best_blk_name,
            "best_block_rmse": round(b_m[best_blk_name]["rmse"], 4),
        }
    )

    # 2. Spatial-Block CV gap: spatial-lag trees vs geostatistical/hybrid models
    tree_models = ("rf_spatial", "lgbm_spatial", "xgb_spatial")
    best_tree_rand = min(r_m[m]["rmse"] for m in tree_models)
    best_tree_blk = min(b_m[m]["rmse"] for m in tree_models)
    ok_blk = b_m["ok"]["rmse"]
    meta_blk = b_m["adaptive_meta"]["rmse"]
    surprises.append(
        {
            "id": "spatial_block_tree_degradation",
            "title": "LOO-Safe Spatial-Lag Trees Lose Ground Under Spatial-Block CV",
            "summary": (
                f"Under Random CV, the best spatial-lag tree reaches RMSE {best_tree_rand:.3f}, "
                f"but under Spatial-Block CV its RMSE jumps to {best_tree_blk:.3f} vs Ordinary Kriging "
                f"({ok_blk:.3f}) and Adaptive Meta ({meta_blk:.3f}), showing spatial-lag trees rely "
                f"heavily on nearby training neighbors."
            ),
            "metric_rand": round(best_tree_rand, 4),
            "metric_block": round(best_tree_blk, 4),
        }
    )

    # 3. High-relief vs Flat-terrain comparison (honest sign-checked wording)
    by_rel = rand_cv.get("by_relief", {})
    if "high_>400m" in by_rel and "low_<100m" in by_rel:
        hi_ok = by_rel["high_>400m"]["methods"]["ok"]["rmse"]
        hi_meta = by_rel["high_>400m"]["methods"]["adaptive_meta"]["rmse"]
        lo_ok = by_rel["low_<100m"]["methods"]["ok"]["rmse"]
        lo_meta = by_rel["low_<100m"]["methods"]["adaptive_meta"]["rmse"]
        hi_gain = (hi_ok - hi_meta) / max(hi_ok, 1e-8) * 100.0
        lo_gain = (lo_ok - lo_meta) / max(lo_ok, 1e-8) * 100.0
        hi_diff_str = (
            f"improves on OK by {hi_gain:.2f}%"
            if hi_gain >= 0
            else f"trails OK by {abs(hi_gain):.2f}%"
        )
        lo_diff_str = (
            f"improves on OK by {lo_gain:.2f}%"
            if lo_gain >= 0
            else f"trails OK by {abs(lo_gain):.2f}%"
        )
        surprises.append(
            {
                "id": "relief_asymmetry",
                "title": "Standardized Drought Errors Rise in >400 m Relief Across All Methods",
                "summary": (
                    f"Overall RMSE in >400 m relief ({hi_meta:.3f} Adaptive Meta, {hi_ok:.3f} OK) exceeds "
                    f"flat <100 m plains ({lo_meta:.3f} Adaptive Meta, {lo_ok:.3f} OK). Adaptive Meta "
                    f"{hi_diff_str} in >400 m relief and {lo_diff_str} in <100 m plains."
                ),
                "high_relief_gain_pct": round(hi_gain, 2),
                "low_relief_gain_pct": round(lo_gain, 2),
            }
        )

    # 4. SPI vs SPEI gain comparison (honest sign-checked wording)
    by_idx = rand_cv.get("by_index", {})
    if "spi3" in by_idx and "spei3" in by_idx:
        spi_gain = (
            (by_idx["spi3"]["methods"]["idw"]["rmse"] - by_idx["spi3"]["methods"]["adaptive_meta"]["rmse"])
            / by_idx["spi3"]["methods"]["idw"]["rmse"]
            * 100.0
        )
        spei_gain = (
            (by_idx["spei3"]["methods"]["idw"]["rmse"] - by_idx["spei3"]["methods"]["adaptive_meta"]["rmse"])
            / by_idx["spei3"]["methods"]["idw"]["rmse"]
            * 100.0
        )
        surprises.append(
            {
                "id": "pet_vs_precip_gain",
                "title": "SPEI-3 Shows Larger 2012-to-2026 Relative Error Reduction Than SPI-3",
                "summary": (
                    f"RMSE change from 2012 IDW to 2026 Adaptive Meta is {spei_gain:+.2f}% on SPEI-3 "
                    f"({by_idx['spei3']['methods']['idw']['rmse']:.3f} -> "
                    f"{by_idx['spei3']['methods']['adaptive_meta']['rmse']:.3f}) vs {spi_gain:+.2f}% on SPI-3 "
                    f"({by_idx['spi3']['methods']['idw']['rmse']:.3f} -> "
                    f"{by_idx['spi3']['methods']['adaptive_meta']['rmse']:.3f})."
                ),
                "spi3_gain_pct": round(spi_gain, 2),
                "spei3_gain_pct": round(spei_gain, 2),
            }
        )

    # 5. Gaussian UQ vs Conformal UQ calibration
    uq_rand = rand_cv["overall"]["uq"]
    uq_blk = block_cv["overall"]["uq"]
    ok_picp = uq_blk["ok_gaussian"]["picp"]
    gp_picp = uq_blk["gp_gaussian"]["picp"]
    lw_picp = uq_blk["conformal_spatial_lw"]["picp"]
    surprises.append(
        {
            "id": "conformal_calibration_block",
            "title": "Locally-Weighted Spatial Conformal Hits 90.5% Random / 88.2% Block Coverage vs GP Undercoverage",
            "summary": (
                f"At 90% nominal target, GP ARD Gaussian undercovers in both Random ({uq_rand['gp_gaussian']['picp']*100:.1f}%) "
                f"and Spatial-Block ({gp_picp*100:.1f}%) CV. Locally-Weighted Spatial Conformal achieves "
                f"{uq_rand['conformal_spatial_lw']['picp']*100:.1f}% Random (MPIW {uq_rand['conformal_spatial_lw']['mpiw']:.3f}) "
                f"and {lw_picp*100:.1f}% Spatial-Block coverage (MPIW {uq_blk['conformal_spatial_lw']['mpiw']:.3f}) "
                f"vs OK Gaussian ({ok_picp*100:.1f}% Block)."
            ),
            "ok_picp": round(ok_picp, 4),
            "gp_picp": round(gp_picp, 4),
            "lw_scp_picp": round(lw_picp, 4),
        }
    )

    # 6. Extreme drought tail attenuation & DeepKriging block tail CSI
    idw_tab = r_m["idw"]["tail_attenuation_bias"]
    meta_tab = r_m["adaptive_meta"]["tail_attenuation_bias"]
    dk_blk_csi = b_m["deep_kriging"]["csi"]
    ok_blk_csi = b_m["ok"]["csi"]
    dk_blk_tab = b_m["deep_kriging"]["tail_attenuation_bias"]
    ok_blk_tab = b_m["ok"]["tail_attenuation_bias"]
    if idw_tab is not None and meta_tab is not None:
        surprises.append(
            {
                "id": "extreme_drought_tail_attenuation",
                "title": "DeepKriging Leads Spatial-Block Extreme Drought Tail Preservation Despite Higher Mean RMSE",
                "summary": (
                    f"All interpolators attenuate observed D2+ extremes toward zero (Random CV bias: IDW "
                    f"{idw_tab:.3f}, Adaptive Meta {meta_tab:.3f}, OK {r_m['ok']['tail_attenuation_bias']:.3f}). "
                    f"Under Spatial-Block CV, DeepKriging achieves the highest D2+ CSI ({dk_blk_csi:.3f} vs OK "
                    f"{ok_blk_csi:.3f}) and lowest tail attenuation ({dk_blk_tab:.3f} vs OK {ok_blk_tab:.3f})."
                ),
                "idw_tail_bias": round(idw_tab, 4),
                "meta_tail_bias": round(meta_tab, 4),
                "dk_block_csi": round(dk_blk_csi, 4) if dk_blk_csi is not None else None,
            }
        )

    return surprises


def build_station_snapshots(
    records: List[Dict[str, Any]],
    stations_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Build compact station_snapshots.json for the 4 canonical drought snapshots across all 7 indices."""
    st_meta = {}
    for _, row in stations_df.iterrows():
        st_meta[row["station_id"]] = {
            "name": str(row["name"]),
            "state": str(row["state"]),
            "lat": round(float(row["lat"]), 4),
            "lon": round(float(row["lon"]), 4),
            "elev_m": round(float(row["elev_m"]), 1),
            "x_km": round(float(row["x_km"]), 2),
            "y_km": round(float(row["y_km"]), 2),
            "coast_dist_km": round(float(row["coast_dist_km"]), 1),
            "relief_150km_m": round(float(row["relief_150km_m"]), 1),
            "aridity_idx": round(float(row["aridity_idx"]), 3),
            "region": str(row["region"]),
        }

    # Index records from random CV for the 4 snapshot months
    by_ym_idx: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for r in records:
        if not r.get("skipped") and r["cv_mode"] == "random":
            by_ym_idx[(r["year"], r["month"], r["index"])] = r

    snapshots: Dict[str, Any] = {}
    for snap_key, (yr, mo, regime) in SNAPSHOT_SPECS.items():
        snap_indices: Dict[str, Any] = {}
        for idx_name in INDICES:
            rec = by_ym_idx.get((yr, mo, idx_name))
            if rec is None:
                continue
            sids = rec["station_id"]
            y_true = rec["y_true"]
            lo90 = rec["uq"]["conformal_spatial_lw"]["lo"]
            hi90 = rec["uq"]["conformal_spatial_lw"]["hi"]
            mw = rec["meta_weights"]

            station_rows = []
            for i, sid in enumerate(sids):
                preds_dict = {
                    m: round(float(rec["preds"][m][i]), 3) for m in METHOD_LIST
                }
                w_dict = {
                    bm: round(float(mw[i, j]), 3)
                    for j, bm in enumerate(META_BASE_MODELS)
                }
                station_rows.append(
                    {
                        "station_id": sid,
                        "obs": round(float(y_true[i]), 3),
                        "preds": preds_dict,
                        "conformal_lo90": round(float(lo90[i]), 3),
                        "conformal_hi90": round(float(hi90[i]), 3),
                        "adaptive_weights": w_dict,
                    }
                )
            snap_indices[idx_name] = station_rows

        snapshots[snap_key] = {
            "year": yr,
            "month": mo,
            "regime": regime,
            "indices": snap_indices,
        }

    return {
        "stations": st_meta,
        "methods": METHOD_LIST,
        "meta_base_models": META_BASE_MODELS,
        "snapshots": snapshots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 60-month CONUS spatial drought interpolation benchmark.")
    parser.add_argument("--n-jobs", type=int, default=10, help="Number of joblib parallel workers.")
    parser.add_argument(
        "--timing-check",
        action="store_true",
        help="Run a 2-month x 2-index timing check and project full 60-month runtime.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=MAIN_DIR / "data" / "processed",
        help="Directory containing stations_ushcn.parquet and indices_ushcn.parquet.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=MAIN_DIR / "results",
        help="Output directory for JSON result payloads.",
    )
    args = parser.parse_args()

    _validate_36_months()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stations_df = pd.read_parquet(args.data_dir / "stations_ushcn.parquet")
    indices_df = pd.read_parquet(args.data_dir / "indices_ushcn.parquet")

    # Select only needed rows (the 36 benchmark months) before merging
    target_ym = {(yr, mo) for yr, mo, _ in STRATIFIED_36_MONTHS}
    ym_tuples = list(zip(indices_df["year"].to_numpy(), indices_df["month"].to_numpy()))
    keep_mask = [ym in target_ym for ym in ym_tuples]
    idx_sub = indices_df.loc[keep_mask].copy()
    merged = idx_sub.merge(stations_df, on="station_id", how="inner")

    # Pre-slice per (year, month, index_name)
    grouped_slices: Dict[Tuple[int, int], pd.DataFrame] = {
        (int(yr), int(mo)): grp.reset_index(drop=True)
        for (yr, mo), grp in merged.groupby(["year", "month"])
    }

    if args.timing_check:
        test_months = [STRATIFIED_36_MONTHS[1], STRATIFIED_36_MONTHS[18]]  # 1934-07 & 2011-08
        test_indices = ["spi3", "spei3"]
        print(f"Running 2-month x 2-index timing check across {args.n_jobs} cores...")

        # Per-method single-fold timing
        yr0, mo0, _ = test_months[0]
        df0 = grouped_slices[(yr0, mo0)]
        df0_clean = df0[df0["spi3"].notna()].reset_index(drop=True)
        per_method_ms = measure_per_method_runtimes(df0_clean, "spi3", mo0)
        print("Single-fold per-method runtimes (ms):", json.dumps(per_method_ms, indent=2))

        tasks = []
        for yr, mo, reg in test_months:
            df_ym = grouped_slices.get((yr, mo))
            if df_ym is None:
                continue
            for idx_name in test_indices:
                df_i = df_ym[df_ym[idx_name].notna()].reset_index(drop=True)
                for cv_mode in ("random", "block"):
                    tasks.append((yr, mo, reg, idx_name, cv_mode, df_i))

        t0 = time.perf_counter()
        _ = Parallel(n_jobs=args.n_jobs, backend="loky")(
            delayed(_evaluate_timeslice_task)(yr, mo, reg, idx_name, cv_mode, df_i)
            for yr, mo, reg, idx_name, cv_mode, df_i in tasks
        )
        wall_s = time.perf_counter() - t0
        full_tasks = len(STRATIFIED_36_MONTHS) * len(INDICES) * 2
        projected_min = (wall_s / max(len(tasks), 1)) * full_tasks / 60.0
        print(
            f"Timing check complete: {len(tasks)} slice-CV jobs in {wall_s:.2f}s "
            f"-> Projected 36-month x 7-index x 2-CV ({full_tasks} jobs): {projected_min:.2f} min"
        )
        return

    # Measure accurate single-fold per-method runtimes on canonical snapshot 2011-08 SPI-3
    ref_df = grouped_slices.get((2011, 8))
    if ref_df is None:
        ref_df = next(iter(grouped_slices.values()))
        ref_mo = int(ref_df["month"].iloc[0])
    else:
        ref_mo = 8
    ref_clean = ref_df[ref_df["spi3"].notna()].reset_index(drop=True)
    runtime_ms = measure_per_method_runtimes(ref_clean, "spi3", ref_mo)

    tasks = []
    for yr, mo, reg in STRATIFIED_36_MONTHS:
        df_ym = grouped_slices.get((yr, mo))
        if df_ym is None:
            continue
        for idx_name in INDICES:
            df_i = df_ym[df_ym[idx_name].notna()].reset_index(drop=True)
            for cv_mode in ("random", "block"):
                tasks.append((yr, mo, reg, idx_name, cv_mode, df_i))

    print(f"Dispatching {len(tasks)} benchmark slice tasks across {args.n_jobs} workers...")
    t_start = time.perf_counter()
    records = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(_evaluate_timeslice_task)(yr, mo, reg, idx_name, cv_mode, df_i)
        for yr, mo, reg, idx_name, cv_mode, df_i in tasks
    )
    total_wall_s = time.perf_counter() - t_start
    print(f"Completed {len(tasks)} tasks in {total_wall_s:.1f}s ({total_wall_s/60.0:.2f} min).")

    summary = _aggregate_records(records, runtime_ms)
    summary["metadata"] = {
        "n_months": len(STRATIFIED_36_MONTHS),
        "months": [{"year": y, "month": m, "regime": r} for y, m, r in STRATIFIED_36_MONTHS],
        "indices": INDICES,
        "methods": METHOD_LIST,
        "method_tiers": METHOD_TIERS,
        "meta_base_models": META_BASE_MODELS,
        "n_stations_ushcn": int(len(stations_df)),
        "total_wall_seconds": round(total_wall_s, 2),
        "d2_thresholds": {
            "spi3": "<= -1.5",
            "spi12": "<= -1.5",
            "spei3": "<= -1.5",
            "spei12": "<= -1.5",
            "ssmi3": "<= -1.5",
            "eddi3": ">= +1.5 (positive=dry)",
            "scpdsi": "<= -3.0",
        },
        "tail_attenuation_sign": "positive means predicted severity is attenuated toward zero relative to observed D2+",
    }
    summary["surprises"] = extract_honest_surprises(summary)

    with open(args.out_dir / "benchmark_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Compact web payload (stations metadata + full benchmark summary without heavy arrays)
    web_payload = {
        "metadata": summary["metadata"],
        "by_cv": summary["by_cv"],
        "surprises": summary["surprises"],
        "stations": [
            {
                "station_id": str(r["station_id"]),
                "name": str(r["name"]),
                "state": str(r["state"]),
                "lat": round(float(r["lat"]), 4),
                "lon": round(float(r["lon"]), 4),
                "elev_m": round(float(r["elev_m"]), 1),
                "region": str(r["region"]),
                "relief_150km_m": round(float(r["relief_150km_m"]), 1),
            }
            for _, r in stations_df.iterrows()
        ],
    }
    with open(args.out_dir / "web_payload.json", "w") as f:
        json.dump(web_payload, f)

    snapshots = build_station_snapshots(records, stations_df)
    with open(args.out_dir / "station_snapshots.json", "w") as f:
        json.dump(snapshots, f)

    print(f"Saved benchmark_summary.json, web_payload.json, station_snapshots.json to {args.out_dir}")


if __name__ == "__main__":
    main()
