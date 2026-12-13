"""Gate 2 verification tests: anti-leakage, folded-neighbor checks, conformal coverage, and benchmark integrity."""
import json
import math
import sys
import numpy as np
import pandas as pd
import pytest

from conftest import EXPECTED_INDICES, EXPECTED_METHODS, MAIN_DIR, RESULTS_DIR

if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))


def _load_json(filename: str) -> dict:
    path = RESULTS_DIR / filename
    if not path.exists():
        pytest.skip(f"Gate 2 artifact not yet generated: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_no_nan_inf(obj, prefix: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_nan_inf(v, f"{prefix}[{idx}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {prefix}: {obj}"


def _make_synthetic_stations(n: int, seed: int = 123) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_km = rng.uniform(-1800.0, 1800.0, n)
    y_km = rng.uniform(-1000.0, 1000.0, n)
    lat = 38.0 + y_km / 111.0
    lon = -96.0 + x_km / 88.0
    elev_m = rng.uniform(50.0, 2200.0, n)
    coast_dist_km = rng.uniform(20.0, 1400.0, n)
    relief_150km_m = rng.normal(0.0, 250.0, n)
    aridity_idx = rng.uniform(0.2, 1.5, n)
    # Assign 6 spatial blocks deterministically by x_km quantiles
    spatial_block = pd.qcut(x_km, q=6, labels=False).astype(np.int32)
    df = pd.DataFrame(
        {
            "station_id": [f"SYN{i:04d}" for i in range(n)],
            "lat": lat,
            "lon": lon,
            "elev_m": elev_m,
            "x_km": x_km,
            "y_km": y_km,
            "coast_dist_km": coast_dist_km,
            "relief_150km_m": relief_150km_m,
            "aridity_idx": aridity_idx,
            "spatial_block": spatial_block,
        }
    )
    y = (
        np.sin(x_km / 600.0)
        + 0.5 * np.cos(y_km / 500.0)
        - 0.3 * (elev_m / 1000.0)
        + rng.normal(0.0, 0.25, n)
    )
    return df, y


def test_spatial_lag_excludes_self_and_folded_neighbors():
    """Synthetic leak-injection test: perturbing y_train[i] must NOT alter row i's own lag features."""
    from drought_interp.models import _inner_cv_splits, build_spatial_lag_features

    df, y = _make_synthetic_stations(100, seed=7)
    train_df = df.iloc[:75].reset_index(drop=True)
    test_df = df.iloc[75:].reset_index(drop=True)
    y_train = y[:75].copy()

    X_tr_1, X_te_1 = build_spatial_lag_features(train_df, y_train, test_df)

    # Inject huge target spike on training station 0
    y_train_spike = y_train.copy()
    y_train_spike[0] += 500.0
    X_tr_2, X_te_2 = build_spatial_lag_features(train_df, y_train_spike, test_df)

    # Row 0's own training features must be invariant to y_train[0] (strict LOO exclusion)
    assert np.allclose(X_tr_1[0], X_tr_2[0], atol=1e-12), "Self-target leakage detected in spatial lag features!"
    # Test features near station 0 should reflect training spike (confirming lag features are active)
    assert not np.allclose(X_te_1, X_te_2), "Expected test lag features to respond to training targets"

    # Folded-neighbor check: inner spatial-block CV must never share a spatial_block across train and val
    splits = _inner_cv_splits(train_df, n_splits=3, cv_mode="block", random_state=42)
    assert len(splits) >= 2
    blocks = train_df["spatial_block"].to_numpy()
    for tr_i, va_i in splits:
        assert len(set(blocks[tr_i]).intersection(set(blocks[va_i]))) == 0, (
            "Spatial block leaked across inner CV train/val split"
        )


def test_run_all_models_fold_no_nans_and_convex_meta_weights():
    """Verify all 13 models run cleanly on synthetic data without leakage or NaNs."""
    from drought_interp.models import METHOD_LIST, run_all_models_fold

    df, y = _make_synthetic_stations(110, seed=99)
    train_df = df.iloc[:80].reset_index(drop=True)
    test_df = df.iloc[80:].reset_index(drop=True)
    y_train = y[:80]

    out = run_all_models_fold(
        train_df=train_df,
        y_train=y_train,
        test_df=test_df,
        month=7,
        cv_mode="block",
        methods=METHOD_LIST,
        random_state=42,
    )
    preds = out["predictions"]
    assert set(preds.keys()) == set(METHOD_LIST)
    for m in METHOD_LIST:
        arr = preds[m].mean
        assert arr.shape == (len(test_df),)
        assert np.all(np.isfinite(arr)), f"Non-finite prediction in {m}"

    w_te = preds["adaptive_meta"].extra["weights_test"]
    assert w_te.shape == (len(test_df), 5)
    assert np.all(w_te >= 0.0)
    assert np.allclose(np.sum(w_te, axis=1), 1.0, atol=1e-6)

    oof_info = out["oof_info"]
    assert oof_info["oof_meta_pred"].shape == (len(train_df),)
    assert np.all(np.isfinite(oof_info["oof_meta_pred"]))
    assert np.all(oof_info["oof_meta_std"] > 0.0)


def test_conformal_synthetic_coverage():
    """Verify locally-weighted spatial conformal achieves ~90% coverage and lo <= hi on synthetic data."""
    from drought_interp.conformal import interval_metrics, locally_weighted_spatial_conformal

    rng = np.random.default_rng(2026)
    n_cal, n_test = 300, 300
    cal_xy = rng.uniform(-1000, 1000, (n_cal, 2))
    test_xy = rng.uniform(-1000, 1000, (n_test, 2))

    cal_scale = 0.2 + 0.3 * (np.abs(cal_xy[:, 0]) / 1000.0)
    test_scale = 0.2 + 0.3 * (np.abs(test_xy[:, 0]) / 1000.0)

    pred_cal = np.zeros(n_cal)
    y_cal = rng.normal(0.0, cal_scale)
    pred_test = np.zeros(n_test)
    y_test = rng.normal(0.0, test_scale)

    lo, hi, q = locally_weighted_spatial_conformal(
        cal_xy, y_cal, pred_cal, cal_scale, test_xy, pred_test, test_scale, alpha=0.10
    )
    assert np.all(lo <= hi)
    assert np.all(np.isfinite(q))
    met = interval_metrics(y_test, lo, hi, alpha=0.10)
    assert 0.84 <= met["picp"] <= 0.96, f"Synthetic conformal PICP={met['picp']:.3f} out of range"


def test_benchmark_summary_completeness_and_no_nans():
    """Verify all 13 methods x 7 indices exist in benchmark_summary.json with zero NaNs/Infs."""
    data = _load_json("benchmark_summary.json")
    _assert_no_nan_inf(data)

    for cv_mode in ("random", "block"):
        cv = data["by_cv"][cv_mode]
        for m in EXPECTED_METHODS:
            assert m in cv["overall"]["methods"], f"Missing {m} in {cv_mode} overall"
        for idx in EXPECTED_INDICES:
            assert idx in cv["by_index"], f"Missing {idx} in {cv_mode} by_index"
            for m in EXPECTED_METHODS:
                assert m in cv["by_index"][idx]["methods"], f"Missing {m} in {cv_mode}/{idx}"


def test_conformal_coverage_and_surprises_sync():
    """Verify benchmark conformal PICP@90% in [0.85, 0.95] and surprises[] match raw JSON numbers."""
    data = _load_json("benchmark_summary.json")
    for cv_mode in ("random", "block"):
        uq = data["by_cv"][cv_mode]["overall"]["uq"]
        picp = uq["conformal_spatial_lw"]["picp"]
        assert 0.85 <= picp <= 0.95, f"{cv_mode} conformal_spatial_lw PICP={picp} outside [0.85, 0.95]"

    # Cross-check surprises[] claims against raw numbers
    rand_m = data["by_cv"]["random"]["overall"]["methods"]
    blk_m = data["by_cv"]["block"]["overall"]["methods"]
    by_id = {s["id"]: s for s in data.get("surprises", [])}

    if "spatial_block_tree_degradation" in by_id:
        s = by_id["spatial_block_tree_degradation"]
        trees = ("rf_spatial", "lgbm_spatial", "xgb_spatial")
        assert abs(s["metric_rand"] - min(rand_m[m]["rmse"] for m in trees)) < 1e-3
        assert abs(s["metric_block"] - min(blk_m[m]["rmse"] for m in trees)) < 1e-3

    if "conformal_calibration_block" in by_id:
        s = by_id["conformal_calibration_block"]
        uq_blk = data["by_cv"]["block"]["overall"]["uq"]
        assert abs(s["ok_picp"] - uq_blk["ok_gaussian"]["picp"]) < 1e-3
        assert abs(s["gp_picp"] - uq_blk["gp_gaussian"]["picp"]) < 1e-3
        assert abs(s["lw_scp_picp"] - uq_blk["conformal_spatial_lw"]["picp"]) < 1e-3


def test_ablations_and_snapshots_no_nans():
    """Verify ablations_summary.json, web_payload.json, and station_snapshots.json have no NaNs/Infs."""
    for name in ("ablations_summary.json", "web_payload.json", "station_snapshots.json"):
        data = _load_json(name)
        _assert_no_nan_inf(data)

    abl = _load_json("ablations_summary.json")
    for key in (
        "station_density_thinning",
        "record_length_nonstationarity",
        "c2i_vs_i2c_jensen",
        "cross_network_uscrn",
        "pareto_frontier",
        "coop_cross_network",
        "density_vs_algorithm",
    ):
        assert key in abl and len(abl[key]) > 0, f"Missing or empty ablation key: {key}"
