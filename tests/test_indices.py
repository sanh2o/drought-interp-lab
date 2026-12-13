"""Gate 1 verification tests: NOAA USHCN/USCRN ingestion, drought indices, and spatial features."""
import numpy as np
import pandas as pd
import pytest

from conftest import DATA_PROCESSED, EXPECTED_REGIONS


USHCN_STATIONS_COLS = [
    "station_id",
    "name",
    "state",
    "lat",
    "lon",
    "elev_m",
    "x_km",
    "y_km",
    "coast_dist_km",
    "relief_150km_m",
    "aridity_idx",
    "region",
    "spatial_block",
    "cv_fold_rand",
    "cv_fold_block",
]

USCRN_STATIONS_COLS = USHCN_STATIONS_COLS + ["has_soil_moisture"]

USHCN_INDICES_COLS = [
    "station_id",
    "year",
    "month",
    "prcp_mm",
    "tmax_c",
    "tmin_c",
    "pet_mm",
    "spi3",
    "spi12",
    "spei3",
    "spei12",
    "eddi3",
    "scpdsi",
    "ssmi3",
    "spi3_30yr",
    "spei3_30yr",
    "spi3_50yr",
    "spei3_50yr",
]

USCRN_INDICES_COLS = [
    "station_id",
    "year",
    "month",
    "prcp_mm",
    "tmax_c",
    "tmin_c",
    "pet_mm",
    "spi3",
    "spi12",
    "spei3",
    "spei12",
    "eddi3",
    "scpdsi",
    "ssmi3",
    "sm5_anom",
    "sm20_anom",
    "sm50_anom",
]


def _require_processed(filename: str) -> pd.DataFrame:
    path = DATA_PROCESSED / filename
    if not path.exists():
        pytest.skip(f"Gate 1 artifact not yet generated: {path}")
    return pd.read_parquet(path)


def test_parquet_schemas():
    """Verify all 4 processed Parquet files exist and match the Shared Data Contract."""
    df_ushcn_st = _require_processed("stations_ushcn.parquet")
    df_uscrn_st = _require_processed("stations_uscrn.parquet")
    df_coop_st = _require_processed("stations_coop.parquet")
    df_ushcn_ix = _require_processed("indices_ushcn.parquet")
    df_uscrn_ix = _require_processed("indices_uscrn.parquet")
    df_coop_ix = _require_processed("indices_coop.parquet")

    assert list(df_ushcn_st.columns) == USHCN_STATIONS_COLS
    assert list(df_uscrn_st.columns) == USCRN_STATIONS_COLS
    assert list(df_coop_st.columns) == USHCN_STATIONS_COLS
    assert list(df_ushcn_ix.columns) == USHCN_INDICES_COLS
    assert list(df_uscrn_ix.columns) == USCRN_INDICES_COLS
    # COOP has at least the core 7 indices + weather columns
    for col in ["station_id", "year", "month", "prcp_mm", "tmax_c", "tmin_c", "pet_mm",
                "spi3", "spi12", "spei3", "spei12", "eddi3", "scpdsi", "ssmi3"]:
        assert col in df_coop_ix.columns, f"Missing {col} in indices_coop.parquet"

    assert len(df_ushcn_st) > 500, "Expected substantial CONUS USHCN station count"
    assert len(df_uscrn_st) > 50, "Expected substantial CONUS USCRN station count"
    assert len(df_coop_st) >= 350, f"Expected ~500 COOP stations, got {len(df_coop_st)}"
    assert len(df_ushcn_ix) > 500_000
    assert len(df_uscrn_ix) > 5_000
    assert len(df_coop_ix) > 100_000


def test_ushcn_physical_bounds():
    """Verify USHCN precip >= 0, no -9999 sentinels, and plausible CONUS temperatures."""
    df = _require_processed("indices_ushcn.parquet")
    prcp = df["prcp_mm"].dropna()
    assert len(prcp) > 0
    assert (prcp >= 0.0).all(), "Negative precipitation detected in USHCN"
    assert (prcp < 2500.0).all(), "Implausible monthly precipitation >= 2500 mm"

    for col in ("tmax_c", "tmin_c"):
        vals = df[col].dropna()
        assert len(vals) > 0
        assert (vals > -55.0).all() and (vals < 60.0).all(), f"Implausible {col} values"

    valid_t = df[["tmax_c", "tmin_c"]].dropna()
    # NOAA USHCN v2.5 FLs.52j independent pairwise homogenization produces 3/1,461,600
    # estimated-flag ('E') months with tmax_c < tmin_c; indices.py clamps tdiff >= 0.
    frac_inverted = float((valid_t["tmax_c"] < valid_t["tmin_c"] - 0.1).mean())
    assert frac_inverted < 1e-4, f"Too many tmax_c < tmin_c rows: {frac_inverted:.6f}"

    pet = df["pet_mm"].dropna()
    assert (pet >= 0.0).all(), "Negative PET detected"


def test_uscrn_independence_and_soil_moisture():
    """Verify zero overlapping station IDs between USHCN & USCRN and valid soil moisture anomalies."""
    st_ushcn = _require_processed("stations_ushcn.parquet")
    st_uscrn = _require_processed("stations_uscrn.parquet")
    ix_uscrn = _require_processed("indices_uscrn.parquet")

    overlap = set(st_ushcn["station_id"]).intersection(set(st_uscrn["station_id"]))
    assert len(overlap) == 0, f"Overlapping station IDs between USHCN and USCRN: {overlap}"

    assert st_uscrn["has_soil_moisture"].any(), "Expected USCRN stations with soil moisture"
    for col in ("sm5_anom", "sm20_anom", "sm50_anom"):
        vals = ix_uscrn[col].dropna()
        assert len(vals) > 1000, f"Too few valid values in {col}"
        assert abs(vals.mean()) < 0.15, f"{col} mean {vals.mean():.3f} far from 0"
        assert 0.7 <= vals.std() <= 1.3, f"{col} std {vals.std():.3f} far from 1"


def test_index_distributions_and_correlations():
    """Verify SPI/SPEI standardization, scPDSI vs SPEI-12 correlation, and EDDI sign convention."""
    df = _require_processed("indices_ushcn.parquet")

    for col in ("spi3", "spi12", "spei3", "spei12", "eddi3", "ssmi3"):
        vals = df[col].dropna()
        assert len(vals) > 100_000
        assert np.isfinite(vals).all()
        assert abs(vals.mean()) < 0.12, f"{col} mean={vals.mean():.4f} not near 0"
        assert 0.80 <= vals.std() <= 1.20, f"{col} std={vals.std():.4f} not near 1"

    pair_pdsi = df[["scpdsi", "spei12"]].dropna()
    r_pdsi = pair_pdsi["scpdsi"].corr(pair_pdsi["spei12"])
    assert 0.65 <= r_pdsi <= 0.92, f"scPDSI vs SPEI-12 r={r_pdsi:.4f} outside [0.65, 0.92]"

    # EDDI-3 follows Hobbins et al. (2016): positive = evaporative demand high = dry
    # whereas SPEI-3 has negative = dry. Correlation must be strongly negative.
    pair_eddi = df[["eddi3", "spei3"]].dropna()
    r_eddi = pair_eddi["eddi3"].corr(pair_eddi["spei3"])
    assert r_eddi < -0.45, f"EDDI-3 vs SPEI-3 r={r_eddi:.4f}; expected negative (positive=dry sign)"


def test_coop_independence_and_physical_bounds():
    """Verify zero 6-digit COOP suffix overlap with USHCN and valid COOP units/indices."""
    st_ushcn = _require_processed("stations_ushcn.parquet")
    st_coop = _require_processed("stations_coop.parquet")
    st_uscrn = _require_processed("stations_uscrn.parquet")
    ix_coop = _require_processed("indices_coop.parquet")

    ushcn_suffixes = {str(s)[-6:] for s in st_ushcn["station_id"]}
    coop_suffixes = {str(s)[-6:] for s in st_coop["station_id"]}
    overlap = ushcn_suffixes.intersection(coop_suffixes)
    assert len(overlap) == 0, f"Non-zero 6-digit COOP suffix overlap with USHCN: {overlap}"

    assert len(set(st_coop["station_id"]).intersection(set(st_uscrn["station_id"]))) == 0
    assert set(st_coop["region"].unique()) == EXPECTED_REGIONS

    prcp = ix_coop["prcp_mm"].dropna()
    assert len(prcp) > 0
    assert (prcp >= 0.0).all(), "Negative precipitation detected in COOP"
    assert (prcp < 2500.0).all(), "Implausible monthly precipitation >= 2500 mm in COOP"

    for col in ("tmax_c", "tmin_c"):
        vals = ix_coop[col].dropna()
        assert (vals > -55.0).all() and (vals < 60.0).all(), f"Implausible COOP {col} values"
    valid_t = ix_coop[["tmax_c", "tmin_c"]].dropna()
    assert (valid_t["tmax_c"] >= valid_t["tmin_c"] - 0.1).all(), "COOP tmax_c < tmin_c"

    for col in ("spi3", "spi12", "spei3", "spei12", "eddi3", "ssmi3"):
        vals = ix_coop[col].dropna()
        assert np.isfinite(vals).all()
        assert abs(vals.mean()) < 0.20, f"COOP {col} mean={vals.mean():.4f} far from 0"
        assert 0.75 <= vals.std() <= 1.25, f"COOP {col} std={vals.std():.4f} far from 1"

    pair_pdsi = ix_coop[["scpdsi", "spei12"]].dropna()
    r_pdsi = pair_pdsi["scpdsi"].corr(pair_pdsi["spei12"])
    assert 0.60 <= r_pdsi <= 0.94, f"COOP scPDSI vs SPEI-12 r={r_pdsi:.4f} out of bounds"

    pair_eddi = ix_coop[["eddi3", "spei3"]].dropna()
    r_eddi = pair_eddi["eddi3"].corr(pair_eddi["spei3"])
    assert r_eddi < -0.45, f"COOP EDDI-3 vs SPEI-3 r={r_eddi:.4f}; expected negative"


def test_station_features_and_cv_folds():
    """Verify CONUS regions, spatial blocks, and grouped block CV folds."""
    st = _require_processed("stations_ushcn.parquet")

    assert set(st["region"].unique()).issubset(EXPECTED_REGIONS)
    assert len(st["region"].unique()) == len(EXPECTED_REGIONS)
    assert st["spatial_block"].nunique() == 20
    assert set(st["cv_fold_rand"].unique()) == {0, 1, 2, 3, 4}
    assert set(st["cv_fold_block"].unique()) == {0, 1, 2, 3, 4}

    # Block CV must never split a spatial_block across multiple cv_fold_block values
    folds_per_block = st.groupby("spatial_block")["cv_fold_block"].nunique()
    assert (folds_per_block == 1).all(), "A spatial_block spans multiple cv_fold_block folds"

    for name in ("stations_ushcn.parquet", "stations_uscrn.parquet", "stations_coop.parquet"):
        df_s = _require_processed(name)
        assert df_s.isna().sum().sum() == 0, f"Nulls found in {name}"


def test_synthetic_indices_unit_behavior():
    """Unit tests on synthetic monthly station series for drought_interp.indices."""
    import sys
    from conftest import MAIN_DIR
    sys.path.insert(0, str(MAIN_DIR))
    from drought_interp.indices import (
        _fit_eval_gamma_spi,
        _tukey_normal_quantile,
        compute_station_indices,
    )

    # 1. Zero-precip mass handling in Gamma SPI
    months = np.tile(np.arange(1, 13, dtype=np.int32), 40)
    vals = np.full(len(months), 25.0, dtype=np.float64)
    # Month 1: 40% zeros, 60% positive
    m1_idx = np.where(months == 1)[0]
    vals[m1_idx[:16]] = 0.0
    vals[m1_idx[16:]] = np.linspace(5.0, 100.0, 24)
    base = np.ones(len(months), dtype=bool)
    spi = _fit_eval_gamma_spi(vals, months, base)
    # Zero precip should map to a negative SPI (since q=0.40 -> Phi^-1(0.40) ~ -0.253)
    assert np.allclose(spi[m1_idx[:16]], spi[m1_idx[0]], atol=1e-6)
    assert spi[m1_idx[0]] < 0.0
    assert spi[m1_idx[-1]] > 1.0

    # 2. Synthetic station series: dry shock should produce negative SPI/SPEI/scPDSI/SSMI, positive EDDI
    rng = np.random.default_rng(7)
    n_yrs = 50
    yrs = np.repeat(np.arange(1975, 1975 + n_yrs), 12)
    mos = np.tile(np.arange(1, 13), n_yrs)
    season = np.sin(2.0 * np.pi * (mos - 4) / 12.0)
    prcp = np.maximum(60.0 + 20.0 * season + rng.normal(0, 15.0, len(yrs)), 1.0)
    tmin = 8.0 + 10.0 * season + rng.normal(0, 1.0, len(yrs))
    tmax = tmin + 12.0 + rng.normal(0, 1.0, len(yrs))

    # Inject severe 12-month drought in year 2020 (low prcp, high temp/PET)
    d_mask = yrs == 2020
    prcp[d_mask] = 2.0
    tmax[d_mask] += 6.0

    df_syn = pd.DataFrame(
        {"year": yrs, "month": mos, "prcp_mm": prcp, "tmax_c": tmax, "tmin_c": tmin}
    )
    out = compute_station_indices(df_syn, lat=38.0, baseline_years=(1975, 2024), compute_variants=False)
    d2020 = out[out["year"] == 2020].iloc[-1]
    assert d2020["spi3"] < -1.2
    assert d2020["spei3"] < -1.2
    assert d2020["scpdsi"] < -1.5
    assert d2020["ssmi3"] < -1.2
    assert d2020["eddi3"] > 1.0, f"Expected positive EDDI-3 during hot drought, got {d2020['eddi3']}"

