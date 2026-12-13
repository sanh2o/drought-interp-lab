#!/usr/bin/env python3
"""Compute 7 drought indices + spatial/physiographic features for USHCN, USCRN, and COOP.

Writes exact Shared Data Contract Parquet files in main/data/processed/:
  - stations_ushcn.parquet, indices_ushcn.parquet
  - stations_uscrn.parquet, indices_uscrn.parquet
  - stations_coop.parquet,  indices_coop.parquet
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from drought_interp.features import enrich_station_features
from drought_interp.indices import (
    compute_station_indices,
    compute_uscrn_soil_moisture_anomalies,
)

RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"

STATION_COLS = [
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

COOP_INDICES_COLS = [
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
]


def _worker_station(args: tuple) -> pd.DataFrame:
    sid, df_st, lat, baseline_years, compute_variants, is_uscrn = args
    out = compute_station_indices(
        df_st,
        lat=lat,
        baseline_years=baseline_years,
        compute_variants=compute_variants,
    )
    if is_uscrn:
        out = compute_uscrn_soil_moisture_anomalies(out)
    out["station_id"] = sid
    return out


def _compute_network_indices(
    stations_df: pd.DataFrame,
    climate_df: pd.DataFrame,
    baseline_years: tuple[int, int] | None,
    compute_variants: bool,
    is_uscrn: bool,
    n_workers: int = 8,
) -> pd.DataFrame:
    lat_map = dict(zip(stations_df["station_id"], stations_df["lat"]))
    tasks = []
    for sid, grp in climate_df.groupby("station_id", sort=False):
        if sid not in lat_map:
            continue
        tasks.append((sid, grp, float(lat_map[sid]), baseline_years, compute_variants, is_uscrn))

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_worker_station, tasks, chunksize=16))
    return pd.concat(results, ignore_index=True)


def _summarize_indices(name: str, df: pd.DataFrame, cols: list[str]) -> None:
    print(f"\n=== {name} summary ({len(df):,} rows, {df['station_id'].nunique()} stations) ===")
    for c in cols:
        if c in df.columns:
            s = df[c].dropna()
            print(f"  {c:12s}: n={len(s):7,}, mean={s.mean():+.3f}, std={s.std():.3f}, min={s.min():+.2f}, max={s.max():+.2f}")
    sub = df[["scpdsi", "spei12", "spi3", "spei3", "eddi3", "ssmi3"]].dropna()
    if len(sub) > 100:
        r_sc_spei12 = sub["scpdsi"].corr(sub["spei12"])
        r_spi3_spei3 = sub["spi3"].corr(sub["spei3"])
        r_eddi_spei3 = sub["eddi3"].corr(sub["spei3"])
        print(
            f"  Correlations: corr(scPDSI, SPEI-12)={r_sc_spei12:.4f}, "
            f"corr(SPI-3, SPEI-3)={r_spi3_spei3:.4f}, "
            f"corr(EDDI-3, SPEI-3)={r_eddi_spei3:.4f} (expected negative since EDDI+ = dry)"
        )


def main() -> None:
    t0 = time.time()
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. USHCN (reference network: 1926-2025 baseline)
    ushcn_st_raw = pd.read_parquet(RAW_DIR / "ushcn_stations_raw.parquet")
    ushcn_clim = pd.read_parquet(RAW_DIR / "ushcn_clean.parquet")
    print(f"Computing USHCN indices for {len(ushcn_st_raw)} stations...")
    ushcn_idx = _compute_network_indices(
        ushcn_st_raw,
        ushcn_clim,
        baseline_years=(1926, 2025),
        compute_variants=True,
        is_uscrn=False,
    )
    ushcn_idx = ushcn_idx[(ushcn_idx["year"] >= 1926) & (ushcn_idx["year"] <= 2025)].copy()
    ushcn_idx = ushcn_idx[USHCN_INDICES_COLS].sort_values(["station_id", "year", "month"]).reset_index(drop=True)

    ushcn_st, km_model, block_to_fold = enrich_station_features(ushcn_st_raw, ushcn_idx)
    ushcn_st = ushcn_st[STATION_COLS].sort_values("station_id").reset_index(drop=True)
    ushcn_st.to_parquet(PROC_DIR / "stations_ushcn.parquet", index=False)
    ushcn_idx.to_parquet(PROC_DIR / "indices_ushcn.parquet", index=False)
    _summarize_indices("USHCN", ushcn_idx, ["spi3", "spi12", "spei3", "spei12", "eddi3", "scpdsi", "ssmi3"])
    print("USHCN region counts:\n", ushcn_st["region"].value_counts().to_dict())

    # 2. USCRN (~2000-2026 full record baseline + soil moisture anomalies)
    uscrn_st_raw = pd.read_parquet(RAW_DIR / "uscrn_stations_raw.parquet")
    uscrn_clim = pd.read_parquet(RAW_DIR / "uscrn_clean.parquet")
    print(f"\nComputing USCRN indices for {len(uscrn_st_raw)} stations...")
    uscrn_idx = _compute_network_indices(
        uscrn_st_raw,
        uscrn_clim,
        baseline_years=None,
        compute_variants=False,
        is_uscrn=True,
    )
    # Keep rows where at least climate data or soil moisture is present
    uscrn_idx = uscrn_idx[
        uscrn_idx["prcp_mm"].notna() | uscrn_idx["tmax_c"].notna() | uscrn_idx["sm5_anom"].notna()
    ].copy()
    uscrn_idx = uscrn_idx[USCRN_INDICES_COLS].sort_values(["station_id", "year", "month"]).reset_index(drop=True)

    uscrn_st, _, _ = enrich_station_features(
        uscrn_st_raw,
        uscrn_idx,
        ref_stations_df=ushcn_st,
        kmeans_model=km_model,
        block_to_fold=block_to_fold,
    )
    uscrn_st = uscrn_st[STATION_COLS + ["has_soil_moisture"]].sort_values("station_id").reset_index(drop=True)
    uscrn_st.to_parquet(PROC_DIR / "stations_uscrn.parquet", index=False)
    uscrn_idx.to_parquet(PROC_DIR / "indices_uscrn.parquet", index=False)
    _summarize_indices("USCRN", uscrn_idx, ["spi3", "spi12", "spei3", "spei12", "eddi3", "scpdsi", "ssmi3", "sm5_anom", "sm20_anom", "sm50_anom"])

    # 3. Non-USHCN NWS COOP (~500 independent stations, 1971-2025 baseline)
    coop_st_raw = pd.read_parquet(RAW_DIR / "coop_stations_raw.parquet")
    coop_clim = pd.read_parquet(RAW_DIR / "coop_clean.parquet")
    print(f"\nComputing Non-USHCN COOP indices for {len(coop_st_raw)} stations...")
    coop_idx = _compute_network_indices(
        coop_st_raw,
        coop_clim,
        baseline_years=(1971, 2025),
        compute_variants=False,
        is_uscrn=False,
    )
    coop_idx = coop_idx[(coop_idx["year"] >= 1971) & (coop_idx["year"] <= 2025)].copy()
    coop_idx = coop_idx[COOP_INDICES_COLS].sort_values(["station_id", "year", "month"]).reset_index(drop=True)

    coop_st, _, _ = enrich_station_features(
        coop_st_raw,
        coop_idx,
        ref_stations_df=ushcn_st,
        kmeans_model=km_model,
        block_to_fold=block_to_fold,
    )
    coop_st = coop_st[STATION_COLS].sort_values("station_id").reset_index(drop=True)
    coop_st.to_parquet(PROC_DIR / "stations_coop.parquet", index=False)
    coop_idx.to_parquet(PROC_DIR / "indices_coop.parquet", index=False)
    _summarize_indices("COOP", coop_idx, ["spi3", "spi12", "spei3", "spei12", "eddi3", "scpdsi", "ssmi3"])
    print("COOP region counts:\n", coop_st["region"].value_counts().to_dict())

    print(f"\nAll processed Parquet files written in {time.time() - t0:.1f}s to {PROC_DIR}")


if __name__ == "__main__":
    main()
