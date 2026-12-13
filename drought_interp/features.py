"""Spatial, topographic, climatic, and cross-validation feature engineering for CONUS stations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

# Simplified CONUS coastline polylines (lat, lon) covering Pacific, Gulf, and Atlantic coasts
_PACIFIC_COAST = [
    (48.38, -124.73), (47.90, -124.64), (46.90, -124.14), (46.25, -124.05),
    (45.55, -123.96), (44.63, -124.06), (43.37, -124.34), (42.05, -124.28),
    (40.80, -124.19), (39.44, -123.82), (38.30, -123.06), (37.77, -122.51),
    (36.80, -121.95), (35.36, -120.87), (34.45, -120.47), (34.01, -118.80),
    (33.60, -117.90), (32.54, -117.12),
]

_GULF_ATLANTIC_COAST = [
    (25.95, -97.14), (27.80, -97.07), (28.95, -95.30), (29.30, -94.79),
    (29.76, -93.35), (29.55, -91.50), (29.10, -89.25), (30.25, -88.05),
    (30.38, -86.45), (29.68, -85.35), (29.15, -83.05), (27.95, -82.85),
    (26.14, -81.81), (25.15, -81.05), (25.77, -80.13), (26.71, -80.03),
    (28.40, -80.60), (29.90, -81.29), (30.72, -81.45), (31.98, -80.85),
    (32.78, -79.93), (33.85, -78.60), (34.65, -77.05), (35.22, -75.53),
    (36.85, -75.98), (37.90, -75.35), (38.78, -75.08), (39.36, -74.42),
    (40.57, -73.98), (41.05, -71.95), (41.67, -69.95), (42.36, -70.98),
    (43.08, -70.71), (43.66, -70.25), (44.39, -68.20), (44.90, -66.99),
]

CONUS_REGIONS = [
    "Pacific/Cascades",
    "Rockies/Intermountain",
    "Southwest Arid",
    "Northern Plains",
    "Southern Plains/TX",
    "Midwest",
    "East/Southeast",
]


def project_albers_conus(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 (lat, lon) to EPSG:5070 NAD83/WGS84 CONUS Albers Equal-Area (x_km, y_km)."""
    a = 6378137.0
    e2 = 0.00669437999014
    e = np.sqrt(e2)

    phi1 = np.deg2rad(29.5)
    phi2 = np.deg2rad(45.5)
    phi0 = np.deg2rad(23.0)
    lam0 = np.deg2rad(-96.0)

    def _q(phi: np.ndarray | float) -> np.ndarray | float:
        s = np.sin(phi)
        return (1.0 - e2) * (
            s / (1.0 - e2 * s * s) - (1.0 / (2.0 * e)) * np.log((1.0 - e * s) / (1.0 + e * s))
        )

    def _m(phi: np.ndarray | float) -> np.ndarray | float:
        s = np.sin(phi)
        return np.cos(phi) / np.sqrt(1.0 - e2 * s * s)

    q0 = _q(phi0)
    q1 = _q(phi1)
    q2 = _q(phi2)
    m1 = _m(phi1)
    m2 = _m(phi2)

    n = (m1 * m1 - m2 * m2) / (q2 - q1)
    c_val = m1 * m1 + n * q1
    rho0 = a * np.sqrt(c_val - n * q0) / n

    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    q = _q(phi)
    rho = a * np.sqrt(np.maximum(c_val - n * q, 0.0)) / n
    theta = n * (lam - lam0)

    x_km = (rho * np.sin(theta)) / 1000.0
    y_km = (rho0 - rho * np.cos(theta)) / 1000.0
    return x_km, y_km


def compute_coast_distance_km(x_km: np.ndarray, y_km: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance (km in Albers) from each point to CONUS coast polylines."""
    segs_a = []
    segs_b = []
    for poly in (_PACIFIC_COAST, _GULF_ATLANTIC_COAST):
        p_lat = np.array([pt[0] for pt in poly], dtype=np.float64)
        p_lon = np.array([pt[1] for pt in poly], dtype=np.float64)
        px, py = project_albers_conus(p_lat, p_lon)
        pts = np.column_stack([px, py])
        segs_a.append(pts[:-1])
        segs_b.append(pts[1:])

    a = np.vstack(segs_a)  # (S, 2)
    b = np.vstack(segs_b)  # (S, 2)
    ab = b - a             # (S, 2)
    ab2 = np.sum(ab * ab, axis=1)  # (S,)

    p = np.column_stack([x_km, y_km])[:, None, :]  # (N, 1, 2)
    t = np.sum((p - a[None, :, :]) * ab[None, :, :], axis=2) / np.maximum(ab2[None, :], 1e-12)
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d2 = np.sum((p - proj) ** 2, axis=2)
    return np.sqrt(np.min(d2, axis=1))


def compute_relief_150km(
    x_km: np.ndarray,
    y_km: np.ndarray,
    elev_m: np.ndarray,
    ref_x_km: np.ndarray | None = None,
    ref_y_km: np.ndarray | None = None,
    ref_elev_m: np.ndarray | None = None,
    radius_km: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute station elevation minus 150 km neighborhood mean (relief_150km_m) and local std."""
    if ref_x_km is None:
        ref_x_km, ref_y_km, ref_elev_m = x_km, y_km, elev_m

    pts = np.column_stack([x_km, y_km])
    ref = np.column_stack([ref_x_km, ref_y_km])
    # Pairwise distance matrix (N <= 1500 so < 15 MB)
    dx = pts[:, 0:1] - ref[:, 0:1].T
    dy = pts[:, 1:2] - ref[:, 1:2].T
    dist = np.hypot(dx, dy)

    relief = np.empty(len(pts), dtype=np.float64)
    elev_std = np.empty(len(pts), dtype=np.float64)
    for i in range(len(pts)):
        mask = (dist[i] <= radius_km) & np.isfinite(ref_elev_m)
        if np.sum(mask) < 2:
            # Fallback to 5 nearest neighbors
            order = np.argsort(dist[i])
            valid_order = [j for j in order if np.isfinite(ref_elev_m[j])][:5]
            nbr_elev = ref_elev_m[valid_order]
        else:
            nbr_elev = ref_elev_m[mask]
        relief[i] = elev_m[i] - float(np.mean(nbr_elev))
        elev_std[i] = float(np.std(nbr_elev, ddof=0))
    return relief, elev_std


def assign_conus_region(state: str, lat: float, lon: float) -> str:
    """Assign each CONUS station to one of 7 physiographic drought regimes."""
    st = str(state).strip().upper()
    if st in ("WA", "OR"):
        return "Pacific/Cascades" if lon < -120.0 else "Rockies/Intermountain"
    if st == "CA":
        if lat < 35.8 and lon > -118.2:
            return "Southwest Arid"
        return "Pacific/Cascades"
    if st in ("AZ", "NM"):
        return "Southwest Arid"
    if st == "NV":
        return "Southwest Arid" if lat < 37.5 else "Rockies/Intermountain"
    if st in ("ID", "UT", "WY"):
        return "Rockies/Intermountain"
    if st == "MT":
        return "Rockies/Intermountain" if lon < -109.5 else "Northern Plains"
    if st == "CO":
        return "Rockies/Intermountain" if lon < -105.0 else "Northern Plains"
    if st in ("ND", "SD", "NE", "KS"):
        return "Northern Plains"
    if st in ("TX", "OK"):
        if st == "TX" and lon < -103.5:
            return "Southwest Arid"
        return "Southern Plains/TX"
    if st in ("MN", "IA", "MO", "WI", "IL", "MI", "IN", "OH"):
        return "Midwest"
    return "East/Southeast"


def fit_spatial_blocks_and_folds(
    stations_df: pd.DataFrame, n_blocks: int = 20, n_folds: int = 5, seed: int = 42
) -> tuple[pd.DataFrame, KMeans, dict[int, int]]:
    """Compute spatial_block (KMeans=20), cv_fold_rand, and cv_fold_block on reference stations."""
    df = stations_df.copy()
    coords = df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    km = KMeans(n_clusters=n_blocks, random_state=seed, n_init=20)
    df["spatial_block"] = km.fit_predict(coords).astype(np.int32)

    # Reproducible 5-fold random split
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rand_fold = np.zeros(len(df), dtype=np.int32)
    for fold_idx, (_, test_idx) in enumerate(kf.split(coords)):
        rand_fold[test_idx] = fold_idx
    df["cv_fold_rand"] = rand_fold

    # Balanced 5-fold spatial-block split: sort blocks by size desc, greedy balance across 5 folds
    block_counts = df["spatial_block"].value_counts().to_dict()
    sorted_blocks = sorted(block_counts.keys(), key=lambda b: (-block_counts[b], b))
    fold_totals = [0] * n_folds
    block_to_fold: dict[int, int] = {}
    for b in sorted_blocks:
        f = min(range(n_folds), key=lambda k: fold_totals[k])
        block_to_fold[int(b)] = int(f)
        fold_totals[f] += block_counts[b]
    df["cv_fold_block"] = df["spatial_block"].map(block_to_fold).astype(np.int32)
    return df, km, block_to_fold


def enrich_station_features(
    stations_df: pd.DataFrame,
    indices_df: pd.DataFrame,
    ref_stations_df: pd.DataFrame | None = None,
    kmeans_model: KMeans | None = None,
    block_to_fold: dict[int, int] | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, KMeans | None, dict[int, int] | None]:
    """Compute all spatial/topographic/climatic features and CV splits for a station table."""
    df = stations_df.copy()
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    elev = df["elev_m"].to_numpy(dtype=np.float64)

    x_km, y_km = project_albers_conus(lat, lon)
    df["x_km"] = x_km
    df["y_km"] = y_km
    df["coast_dist_km"] = compute_coast_distance_km(x_km, y_km)

    if ref_stations_df is not None:
        rx = ref_stations_df["x_km"].to_numpy(dtype=np.float64)
        ry = ref_stations_df["y_km"].to_numpy(dtype=np.float64)
        re = ref_stations_df["elev_m"].to_numpy(dtype=np.float64)
        relief, elev_std = compute_relief_150km(x_km, y_km, elev, rx, ry, re)
    else:
        relief, elev_std = compute_relief_150km(x_km, y_km, elev)
    df["relief_150km_m"] = relief
    df["elev_std_150km_m"] = elev_std

    # Long-term aridity index P / PET
    valid_wb = indices_df.dropna(subset=["prcp_mm", "pet_mm"])
    wb_agg = valid_wb.groupby("station_id", as_index=False).agg(
        p_mean=("prcp_mm", "mean"),
        pet_mean=("pet_mm", "mean"),
    )
    wb_agg["aridity_idx"] = wb_agg["p_mean"] / np.maximum(wb_agg["pet_mean"], 1.0)
    df = df.merge(wb_agg[["station_id", "aridity_idx"]], on="station_id", how="left")

    df["region"] = [
        assign_conus_region(st, la, lo)
        for st, la, lo in zip(df["state"], df["lat"], df["lon"])
    ]

    if kmeans_model is None or block_to_fold is None:
        df, kmeans_model, block_to_fold = fit_spatial_blocks_and_folds(df, seed=seed)
    else:
        coords = df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
        df["spatial_block"] = kmeans_model.predict(coords).astype(np.int32)
        df["cv_fold_block"] = df["spatial_block"].map(block_to_fold).astype(np.int32)
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        rand_fold = np.zeros(len(df), dtype=np.int32)
        for fold_idx, (_, test_idx) in enumerate(kf.split(coords)):
            rand_fold[test_idx] = fold_idx
        df["cv_fold_rand"] = rand_fold

    return df, kmeans_model, block_to_fold
