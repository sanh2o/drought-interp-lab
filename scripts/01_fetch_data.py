#!/usr/bin/env python3
"""Fetch and cache NOAA USHCN v2.5 and USCRN monthly (+ daily soil moisture) datasets.

Parses official NOAA readme/headers metadata first to assert exact column positions,
missing-value sentinels, and unit conversions. Filters CONUS stations and caches
clean raw Parquet intermediates in main/data/raw/.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import re
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from drought_interp.features import CONUS_REGIONS, assign_conus_region

RAW_DIR = BASE_DIR / "data" / "raw"
COOP_DIR = RAW_DIR / "coop_gsom"

USHCN_BASE = "https://www.ncei.noaa.gov/pub/data/ushcn/v2.5/"
USCRN_MONTHLY_BASE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/monthly01/"
USCRN_DAILY_BASE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/"
USCRN_STATIONS_URL = "https://www.ncei.noaa.gov/pub/data/uscrn/products/stations.tsv"
GHCND_STATIONS_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt"
GHCND_INVENTORY_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt"
GSOM_BASE = "https://www.ncei.noaa.gov/data/global-summary-of-the-month/access/"

USHCN_ELEMENTS = ("prcp", "tavg", "tmax", "tmin")


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download URL to dest if not already cached and non-empty."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest.name} ...")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    print(f"  saved {dest.stat().st_size / 1e6:.2f} MB")
    return dest


def parse_and_assert_ushcn_readme(readme_path: Path) -> dict:
    """Parse USHCN v2.5 readme.txt and assert exact fixed-width format & units."""
    text = readme_path.read_text(encoding="utf-8", errors="replace")

    # Assert station list columns from readme.txt
    assert re.search(r"COUNTRY CODE\s+1-2", text), "Missing COUNTRY CODE 1-2 in readme"
    assert re.search(r"LATITUDE\s+13-20", text), "Missing LATITUDE 13-20 in readme"
    assert re.search(r"LONGITUDE\s+22-30", text), "Missing LONGITUDE 22-30 in readme"
    assert re.search(r"ELEVATION\s+33-37", text), "Missing ELEVATION 33-37 in readme"
    assert re.search(r"STATE\s+39-40", text), "Missing STATE 39-40 in readme"
    assert re.search(r"NAME\s+42-71", text), "Missing NAME 42-71 in readme"

    # Assert monthly data format columns from readme.txt
    assert re.search(r"ID\s+1-11", text), "Missing ID 1-11 in readme"
    assert re.search(r"YEAR\s+13-16", text), "Missing YEAR 13-16 in readme"
    assert re.search(r"VALUE1\s+17-22", text), "Missing VALUE1 17-22 in readme"
    assert re.search(r"VALUE12\s+116-121", text), "Missing VALUE12 116-121 in readme"

    # Assert units and missing sentinel from readme.txt
    assert "MISSING=-9999" in text, "Missing sentinel -9999 not found in readme"
    assert "hundredths of a degree Celsius" in text, "Temp unit not found in readme"
    assert "tenths of millimeters" in text, "Precip unit not found in readme"

    return {
        "missing": -9999,
        "temp_scale": 100.0,
        "prcp_scale": 10.0,
        "year_slice": (12, 16),
        "id_slice": (0, 11),
        "month_value_slices": [(16 + 9 * m, 22 + 9 * m) for m in range(12)],
    }


def parse_ushcn_stations(stations_path: Path) -> pd.DataFrame:
    """Parse ushcn-v2.5-stations.txt using exact readme.txt column slices."""
    rows = []
    with open(stations_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if len(line) < 71:
                continue
            sid = line[0:11].strip()
            lat = float(line[12:20].strip())
            lon = float(line[21:30].strip())
            elev_m = float(line[32:37].strip())
            state = line[38:40].strip()
            name = line[41:71].strip()
            if elev_m <= -999.0:
                elev_m = np.nan
            rows.append(
                {
                    "station_id": sid,
                    "name": name,
                    "state": state,
                    "lat": lat,
                    "lon": lon,
                    "elev_m": elev_m,
                }
            )
    df = pd.DataFrame(rows)
    # Filter strictly CONUS
    df = df[
        ~df["state"].isin(["AK", "HI", "PR", "VI"])
        & df["lat"].between(24.0, 50.5)
        & df["lon"].between(-125.5, -66.5)
    ].copy()
    return df.reset_index(drop=True)


def parse_ushcn_tarball(
    tar_path: Path, element: str, spec: dict, valid_stations: set[str]
) -> pd.DataFrame:
    """Extract and parse a USHCN FLs.52j tarball into long (station_id, year, month, val)."""
    scale = spec["prcp_scale"] if element == "prcp" else spec["temp_scale"]
    missing = spec["missing"]
    slices = spec["month_value_slices"]

    records_sid = []
    records_yr = []
    records_vals = []

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or f".{element}" not in member.name:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw_text = fobj.read().decode("ascii", errors="replace")
            for line in raw_text.splitlines():
                if len(line) < 121:
                    continue
                sid = line[0:11].strip()
                if sid not in valid_stations:
                    continue
                yr = int(line[12:16])
                if yr < 1925 or yr > 2026:
                    # Keep 1925 too so 12-mo rolling indices starting Jan 1926 have warmup,
                    # and 2026 if present, then filter cleanly later.
                    continue
                vals = [int(line[s:e]) for s, e in slices]
                records_sid.append(sid)
                records_yr.append(yr)
                records_vals.append(vals)

    arr = np.array(records_vals, dtype=np.float64)
    arr[arr == missing] = np.nan
    arr = arr / scale

    n = len(records_sid)
    df = pd.DataFrame(
        {
            "station_id": np.repeat(records_sid, 12),
            "year": np.repeat(np.array(records_yr, dtype=np.int16), 12),
            "month": np.tile(np.arange(1, 13, dtype=np.int8), n),
            element: arr.ravel(),
        }
    )
    return df


def fetch_ushcn() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch, validate, parse, and filter USHCN v2.5 CONUS stations and monthly data."""
    readme_path = download_file(USHCN_BASE + "readme.txt", RAW_DIR / "ushcn_readme.txt")
    spec = parse_and_assert_ushcn_readme(readme_path)
    print("USHCN readme.txt assertions passed:", spec["prcp_scale"], spec["temp_scale"])

    stations_path = download_file(
        USHCN_BASE + "ushcn-v2.5-stations.txt", RAW_DIR / "ushcn-v2.5-stations.txt"
    )
    st_df = parse_ushcn_stations(stations_path)
    valid_sids = set(st_df["station_id"])
    print(f"USHCN CONUS stations in station list: {len(st_df)}")

    merged = None
    for elem in USHCN_ELEMENTS:
        fname = f"ushcn.{elem}.latest.FLs.52j.tar.gz"
        tpath = download_file(USHCN_BASE + fname, RAW_DIR / fname)
        df_e = parse_ushcn_tarball(tpath, elem, spec, valid_sids)
        print(f"  parsed USHCN {elem}: {len(df_e):,} station-months, non-null={df_e[elem].notna().sum():,}")
        if merged is None:
            merged = df_e
        else:
            merged = merged.merge(df_e, on=["station_id", "year", "month"], how="outer")

    # Rename to contract column names
    merged = merged.rename(
        columns={
            "prcp": "prcp_mm",
            "tavg": "tavg_c",
            "tmax": "tmax_c",
            "tmin": "tmin_c",
        }
    )

    # Filter stations with >= 85% valid months in 1926-2025 (1200 months)
    # Require prcp_mm, tmax_c, tmin_c all valid for a month to count as fully valid
    in_period = merged[(merged["year"] >= 1926) & (merged["year"] <= 2025)].copy()
    in_period["valid_all"] = (
        in_period["prcp_mm"].notna()
        & in_period["tmax_c"].notna()
        & in_period["tmin_c"].notna()
    )
    counts = in_period.groupby("station_id")["valid_all"].sum()
    min_valid = int(np.ceil(0.85 * 1200))
    keep_sids = set(counts[counts >= min_valid].index)

    st_df = st_df[st_df["station_id"].isin(keep_sids) & st_df["elev_m"].notna()].copy()
    keep_sids = set(st_df["station_id"])
    merged = merged[merged["station_id"].isin(keep_sids)].copy()

    # Sanity check units on CONUS USHCN
    sub = merged[(merged["year"] >= 1926) & (merged["year"] <= 2025)]
    print(
        f"USHCN kept {len(st_df)} CONUS stations (>=85% valid 1926-2025); "
        f"prcp_mm median={sub['prcp_mm'].median():.1f}, max={sub['prcp_mm'].max():.1f}; "
        f"tmax_c mean={sub['tmax_c'].mean():.2f}, tmin_c mean={sub['tmin_c'].mean():.2f}"
    )
    assert 10.0 < sub["tmax_c"].mean() < 25.0, "Unexpected tmax_c mean"
    assert 0.0 < sub["tmin_c"].mean() < 15.0, "Unexpected tmin_c mean"
    assert 40.0 < sub["prcp_mm"].mean() < 130.0, "Unexpected prcp_mm mean"

    return st_df.reset_index(drop=True), merged.sort_values(["station_id", "year", "month"]).reset_index(drop=True)


def find_latest_zip(index_url: str, pattern: str) -> str:
    """Find latest snapshot zip filename from NOAA directory listing."""
    r = requests.get(index_url, timeout=60)
    r.raise_for_status()
    matches = sorted(set(re.findall(pattern, r.text)))
    if not matches:
        raise RuntimeError(f"No snapshot matching {pattern} at {index_url}")
    return matches[-1]


def parse_uscrn_headers(headers_path: Path) -> list[str]:
    """Parse USCRN headers.txt line 2 to extract exact space-delimited column names."""
    lines = headers_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise RuntimeError(f"Unexpected headers.txt format in {headers_path}")
    cols = lines[1].strip().split()
    return cols


def fetch_uscrn() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch and parse USCRN stations, monthly climate, and daily->monthly soil moisture."""
    stations_tsv = download_file(USCRN_STATIONS_URL, RAW_DIR / "uscrn_stations.tsv")
    m_headers_path = download_file(
        USCRN_MONTHLY_BASE + "headers.txt", RAW_DIR / "uscrn_monthly_headers.txt"
    )
    d_headers_path = download_file(
        USCRN_DAILY_BASE + "headers.txt", RAW_DIR / "uscrn_daily_headers.txt"
    )

    m_cols = parse_uscrn_headers(m_headers_path)
    d_cols = parse_uscrn_headers(d_headers_path)
    for req in ["WBANNO", "LST_YRMO", "PRECISE_LONGITUDE", "PRECISE_LATITUDE", "P_MONTHLY_CALC", "T_MONTHLY_AVG", "T_MONTHLY_MAX", "T_MONTHLY_MIN"]:
        assert req in m_cols, f"Missing {req} in USCRN monthly headers"
    for req in ["WBANNO", "LST_DATE", "SOIL_MOISTURE_5_DAILY", "SOIL_MOISTURE_20_DAILY", "SOIL_MOISTURE_50_DAILY"]:
        assert req in d_cols, f"Missing {req} in USCRN daily headers"

    # Load station metadata (note: ELEVATION in stations.tsv is in FEET -> convert to meters!)
    st_raw = pd.read_csv(stations_tsv, sep="\t", dtype=str)
    st_raw = st_raw[
        (st_raw["COUNTRY"] == "US")
        & (~st_raw["STATE"].isin(["AK", "HI"]))
    ].copy()
    st_raw["lat_meta"] = pd.to_numeric(st_raw["LATITUDE"], errors="coerce")
    st_raw["lon_meta"] = pd.to_numeric(st_raw["LONGITUDE"], errors="coerce")
    st_raw["elev_ft"] = pd.to_numeric(st_raw["ELEVATION"], errors="coerce")
    st_raw["elev_m"] = st_raw["elev_ft"] * 0.3048
    st_raw["WBAN_clean"] = st_raw["WBAN"].astype(str).str.strip().str.zfill(5)
    st_raw["station_key"] = (
        st_raw["STATE"].str.strip()
        + "_"
        + st_raw["LOCATION"].str.strip().str.replace(" ", "_", regex=False)
        + "_"
        + st_raw["VECTOR"].str.strip().str.replace(" ", "_", regex=False)
    )

    # Download monthly & daily snapshot zips (much faster & atomic than 3000+ HTTP requests)
    m_zip_name = find_latest_zip(USCRN_MONTHLY_BASE + "snapshots/", r"CRNM0102-\d+\.zip")
    m_zip_path = download_file(USCRN_MONTHLY_BASE + "snapshots/" + m_zip_name, RAW_DIR / "uscrn_monthly.zip")

    d_zip_name = find_latest_zip(USCRN_DAILY_BASE + "snapshots/", r"CRND0103-\d+\.zip")
    d_zip_path = download_file(USCRN_DAILY_BASE + "snapshots/" + d_zip_name, RAW_DIR / "uscrn_daily.zip")

    # Parse monthly zip (skip AK, HI, and non-US ON/SA)
    idx_m = {c: m_cols.index(c) for c in ["WBANNO", "LST_YRMO", "PRECISE_LONGITUDE", "PRECISE_LATITUDE", "T_MONTHLY_MAX", "T_MONTHLY_MIN", "T_MONTHLY_AVG", "P_MONTHLY_CALC"]}
    m_rows = []
    with zipfile.ZipFile(m_zip_path, "r") as zf:
        for name in zf.namelist():
            base = Path(name).name
            if not base.startswith("CRNM0102-") or not base.endswith(".txt"):
                continue
            st_part = base.replace("CRNM0102-", "").replace(".txt", "")
            state_code = st_part.split("_")[0]
            if state_code in ("AK", "HI", "ON", "SA"):
                continue
            with zf.open(name) as f:
                text = f.read().decode("ascii", errors="replace")
            for line in text.splitlines():
                parts = line.split()
                if len(parts) < len(m_cols):
                    continue
                wb = parts[idx_m["WBANNO"]].zfill(5)
                yrmo = parts[idx_m["LST_YRMO"]]
                m_rows.append(
                    (
                        st_part,
                        wb,
                        int(yrmo[:4]),
                        int(yrmo[4:6]),
                        float(parts[idx_m["PRECISE_LATITUDE"]]),
                        float(parts[idx_m["PRECISE_LONGITUDE"]]),
                        float(parts[idx_m["P_MONTHLY_CALC"]]),
                        float(parts[idx_m["T_MONTHLY_AVG"]]),
                        float(parts[idx_m["T_MONTHLY_MAX"]]),
                        float(parts[idx_m["T_MONTHLY_MIN"]]),
                    )
                )

    m_df = pd.DataFrame(
        m_rows,
        columns=["st_part", "wban", "year", "month", "lat", "lon", "prcp_mm", "tavg_c", "tmax_c", "tmin_c"],
    )
    for col in ["prcp_mm", "tavg_c", "tmax_c", "tmin_c"]:
        m_df.loc[m_df[col] <= -999.0, col] = np.nan

    # Parse daily zip for soil moisture at 5, 20, 50 cm and aggregate to monthly means
    idx_d = {c: d_cols.index(c) for c in ["WBANNO", "LST_DATE", "SOIL_MOISTURE_5_DAILY", "SOIL_MOISTURE_20_DAILY", "SOIL_MOISTURE_50_DAILY"]}
    d_chunks = []
    with zipfile.ZipFile(d_zip_path, "r") as zf:
        for name in zf.namelist():
            base = Path(name).name
            if not base.startswith("CRND0103-") or not base.endswith(".txt"):
                continue
            # Format: CRND0103-YYYY-ST_Location.txt
            m = re.match(r"CRND0103-\d{4}-(.+)\.txt$", base)
            if not m:
                continue
            st_part = m.group(1)
            state_code = st_part.split("_")[0]
            if state_code in ("AK", "HI", "ON", "SA"):
                continue
            with zf.open(name) as f:
                df_tmp = pd.read_csv(
                    io.BytesIO(f.read()),
                    sep=r"\s+",
                    header=None,
                    usecols=[idx_d["LST_DATE"], idx_d["SOIL_MOISTURE_5_DAILY"], idx_d["SOIL_MOISTURE_20_DAILY"], idx_d["SOIL_MOISTURE_50_DAILY"]],
                    names=["lst_date", "sm5", "sm20", "sm50"],
                    dtype={"lst_date": str, "sm5": float, "sm20": float, "sm50": float},
                )
            if df_tmp.empty:
                continue
            df_tmp["st_part"] = st_part
            d_chunks.append(df_tmp)

    d_df = pd.concat(d_chunks, ignore_index=True)
    for col in ["sm5", "sm20", "sm50"]:
        d_df.loc[d_df[col] < 0, col] = np.nan
    d_df["year"] = d_df["lst_date"].str.slice(0, 4).astype(np.int16)
    d_df["month"] = d_df["lst_date"].str.slice(4, 6).astype(np.int8)

    # Require >= 15 valid days in month for soil moisture monthly mean
    def agg_sm(s: pd.Series) -> float:
        valid = s.dropna()
        return float(valid.mean()) if len(valid) >= 15 else np.nan

    sm_monthly = (
        d_df.groupby(["st_part", "year", "month"], as_index=False)
        .agg(
            sm5_vwc=("sm5", agg_sm),
            sm20_vwc=("sm20", agg_sm),
            sm50_vwc=("sm50", agg_sm),
        )
    )

    m_df = m_df.merge(sm_monthly, on=["st_part", "year", "month"], how="left")

    # Build clean USCRN station metadata matching st_part and WBAN
    meta_by_key = st_raw.drop_duplicates("station_key").set_index("station_key")
    meta_by_wban = st_raw[st_raw["WBAN_clean"] != "000UN"].drop_duplicates("WBAN_clean").set_index("WBAN_clean")

    st_obs = (
        m_df.groupby("st_part", as_index=False)
        .agg(
            wban=("wban", "first"),
            lat=("lat", "median"),
            lon=("lon", "median"),
            n_months=("year", "count"),
            n_valid_clim=("prcp_mm", lambda s: s.notna().sum()),
            n_sm=("sm5_vwc", lambda s: s.notna().sum()),
        )
    )

    # Filter strictly CONUS coordinates and drop stations with < 36 valid months
    st_obs = st_obs[
        st_obs["lat"].between(24.0, 50.5)
        & st_obs["lon"].between(-125.5, -66.5)
        & (st_obs["n_valid_clim"] >= 36)
    ].copy()

    names = []
    states = []
    elevs = []
    for _, row in st_obs.iterrows():
        key = row["st_part"]
        wb = row["wban"]
        rec = None
        if key in meta_by_key.index:
            rec = meta_by_key.loc[key]
        elif wb in meta_by_wban.index:
            rec = meta_by_wban.loc[wb]
        state = key.split("_")[0]
        if rec is not None:
            loc = str(rec["LOCATION"]).strip()
            vec = str(rec["VECTOR"]).strip()
            nm = f"{loc} {vec}".strip()
            ev = float(rec["elev_m"]) if pd.notna(rec["elev_m"]) else np.nan
        else:
            nm = key.split("_", 1)[1].replace("_", " ")
            ev = np.nan
        states.append(state)
        names.append(nm)
        elevs.append(ev)

    st_obs["state"] = states
    st_obs["name"] = names
    st_obs["elev_m"] = elevs
    st_obs["station_id"] = "USCRN_" + st_obs["st_part"]
    st_obs["has_soil_moisture"] = st_obs["n_sm"] >= 24

    # Fill any rare missing elevation from nearest neighbor station in CONUS
    if st_obs["elev_m"].isna().any():
        valid_ev = st_obs.dropna(subset=["elev_m"])
        for idx in st_obs[st_obs["elev_m"].isna()].index:
            d2 = (valid_ev["lat"] - st_obs.loc[idx, "lat"]) ** 2 + (valid_ev["lon"] - st_obs.loc[idx, "lon"]) ** 2
            st_obs.loc[idx, "elev_m"] = valid_ev.loc[d2.idxmin(), "elev_m"]

    m_df["station_id"] = "USCRN_" + m_df["st_part"]
    m_df = m_df[m_df["station_id"].isin(set(st_obs["station_id"]))].copy()

    st_out = st_obs[["station_id", "name", "state", "lat", "lon", "elev_m", "has_soil_moisture"]].reset_index(drop=True)
    m_out = m_df[["station_id", "year", "month", "prcp_mm", "tavg_c", "tmax_c", "tmin_c", "sm5_vwc", "sm20_vwc", "sm50_vwc"]].sort_values(["station_id", "year", "month"]).reset_index(drop=True)

    print(
        f"USCRN CONUS stations: {len(st_out)} (has_soil_moisture={st_out['has_soil_moisture'].sum()}); "
        f"monthly rows={len(m_out):,}, years={m_out['year'].min()}-{m_out['year'].max()}"
    )
    return st_out, m_out


def _fetch_one_gsom(sid: str) -> tuple[str, Path | None, str | None]:
    """Download one GSOM station CSV into cache; returns (sid, path, error)."""
    dest = COOP_DIR / f"{sid}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return sid, dest, None
    url = f"{GSOM_BASE}{sid}.csv"
    try:
        r = requests.get(url, timeout=45)
        if r.status_code == 200 and len(r.text) > 200 and '"STATION"' in r.text[:200]:
            dest.write_bytes(r.content)
            return sid, dest, None
        return sid, None, f"HTTP {r.status_code}"
    except Exception as exc:
        return sid, None, str(exc)


def fetch_coop(ushcn_stations_path: Path, target_n: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch ~500 regionally stratified non-USHCN CONUS NWS COOP (USC00*) stations via GSOM."""
    COOP_DIR.mkdir(parents=True, exist_ok=True)
    st_path = download_file(GHCND_STATIONS_URL, RAW_DIR / "ghcnd-stations.txt")
    inv_path = download_file(GHCND_INVENTORY_URL, RAW_DIR / "ghcnd-inventory.txt")

    # Build strict exclusion set of all 6-digit COOP suffixes in USHCN (primary + components)
    ushcn_suffixes: set[str] = set()
    with open(ushcn_stations_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if len(line) >= 92:
                for s, e in [(5, 11), (72, 78), (79, 85), (86, 92)]:
                    code = line[s:e].strip()
                    if code and code != "------":
                        ushcn_suffixes.add(code)

    st_rows = []
    with open(st_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("USC00") or len(line) < 71:
                continue
            sid = line[0:11].strip()
            if sid[5:11] in ushcn_suffixes:
                continue
            lat = float(line[12:20])
            lon = float(line[21:30])
            elev = float(line[31:37])
            state = line[38:40].strip()
            name = line[41:71].strip()
            if state in ("AK", "HI", "PR", "VI", "") or elev <= -999.0:
                continue
            if not (24.0 <= lat <= 50.5 and -125.5 <= lon <= -66.5):
                continue
            region = assign_conus_region(state, lat, lon)
            st_rows.append((sid, name, state, lat, lon, elev, region))

    cand_st = pd.DataFrame(st_rows, columns=["station_id", "name", "state", "lat", "lon", "elev_m", "region"])
    valid_sids = set(cand_st["station_id"])

    inv: dict[str, dict[str, tuple[int, int]]] = {}
    with open(inv_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("USC00"):
                continue
            sid = line[0:11].strip()
            if sid not in valid_sids:
                continue
            elem = line[31:35].strip()
            if elem not in ("PRCP", "TMAX", "TMIN"):
                continue
            y1 = int(line[36:40])
            y2 = int(line[41:45])
            inv.setdefault(sid, {})[elem] = (y1, y2)

    span_rows = []
    for sid, d in inv.items():
        if all(e in d for e in ("PRCP", "TMAX", "TMIN")):
            s_yr = max(d["PRCP"][0], d["TMAX"][0], d["TMIN"][0])
            e_yr = min(d["PRCP"][1], d["TMAX"][1], d["TMIN"][1])
            if s_yr <= 1971 and e_yr >= 2024 and (e_yr - s_yr + 1) >= 50:
                span_rows.append((sid, s_yr, e_yr, e_yr - s_yr + 1))

    span_df = pd.DataFrame(span_rows, columns=["station_id", "start_yr", "end_yr", "span_yrs"])
    cand_df = cand_st.merge(span_df, on="station_id", how="inner")

    # Regionally stratified selection: target ~780 candidates (to yield 500 after completeness QC)
    rng = np.random.default_rng(42)
    fetch_target = 780
    reg_counts = cand_df["region"].value_counts()
    # Proportional with floor >= 75 per region so smaller arid/Pacific regions are well-sampled
    alloc = {}
    for reg in CONUS_REGIONS:
        avail = int(reg_counts.get(reg, 0))
        alloc[reg] = min(avail, max(75, int(round(fetch_target * avail / len(cand_df)))))
    # Adjust total to ~580
    selected_parts = []
    for reg, k in alloc.items():
        sub = cand_df[cand_df["region"] == reg].sort_values(["span_yrs", "end_yr"], ascending=[False, False])
        # Deterministic stratified sample weighted toward longest-span stations
        top_pool = sub.head(min(len(sub), int(k * 1.8)))
        chosen_idx = rng.choice(top_pool.index.to_numpy(), size=min(k, len(top_pool)), replace=False)
        selected_parts.append(cand_df.loc[chosen_idx])
    sel_df = pd.concat(selected_parts, ignore_index=True)
    print(f"Fetching {len(sel_df)} regionally stratified non-USHCN COOP GSOM CSVs across 7 regions...")

    sids_to_fetch = sel_df["station_id"].tolist()
    ok_files: dict[str, Path] = {}
    errors: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch_one_gsom, sid) for sid in sids_to_fetch]
        for fut in as_completed(futs):
            sid, path, err = fut.result()
            if path is not None:
                ok_files[sid] = path
            else:
                errors.append((sid, err or "unknown"))

    fail_rate = len(errors) / max(len(sids_to_fetch), 1)
    print(f"  COOP GSOM fetched: {len(ok_files)}/{len(sids_to_fetch)} OK (fail_rate={fail_rate:.1%})")
    if fail_rate > 0.10:
        raise RuntimeError(f"COOP GSOM failure rate {fail_rate:.1%} > 10%: sample={errors[:5]}")

    # Parse cached CSVs
    frames = []
    for sid, path in ok_files.items():
        try:
            df_c = pd.read_csv(
                path,
                usecols=lambda c: c in {"STATION", "DATE", "PRCP", "TAVG", "TMAX", "TMIN"},
                dtype={"STATION": str, "DATE": str},
            )
        except Exception:
            continue
        if df_c.empty or not {"DATE", "PRCP", "TMAX", "TMIN"}.issubset(df_c.columns):
            continue
        df_c["station_id"] = sid
        df_c["year"] = df_c["DATE"].str.slice(0, 4).astype(np.int16)
        df_c["month"] = df_c["DATE"].str.slice(5, 7).astype(np.int8)
        df_c = df_c[(df_c["year"] >= 1950) & (df_c["year"] <= 2025)].copy()
        for col_src, col_dst in [("PRCP", "prcp_mm"), ("TAVG", "tavg_c"), ("TMAX", "tmax_c"), ("TMIN", "tmin_c")]:
            if col_src in df_c.columns:
                df_c[col_dst] = pd.to_numeric(df_c[col_src], errors="coerce")
            else:
                df_c[col_dst] = np.nan
        frames.append(df_c[["station_id", "year", "month", "prcp_mm", "tavg_c", "tmax_c", "tmin_c"]])

    coop_df = pd.concat(frames, ignore_index=True)
    # Require >= 80% valid months in 1971-2025 (660 months) and keep up to target_n=500 regionally balanced
    in_71_25 = coop_df[(coop_df["year"] >= 1971) & (coop_df["year"] <= 2025)].copy()
    in_71_25["valid_all"] = (
        in_71_25["prcp_mm"].notna() & in_71_25["tmax_c"].notna() & in_71_25["tmin_c"].notna()
    )
    counts = in_71_25.groupby("station_id")["valid_all"].sum()
    good_sids = set(counts[counts >= int(0.80 * 660)].index)

    sel_good = sel_df[sel_df["station_id"].isin(good_sids)].copy()
    sel_good["valid_months"] = sel_good["station_id"].map(counts)
    # Trim proportionally to ~500 if > 500
    if len(sel_good) > target_n:
        keep_parts = []
        for reg in CONUS_REGIONS:
            sub = sel_good[sel_good["region"] == reg].sort_values("valid_months", ascending=False)
            k_reg = max(1, int(round(target_n * len(sub) / len(sel_good))))
            keep_parts.append(sub.head(k_reg))
        sel_good = pd.concat(keep_parts, ignore_index=True)
        # Fine-tune exact 500
        if len(sel_good) > target_n:
            sel_good = sel_good.sort_values("valid_months", ascending=False).head(target_n)

    keep_ids = set(sel_good["station_id"])
    # Assert zero overlap in 6-digit COOP suffix with USHCN
    coop_suffixes = set(sel_good["station_id"].str.slice(5, 11))
    assert len(coop_suffixes & ushcn_suffixes) == 0, "COOP suffix overlap with USHCN detected!"

    st_out = sel_good[["station_id", "name", "state", "lat", "lon", "elev_m"]].sort_values("station_id").reset_index(drop=True)
    df_out = coop_df[coop_df["station_id"].isin(keep_ids)].sort_values(["station_id", "year", "month"]).reset_index(drop=True)
    print(
        f"COOP kept {len(st_out)} independent CONUS stations (0 suffix overlap with USHCN); "
        f"rows={len(df_out):,}, prcp_mm median={df_out['prcp_mm'].median():.1f}, "
        f"tmax_c mean={df_out['tmax_c'].mean():.2f}"
    )
    return st_out, df_out


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ushcn_st, ushcn_df = fetch_ushcn()
    ushcn_st.to_parquet(RAW_DIR / "ushcn_stations_raw.parquet", index=False)
    ushcn_df.to_parquet(RAW_DIR / "ushcn_clean.parquet", index=False)

    uscrn_st, uscrn_df = fetch_uscrn()
    uscrn_st.to_parquet(RAW_DIR / "uscrn_stations_raw.parquet", index=False)
    uscrn_df.to_parquet(RAW_DIR / "uscrn_clean.parquet", index=False)

    coop_st, coop_df = fetch_coop(RAW_DIR / "ushcn-v2.5-stations.txt", target_n=500)
    coop_st.to_parquet(RAW_DIR / "coop_stations_raw.parquet", index=False)
    coop_df.to_parquet(RAW_DIR / "coop_clean.parquet", index=False)
    print("Saved all raw cached Parquet tables in", RAW_DIR)


if __name__ == "__main__":
    main()
