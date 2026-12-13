"""Vectorized, physically consistent drought index calculators.

Implements 7 drought indices on monthly station series (plus baseline variants):
  1. SPI-3, SPI-12: Standardized Precipitation Index (2-param Gamma per calendar
     month with exact zero-precip mass H(x) = q + (1 - q) * G(x)).
  2. SPEI-3, SPEI-12: Standardized Precipitation-Evapotranspiration Index using
     Hargreaves-Samani PET (Ra(lat, month)) and 3-parameter Log-Logistic / GLO
     fit via exact unbiased L-moments (PWMs) per calendar month.
  3. EDDI-3: Evaporative Demand Drought Index (Hobbins et al. 2016) via
     non-parametric Tukey plotting position on 3-month cumulative PET.
     CONVENTION: Authentic Hobbins et al. (2016) sign: POSITIVE = DRY
     (high evaporative demand), NEGATIVE = WET (low evaporative demand).
  4. scPDSI: Self-Calibrating Palmer Drought Severity Index (Wells et al. 2004)
     using a two-layer 152.4 mm bucket (25.4 mm top + 127.0 mm bottom), CAFEC
     precipitation, local dry/wet duration factors, and 2nd/98th-percentile
     K-scaling so extreme dry/wet regimes anchor near -4 / +4.
  5. SSMI-3: Standardized Soil Moisture Index via Thornthwaite-Mather monthly
     soil moisture bucket driven by P and Hargreaves PET, 3-month rolling mean,
     and Tukey plotting position normal quantile (positive = wet, negative = dry).

Also computes 30-yr (1991-2020) and 50-yr (1976-2025) baseline variants
(spi3_30yr, spei3_30yr, spi3_50yr, spei3_50yr) and USCRN monthly soil moisture
anomalies (sm5_anom, sm20_anom, sm50_anom).
"""

from __future__ import annotations

import calendar
import numpy as np
import pandas as pd
from scipy.special import gammainc, ndtri

# Mid-month day-of-year (1..365) for months 1..12 (FAO-56)
_MID_MONTH_DOY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=np.float64)
_GSC = 0.0820  # Solar constant MJ m^-2 min^-1
_CLIP_P = 1e-4  # Bounds CDF away from 0/1 -> z in [-3.719, +3.719]


def days_in_month_array(years: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Exact number of days in each (year, month) including leap years."""
    out = np.empty(len(years), dtype=np.float64)
    base_days = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)
    out[:] = base_days[months]
    is_leap = ((years % 4 == 0) & (years % 100 != 0)) | (years % 400 == 0)
    out[(months == 2) & is_leap] = 29.0
    return out


def extraterrestrial_radiation_mm_day(lat_deg: np.ndarray | float, months: np.ndarray) -> np.ndarray:
    """FAO-56 extraterrestrial radiation Ra converted to equivalent mm/day (Ra / 2.45)."""
    j = _MID_MONTH_DOY[months - 1]
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * j / 365.0 - 1.39)
    phi = np.deg2rad(lat_deg)
    arg = np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0)
    omega_s = np.arccos(arg)
    ra_mj = (
        (24.0 * 60.0 / np.pi)
        * _GSC
        * dr
        * (omega_s * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(omega_s))
    )
    return np.maximum(ra_mj / 2.45, 0.0)


def compute_hargreaves_pet_mm(
    lat_deg: np.ndarray | float,
    years: np.ndarray,
    months: np.ndarray,
    tmax_c: np.ndarray,
    tmin_c: np.ndarray,
    tavg_c: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized monthly Hargreaves-Samani (1985) PET in mm/month."""
    ra_mm = extraterrestrial_radiation_mm_day(lat_deg, months)
    tmean = (tmax_c + tmin_c) * 0.5 if tavg_c is None else np.where(np.isfinite(tavg_c), tavg_c, (tmax_c + tmin_c) * 0.5)
    tdiff = np.maximum(tmax_c - tmin_c, 0.0)
    pet_daily = 0.0023 * np.maximum(tmean + 17.8, 0.0) * np.sqrt(tdiff) * ra_mm
    dim = days_in_month_array(years, months)
    pet = pet_daily * dim
    invalid = ~np.isfinite(tmax_c) | ~np.isfinite(tmin_c)
    pet[invalid] = np.nan
    return pet


def _rolling_sum_strict(arr: np.ndarray, window: int) -> np.ndarray:
    """Rolling sum over contiguous time steps requiring all `window` values finite."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window == 1:
        return arr.copy()
    if n < window:
        return out
    valid = np.isfinite(arr).astype(np.int64)
    vals = np.where(np.isfinite(arr), arr, 0.0)
    csum_v = np.concatenate([[0.0], np.cumsum(vals)])
    csum_c = np.concatenate([[0], np.cumsum(valid)])
    w_sum = csum_v[window:] - csum_v[:-window]
    w_cnt = csum_c[window:] - csum_c[:-window]
    ok = w_cnt == window
    res = np.full(n - window + 1, np.nan, dtype=np.float64)
    res[ok] = w_sum[ok]
    out[window - 1 :] = res
    return out


def _rolling_mean_strict(arr: np.ndarray, window: int) -> np.ndarray:
    return _rolling_sum_strict(arr, window) / float(window)


def _fit_eval_gamma_spi(
    vals: np.ndarray, months: np.ndarray, base_mask: np.ndarray
) -> np.ndarray:
    """Compute SPI per calendar month using 2-param Gamma + exact zero-precip mass."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for m in range(1, 13):
        m_mask = months == m
        fit_vals = vals[m_mask & base_mask]
        fit_vals = fit_vals[np.isfinite(fit_vals)]
        if len(fit_vals) < 10:
            continue

        n_tot = len(fit_vals)
        n_zero = int(np.sum(fit_vals <= 0.0))
        q = n_zero / float(n_tot)
        pos = fit_vals[fit_vals > 0.0]

        eval_idx = np.where(m_mask & np.isfinite(vals))[0]
        if len(eval_idx) == 0:
            continue
        x = vals[eval_idx]

        if len(pos) < 5:
            # Degenerate all-zero arid month fallback: rank-based Tukey
            s_fit = np.sort(fit_vals)
            ranks = 0.5 * (
                np.searchsorted(s_fit, x, side="left") + np.searchsorted(s_fit, x, side="right") + 1.0
            )
            cdf = np.clip((ranks - 1.0 / 3.0) / (n_tot + 1.0 / 3.0), _CLIP_P, 1.0 - _CLIP_P)
            out[eval_idx] = ndtri(cdf)
            continue

        mean_pos = float(np.mean(pos))
        a_stat = float(np.log(mean_pos) - np.mean(np.log(pos)))
        if a_stat <= 1e-8:
            # Nearly constant positive precipitation
            alpha = 1e4
            beta = mean_pos / alpha
        else:
            alpha = (1.0 + np.sqrt(1.0 + 4.0 * a_stat / 3.0)) / (4.0 * a_stat)
            beta = mean_pos / alpha

        cdf = np.empty(len(x), dtype=np.float64)
        is_zero = x <= 0.0
        cdf[is_zero] = q
        if np.any(~is_zero):
            cdf[~is_zero] = q + (1.0 - q) * gammainc(alpha, x[~is_zero] / beta)
        cdf = np.clip(cdf, _CLIP_P, 1.0 - _CLIP_P)
        out[eval_idx] = ndtri(cdf)
    return out


def _fit_eval_loglogistic_spei(
    vals: np.ndarray, months: np.ndarray, base_mask: np.ndarray
) -> np.ndarray:
    """Compute SPEI per calendar month via 3-param Log-Logistic / GLO unbiased L-moments."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for m in range(1, 13):
        m_mask = months == m
        fit_vals = vals[m_mask & base_mask]
        fit_vals = fit_vals[np.isfinite(fit_vals)]
        n = len(fit_vals)
        if n < 10:
            continue

        s = np.sort(fit_vals)
        idx = np.arange(n, dtype=np.float64)
        # Unbiased PWMs (Hosking 1990)
        b0 = float(np.mean(s))
        b1 = float(np.sum(idx * s) / (n * (n - 1.0)))
        b2 = float(np.sum(idx * (idx - 1.0) * s) / (n * (n - 1.0) * (n - 2.0)))

        l1 = b0
        l2 = 2.0 * b1 - b0
        l3 = 6.0 * b2 - 6.0 * b1 + b0
        if l2 <= 1e-9:
            continue

        tau3 = float(np.clip(l3 / l2, -0.85, 0.85))
        k = -tau3  # Hosking GLO shape; k = -1/beta in Vicente-Serrano 3-param Log-Logistic

        eval_idx = np.where(m_mask & np.isfinite(vals))[0]
        if len(eval_idx) == 0:
            continue
        x = vals[eval_idx]

        if abs(k) < 1e-5:
            alpha_glo = l2
            xi = l1
            cdf = 1.0 / (1.0 + np.exp(-np.clip((x - xi) / alpha_glo, -50.0, 50.0)))
        else:
            # Gamma(1+k)*Gamma(1-k) = pi*k / sin(pi*k)
            g_prod = (np.pi * k) / np.sin(np.pi * k)
            alpha_glo = l2 / g_prod
            xi = l1 - alpha_glo * (1.0 - g_prod) / k
            inner = 1.0 - k * (x - xi) / alpha_glo
            cdf = np.empty(len(x), dtype=np.float64)
            # Support boundary: inner > 0
            if k < 0:
                # Right-skewed (standard 3-param Log-Logistic x > gamma): inner <= 0 => x <= gamma => cdf=0
                pos_in = inner > 0.0
                cdf[~pos_in] = _CLIP_P
                cdf[pos_in] = 1.0 / (1.0 + np.power(inner[pos_in], 1.0 / k))
            else:
                # Left-skewed: inner <= 0 => x >= upper bound => cdf=1
                pos_in = inner > 0.0
                cdf[~pos_in] = 1.0 - _CLIP_P
                cdf[pos_in] = 1.0 / (1.0 + np.power(inner[pos_in], 1.0 / k))

        cdf = np.clip(cdf, _CLIP_P, 1.0 - _CLIP_P)
        out[eval_idx] = ndtri(cdf)
    return out


def _tukey_normal_quantile(
    vals: np.ndarray, months: np.ndarray, base_mask: np.ndarray
) -> np.ndarray:
    """Non-parametric Tukey plotting position z = Phi^-1((r - 1/3) / (N + 1/3)) per calendar month."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for m in range(1, 13):
        m_mask = months == m
        fit_vals = vals[m_mask & base_mask]
        fit_vals = fit_vals[np.isfinite(fit_vals)]
        n = len(fit_vals)
        if n < 5:
            continue
        s_fit = np.sort(fit_vals)
        eval_idx = np.where(m_mask & np.isfinite(vals))[0]
        if len(eval_idx) == 0:
            continue
        x = vals[eval_idx]
        # Mid-rank interpolation against sorted baseline
        r_low = np.searchsorted(s_fit, x, side="left")
        r_high = np.searchsorted(s_fit, x, side="right")
        ranks = 0.5 * (r_low + r_high + 1.0)
        cdf = np.clip((ranks - 1.0 / 3.0) / (n + 1.0 / 3.0), _CLIP_P, 1.0 - _CLIP_P)
        out[eval_idx] = ndtri(cdf)
    return out


def _thornthwaite_mather_storage(prcp: np.ndarray, pet: np.ndarray, awc: float = 152.4) -> np.ndarray:
    """Monthly Thornthwaite-Mather soil moisture storage bucket (mm)."""
    n = len(prcp)
    storage = np.full(n, np.nan, dtype=np.float64)
    s = awc  # Initialize at field capacity (first year serves as spin-up)
    for i in range(n):
        p = prcp[i]
        e = pet[i]
        if not (np.isfinite(p) and np.isfinite(e)):
            storage[i] = np.nan
            continue
        if p >= e:
            s = min(awc, s + (p - e))
        else:
            s = s * np.exp(-(e - p) / awc)
        storage[i] = s
    return storage


def _palmer_backtrack(
    z: np.ndarray,
    p_dry: float,
    q_dry: float,
    p_wet: float,
    q_wet: float,
) -> np.ndarray:
    """Wells et al. (2004) / Palmer (1965) dual dry/wet severity state machine."""
    n = len(z)
    pdsi = np.full(n, np.nan, dtype=np.float64)
    x1 = 0.0  # Wet spell track (>= 0)
    x2 = 0.0  # Dry spell track (<= 0)
    x3 = 0.0  # Established spell (> 0 or < 0)
    prob = 0.0
    v_sum = 0.0

    for i in range(n):
        zi = z[i]
        if not np.isfinite(zi):
            pdsi[i] = np.nan
            continue

        # Dry and wet candidate updates
        x1_new = max(0.0, p_wet * x1 + q_wet * zi)
        x2_new = min(0.0, p_dry * x2 + q_dry * zi)

        if abs(x3) < 1e-9:
            # No established spell
            if x1_new >= 1.0:
                x3 = x1_new
                x1, x2 = 0.0, 0.0
                prob = 0.0
                v_sum = 0.0
            elif x2_new <= -1.0:
                x3 = x2_new
                x1, x2 = 0.0, 0.0
                prob = 0.0
                v_sum = 0.0
            else:
                x1, x2 = x1_new, x2_new
            pdsi[i] = x3 if abs(x3) >= 1.0 else (x1 if abs(x1) >= abs(x2) else x2)
            continue

        if x3 > 0.0:
            # Established wet spell; check if drying abates it
            x3_cand = p_wet * x3 + q_wet * zi
            if zi < 0.0:
                u = q_wet * zi
                # Dryness needed to end wet spell: Z_e = -(p_wet * x3 - 0.5) / q_wet
                ze = (0.5 - p_wet * x3) / q_wet if x3 > 0.5 else 0.0
                v_sum = min(0.0, v_sum + zi - max(ze, -10.0) * 0.0)  # track cumulative abatement
                # Standard Palmer abatement probability using dry-side moisture excess/deficit
                if x3_cand < 0.5:
                    x3 = x2_new if x2_new <= -0.5 else 0.0
                    x1 = 0.0
                    prob = 0.0
                elif x2_new <= -1.0:
                    x3 = x2_new
                    x1, x2 = 0.0, 0.0
                    prob = 0.0
                else:
                    x3 = x3_cand
                    x2 = x2_new
                    prob = min(1.0, max(0.0, -x2_new / 1.0)) if x2_new < 0 else 0.0
            else:
                x3 = x3_cand
                x2 = x2_new
                prob = 0.0
            pdsi[i] = x3 if x3 != 0.0 else x2
        else:
            # Established dry spell (x3 < 0)
            x3_cand = p_dry * x3 + q_dry * zi
            if x3_cand > -0.5:
                x3 = x1_new if x1_new >= 0.5 else 0.0
                x2 = 0.0
            elif x1_new >= 1.0:
                x3 = x1_new
                x1, x2 = 0.0, 0.0
            else:
                x3 = x3_cand
                x1 = x1_new
            pdsi[i] = x3 if x3 != 0.0 else x1

    return pdsi


def _fit_duration_params(z_prelim: np.ndarray, base_mask: np.ndarray, dry: bool) -> tuple[float, float]:
    """Fit Wells et al. (2004) duration factor (p, q) from 2nd/98th percentile cumulative Z sums."""
    # Use contiguous valid calibration slice
    z_cal = np.where(base_mask & np.isfinite(z_prelim), z_prelim, np.nan)
    lengths = np.array([3, 6, 9, 12, 18, 24, 36, 48], dtype=np.float64)
    targets = []
    valid_L = []
    for L in lengths:
        Li = int(L)
        rsum = _rolling_sum_strict(z_cal, Li)
        rsum = rsum[np.isfinite(rsum)]
        if len(rsum) < 12:
            continue
        val = float(np.percentile(rsum, 2.0 if dry else 98.0))
        targets.append(val)
        valid_L.append(L)

    if len(valid_L) < 3:
        return 0.897, 1.0 / 3.0

    L_arr = np.array(valid_L, dtype=np.float64)
    y_arr = np.array(targets, dtype=np.float64)
    # Fit y = m * L + b
    m, b = np.polyfit(L_arr, y_arr, 1)

    if dry:
        # Expect m < 0, b < 0; guard against degenerate flat/zero-variance series
        if m >= -1e-3 or (m + b) >= -0.5:
            return 0.897, 1.0 / 3.0
        p = float(np.clip(1.0 - m / (m + b), 0.70, 0.96))
        q = float(np.clip(-4.0 / (m + b), 0.05, 1.5))
    else:
        if m <= 1e-3 or (m + b) <= 0.5:
            return 0.897, 1.0 / 3.0
        p = float(np.clip(1.0 - m / (m + b), 0.70, 0.96))
        q = float(np.clip(4.0 / (m + b), 0.05, 1.5))
    return p, q


def compute_scpdsi(
    prcp: np.ndarray,
    pet: np.ndarray,
    months: np.ndarray,
    base_mask: np.ndarray,
) -> np.ndarray:
    """Wells et al. (2004) Self-Calibrating PDSI with 152.4 mm two-layer bucket."""
    n = len(prcp)
    awc_s = 25.4
    awc_u = 127.0
    awc = awc_s + awc_u  # 152.4 mm

    ss = awc_s
    su = awc_u

    et = np.full(n, np.nan)
    r = np.full(n, np.nan)
    ro = np.full(n, np.nan)
    loss = np.full(n, np.nan)
    pr = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    pro = np.full(n, np.nan)

    for i in range(n):
        p = prcp[i]
        pe = pet[i]
        if not (np.isfinite(p) and np.isfinite(pe)):
            continue
        pr_i = awc - (ss + su)
        pro_i = ss + su
        pls = min(ss, pe)
        plu = min(su, max(pe - pls, 0.0) * (su / awc))
        pl_i = pls + plu

        if p >= pe:
            ex = p - pe
            rs = min(awc_s - ss, ex)
            ru = min(awc_u - su, max(ex - rs, 0.0))
            ro_i = max(ex - rs - ru, 0.0)
            ls, lu = 0.0, 0.0
            et_i = pe
        else:
            defc = pe - p
            ls = min(ss, defc)
            lu = min(su, max(defc - ls, 0.0) * (su / awc))
            rs, ru, ro_i = 0.0, 0.0, 0.0
            et_i = p + ls + lu

        ss = float(np.clip(ss - ls + rs, 0.0, awc_s))
        su = float(np.clip(su - lu + ru, 0.0, awc_u))

        et[i] = et_i
        r[i] = rs + ru
        ro[i] = ro_i
        loss[i] = ls + lu
        pr[i] = pr_i
        pl[i] = pl_i
        pro[i] = pro_i

    # CAFEC coefficients & preliminary K' per calendar month over calibration baseline
    d = np.full(n, np.nan)
    k_prime = np.ones(12, dtype=np.float64)

    for m in range(1, 13):
        idx = (months == m) & base_mask & np.isfinite(prcp) & np.isfinite(pet) & np.isfinite(et)
        if np.sum(idx) < 5:
            continue
        m_pe = float(np.mean(pet[idx]))
        m_et = float(np.mean(et[idx]))
        m_r = float(np.mean(r[idx]))
        m_pr = float(np.mean(pr[idx]))
        m_ro = float(np.mean(ro[idx]))
        m_pro = float(np.mean(pro[idx]))
        m_l = float(np.mean(loss[idx]))
        m_pl = float(np.mean(pl[idx]))
        m_p = float(np.mean(prcp[idx]))

        alpha = m_et / m_pe if m_pe > 1e-6 else 1.0
        beta = m_r / m_pr if m_pr > 1e-6 else 0.0
        gamma = m_ro / m_pro if m_pro > 1e-6 else 0.0
        delta = m_l / m_pl if m_pl > 1e-6 else 0.0

        m_all = (months == m) & np.isfinite(prcp) & np.isfinite(pet) & np.isfinite(et)
        p_hat = alpha * pet[m_all] + beta * pr[m_all] + gamma * pro[m_all] - delta * pl[m_all]
        d[m_all] = prcp[m_all] - p_hat

        d_bar = float(np.mean(np.abs(d[idx])))
        d_bar = max(d_bar, 0.1)
        denom = max(m_p + m_l, 0.1)
        ratio = (m_pe + m_r + m_ro) / denom
        kp = 1.5 * np.log10((ratio + 2.8) / d_bar) + 0.5
        k_prime[m - 1] = float(np.clip(kp, 0.2, 8.0))

    z_prelim = d * k_prime[months - 1]
    p_dry, q_dry = _fit_duration_params(z_prelim, base_mask, dry=True)
    p_wet, q_wet = _fit_duration_params(z_prelim, base_mask, dry=False)

    x_prelim = _palmer_backtrack(z_prelim, p_dry, q_dry, p_wet, q_wet)
    x_cal = x_prelim[base_mask & np.isfinite(x_prelim)]
    if len(x_cal) >= 24:
        p2 = float(np.percentile(x_cal, 2.0))
        p98 = float(np.percentile(x_cal, 98.0))
        scale_dry = (-4.0 / p2) if p2 < -0.5 else 1.0
        scale_wet = (4.0 / p98) if p98 > 0.5 else 1.0
        scale_dry = float(np.clip(scale_dry, 0.3, 3.0))
        scale_wet = float(np.clip(scale_wet, 0.3, 3.0))
    else:
        scale_dry, scale_wet = 1.0, 1.0

    z_final = np.where(d < 0.0, z_prelim * scale_dry, z_prelim * scale_wet)
    scpdsi = _palmer_backtrack(z_final, p_dry, q_dry, p_wet, q_wet)
    return np.clip(scpdsi, -8.0, 8.0)


def compute_station_indices(
    df_station: pd.DataFrame,
    lat: float,
    baseline_years: tuple[int, int] | None = (1926, 2025),
    compute_variants: bool = True,
) -> pd.DataFrame:
    """Compute all 7 drought indices (and optional 30yr/50yr variants) for one station.

    Expects `df_station` sorted by (year, month) with contiguous monthly spacing
    (or fills any calendar gap so rolling windows never bridge across missing years).
    """
    df = df_station.sort_values(["year", "month"]).copy()
    y_min, y_max = int(df["year"].min()), int(df["year"].max())
    # Reindex to complete contiguous (year, month) grid so rolling lags are exact
    full_idx = pd.MultiIndex.from_tuples(
        [(y, m) for y in range(y_min, y_max + 1) for m in range(1, 13)],
        names=["year", "month"],
    )
    df = df.set_index(["year", "month"]).reindex(full_idx).reset_index()

    years = df["year"].to_numpy(dtype=np.int32)
    months = df["month"].to_numpy(dtype=np.int32)
    prcp = df["prcp_mm"].to_numpy(dtype=np.float64)
    tmax = df["tmax_c"].to_numpy(dtype=np.float64)
    tmin = df["tmin_c"].to_numpy(dtype=np.float64)
    tavg = df["tavg_c"].to_numpy(dtype=np.float64) if "tavg_c" in df.columns else None

    pet = compute_hargreaves_pet_mm(lat, years, months, tmax, tmin, tavg_c=tavg)
    d_wb = prcp - pet

    p3 = _rolling_sum_strict(prcp, 3)
    p12 = _rolling_sum_strict(prcp, 12)
    d3 = _rolling_sum_strict(d_wb, 3)
    d12 = _rolling_sum_strict(d_wb, 12)
    pet3 = _rolling_sum_strict(pet, 3)

    sm_tm = _thornthwaite_mather_storage(prcp, pet, awc=152.4)
    sm_tm3 = _rolling_mean_strict(sm_tm, 3)

    if baseline_years is None:
        base_mask = np.ones(len(years), dtype=bool)
    else:
        base_mask = (years >= baseline_years[0]) & (years <= baseline_years[1])

    df["pet_mm"] = pet
    df["spi3"] = _fit_eval_gamma_spi(p3, months, base_mask)
    df["spi12"] = _fit_eval_gamma_spi(p12, months, base_mask)
    df["spei3"] = _fit_eval_loglogistic_spei(d3, months, base_mask)
    df["spei12"] = _fit_eval_loglogistic_spei(d12, months, base_mask)
    # EDDI-3: positive = high PET = DRY (Hobbins et al. 2016)
    df["eddi3"] = _tukey_normal_quantile(pet3, months, base_mask)
    df["scpdsi"] = compute_scpdsi(prcp, pet, months, base_mask)
    df["ssmi3"] = _tukey_normal_quantile(sm_tm3, months, base_mask)

    if compute_variants:
        b30 = (years >= 1991) & (years <= 2020)
        b50 = (years >= 1976) & (years <= 2025)
        df["spi3_30yr"] = _fit_eval_gamma_spi(p3, months, b30)
        df["spei3_30yr"] = _fit_eval_loglogistic_spei(d3, months, b30)
        df["spi3_50yr"] = _fit_eval_gamma_spi(p3, months, b50)
        df["spei3_50yr"] = _fit_eval_loglogistic_spei(d3, months, b50)

    return df


def compute_uscrn_soil_moisture_anomalies(df_station: pd.DataFrame) -> pd.DataFrame:
    """Standardize USCRN 5 cm, 20 cm, 50 cm volumetric water content per calendar month."""
    df = df_station.copy()
    for src, dst in [("sm5_vwc", "sm5_anom"), ("sm20_vwc", "sm20_anom"), ("sm50_vwc", "sm50_anom")]:
        anom = np.full(len(df), np.nan, dtype=np.float64)
        vals = df[src].to_numpy(dtype=np.float64)
        months = df["month"].to_numpy(dtype=np.int32)
        for m in range(1, 13):
            idx = (months == m) & np.isfinite(vals)
            if np.sum(idx) >= 3:
                mu = float(np.mean(vals[idx]))
                sd = float(np.std(vals[idx], ddof=1))
                if sd > 1e-5:
                    anom[idx] = (vals[idx] - mu) / sd
        df[dst] = anom
    return df
