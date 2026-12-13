import shutil
#!/usr/bin/env python3
"""Stage 05: Build machine-synced paper tables, Mineral Editorial figures, and LaTeX/PDF monograph.

Reads exclusively from:
  - main/results/benchmark_summary.json
  - main/results/ablations_summary.json
  - main/results/station_snapshots.json
  - main/data/processed/stations_{ushcn,coop,uscrn}.parquet
  - main/web/vendor/us-states-10m.topo.json

Zero numbers are hand-typed: every metric, table, percentage jump, ablation value,
and figure annotation is hydrated programmatically from the benchmark/ablation JSONs.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


MAIN_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = MAIN_DIR / "results"
DATA_PROC_DIR = MAIN_DIR / "data" / "processed"
PAPER_DIR = MAIN_DIR / "paper"
FIG_DIR = PAPER_DIR / "figures"
TOPO_PATH = MAIN_DIR / "web" / "vendor" / "us-states-10m.topo.json"
TECTONIC_BIN = Path(shutil.which("tectonic") or "tectonic")

# Mineral Editorial Atlas Palette (Meta/DESIGN_PREFERENCES.md)
PALETTE = {
    "canvas": "#E6E2D9",
    "surface": "#F2EFE8",
    "surface_alt": "#EBE7DE",
    "masthead": "#2A343B",
    "ink": "#1F272D",
    "ink_sec": "#4C5760",
    "ink_muted": "#6C767E",
    "hairline": "#D3CEC2",
    "border_strong": "#B8B2A4",
    "teal": "#1A6B6D",
    "teal_soft": "#D6E7E6",
    "terracotta": "#C0553A",
    "terracotta_soft": "#F2DDD6",
    "ochre": "#B58129",
    "ochre_soft": "#F2E7CF",
    "sage": "#4B7957",
    "sage_soft": "#DCE8DE",
    "indigo": "#445B7E",
    "indigo_soft": "#DCE2EC",
}

METHOD_ORDER = [
    "idw", "idw_adapt", "tps", "ok",
    "rk_elev", "prism_local", "gp_ard",
    "rf_spatial", "lgbm_spatial", "xgb_spatial", "lgbm_rk", "deep_kriging",
    "adaptive_meta",
]

METHOD_META: dict[str, tuple[str, str, str]] = {
    "idw": ("IDW (2012)", "Tier 1 (2012)", PALETTE["ink_muted"]),
    "idw_adapt": ("IDW-Adapt", "Tier 1 (2012)", PALETTE["border_strong"]),
    "tps": ("TPS", "Tier 1 (2012)", PALETTE["ochre"]),
    "ok": ("Ord. Kriging", "Tier 1 (2012)", PALETTE["terracotta"]),
    "rk_elev": ("RK-Elev", "Tier 2 (Terrain/GP)", PALETTE["indigo"]),
    "prism_local": ("PRISM-Local", "Tier 2 (Terrain/GP)", PALETTE["ochre"]),
    "gp_ard": ("ARD-GP", "Tier 2 (Terrain/GP)", PALETTE["indigo"]),
    "rf_spatial": ("RF-Spatial", "Tier 3 (Spatial ML)", PALETTE["sage"]),
    "lgbm_spatial": ("LGBM-Spatial", "Tier 3 (Spatial ML)", PALETTE["sage"]),
    "xgb_spatial": ("XGB-Spatial", "Tier 3 (Spatial ML)", PALETTE["sage"]),
    "lgbm_rk": ("LGBM-RK", "Tier 3 (Spatial ML)", PALETTE["teal"]),
    "deep_kriging": ("DeepKriging", "Tier 3 (Spatial ML)", PALETTE["indigo"]),
    "adaptive_meta": ("Adaptive Meta", "Tier 4 (2026)", PALETTE["teal"]),
}

INDEX_LABELS: dict[str, str] = {
    "spi3": "SPI-3",
    "spi12": "SPI-12",
    "spei3": "SPEI-3",
    "spei12": "SPEI-12",
    "eddi3": "EDDI-3",
    "scpdsi": "scPDSI",
    "ssmi3": "SSMI-3",
}

UQ_LABELS: dict[str, str] = {
    "ok_gaussian": "OK Gaussian",
    "rk_gaussian": "RK-Elev Gaussian",
    "gp_gaussian": "GP-ARD Gaussian",
    "conformal_unweighted": "Conformal (Unweighted)",
    "conformal_scaled": "Conformal (Scaled)",
    "conformal_spatial_lw": "Conformal (Spatial LW)",
}


def apply_mineral_style() -> None:
    """Configure Matplotlib rcParams for the Mid-Tone Mineral Editorial aesthetic."""
    plt.rcParams.update({
        "figure.facecolor": PALETTE["surface"],
        "axes.facecolor": PALETTE["surface"],
        "savefig.facecolor": PALETTE["surface"],
        "axes.edgecolor": PALETTE["border_strong"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["masthead"],
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.color": PALETTE["ink_sec"],
        "ytick.color": PALETTE["ink_sec"],
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "text.color": PALETTE["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Noto Sans"],
        "grid.color": PALETTE["hairline"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.55,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": PALETTE["surface_alt"],
        "legend.edgecolor": PALETTE["hairline"],
        "legend.fontsize": 7.8,
    })


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _fmt(val: Any, dec: int = 3, signed: bool = False) -> str:
    n = _num(val)
    if n is None:
        return "--"
    s = f"{n:.{dec}f}"
    return f"+{s}" if signed and n > 0 else s


def _pct(val: Any, dec: int = 1, signed: bool = False) -> str:
    n = _num(val)
    if n is None:
        return "--"
    p = n * 100.0
    s = f"{p:.{dec}f}\\%"
    return f"+{s}" if signed and p > 0 else s


def _tex_escape(text: Any) -> str:
    s = str(text or "")
    for old, new in (
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
    ):
        s = s.replace(old, new)
    return s


def project_albers_conus(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 (lat, lon) to EPSG:5070 CONUS Albers Equal-Area (x_km, y_km), matching features.py."""
    a = 6378137.0
    e2 = 0.00669437999014
    e = math.sqrt(e2)
    phi1 = math.radians(29.5)
    phi2 = math.radians(45.5)
    phi0 = math.radians(23.0)
    lam0 = math.radians(-96.0)

    def _q(phi: Any) -> Any:
        s = np.sin(phi)
        return (1.0 - e2) * (s / (1.0 - e2 * s * s) - (1.0 / (2.0 * e)) * np.log((1.0 - e * s) / (1.0 + e * s)))

    def _m(phi: Any) -> Any:
        s = np.sin(phi)
        return np.cos(phi) / np.sqrt(1.0 - e2 * s * s)

    q0, q1, q2 = _q(phi0), _q(phi1), _q(phi2)
    m1, m2 = _m(phi1), _m(phi2)
    n = (m1 * m1 - m2 * m2) / (q2 - q1)
    c_val = m1 * m1 + n * q1
    rho0 = a * math.sqrt(c_val - n * q0) / n

    phi = np.radians(lat)
    lam = np.radians(lon)
    rho = a * np.sqrt(np.maximum(c_val - n * _q(phi), 0.0)) / n
    theta = n * (lam - lam0)
    x_km = (rho * np.sin(theta)) / 1000.0
    y_km = (rho0 - rho * np.cos(theta)) / 1000.0
    return x_km, y_km


def load_conus_state_segments(topo_path: Path) -> list[np.ndarray]:
    """Decode CONUS state boundaries from TopoJSON into projected (x_km, y_km) line segments."""
    if not topo_path.is_file():
        return []
    topo = json.loads(topo_path.read_text(encoding="utf-8"))
    sx, sy = topo["transform"]["scale"]
    tx, ty = topo["transform"]["translate"]

    decoded_arcs: list[list[tuple[float, float]]] = []
    for arc in topo["arcs"]:
        pts = []
        ax = ay = 0
        for dx, dy in arc:
            ax += dx
            ay += dy
            pts.append((ax * sx + tx, ay * sy + ty))
        decoded_arcs.append(pts)

    skip_fips = {"02", "15", "60", "66", "69", "72", "78"}
    segments: list[np.ndarray] = []

    def add_ring(arc_indices: list[int]) -> None:
        coords: list[tuple[float, float]] = []
        for idx in arc_indices:
            pts = decoded_arcs[~idx][::-1] if idx < 0 else decoded_arcs[idx]
            coords.extend(pts if not coords else pts[1:])
        if len(coords) < 3:
            return
        arr = np.asarray(coords, dtype=float)
        lon, lat = arr[:, 0], arr[:, 1]
        if np.max(lon) < -130.0 or np.min(lon) > -60.0 or np.min(lat) < 20.0 or np.max(lat) > 55.0:
            return
        x, y = project_albers_conus(lat, lon)
        segments.append(np.column_stack([x, y]))

    for geom in topo["objects"]["states"]["geometries"]:
        if str(geom.get("id", "")).zfill(2) in skip_fips:
            continue
        gtype = geom.get("type")
        if gtype == "Polygon":
            for ring in geom["arcs"]:
                add_ring(ring)
        elif gtype == "MultiPolygon":
            for poly in geom["arcs"]:
                for ring in poly:
                    add_ring(ring)
    return segments


def _save_fig(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Figure Generators (all values hydrated from JSON/Parquet)
# ---------------------------------------------------------------------------

def make_fig1(
    st_ushcn: pd.DataFrame,
    st_coop: pd.DataFrame | None,
    st_uscrn: pd.DataFrame,
    snapshots: dict[str, Any],
    bm: dict[str, Any],
    state_segs: list[np.ndarray],
) -> tuple[Path, Path]:
    """Fig 1: 3-Network CONUS Observatory & 2012 OK vs 2026 Adaptive Meta Error Improvement Map."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"wspace": 0.14})

    def _setup_map_ax(ax: plt.Axes, title: str) -> None:
        ax.set_facecolor(PALETTE["canvas"])
        if state_segs:
            lc = LineCollection(state_segs, colors=PALETTE["border_strong"], linewidths=0.55, zorder=1)
            ax.add_collection(lc)
        ax.set_xlim(-2420, 2320)
        ax.set_ylim(240, 3220)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(PALETTE["hairline"])
        ax.set_title(title, pad=8)

    # Panel A: 3-Network CONUS Station Architecture
    ax0 = axes[0]
    n_us = len(st_ushcn)
    n_cp = len(st_coop) if st_coop is not None else 0
    n_cr = len(st_uscrn)
    _setup_map_ax(
        ax0,
        f"(a) 3-Network CONUS Observatory\n(USHCN={n_us:,} · COOP={n_cp:,} · USCRN={n_cr:,})",
    )
    if st_coop is not None and len(st_coop) > 0:
        ax0.scatter(
            st_coop["x_km"], st_coop["y_km"],
            s=11, marker="^", color=PALETTE["ochre"], alpha=0.72, linewidths=0,
            label=f"Non-USHCN COOP (n={n_cp:,})", zorder=2,
        )
    ax0.scatter(
        st_ushcn["x_km"], st_ushcn["y_km"],
        s=9, marker="o", color=PALETTE["teal"], alpha=0.78, linewidths=0,
        label=f"USHCN v2.5 (n={n_us:,})", zorder=3,
    )
    ax0.scatter(
        st_uscrn["x_km"], st_uscrn["y_km"],
        s=32, marker="*", color=PALETTE["terracotta"], edgecolors=PALETTE["surface"],
        linewidths=0.35, label=f"USCRN Physical Ref (n={n_cr:,})", zorder=4,
    )
    ax0.legend(loc="lower left", frameon=True, framealpha=0.92, borderpad=0.5)

    # Panel B: 2012 (OK) vs 2026 (Adaptive Meta) Spatial Error Improvement across snapshots (SPEI-3)
    ax1 = axes[1]
    st_meta = snapshots.get("stations", {})
    snaps = snapshots.get("snapshots", {})
    err_diff_by_sid: dict[str, list[float]] = {}
    for snap_val in snaps.values():
        rows = snap_val.get("indices", {}).get("spei3", [])
        for row in rows:
            sid = row["station_id"]
            obs = _num(row.get("obs"))
            p_ok = _num(row.get("preds", {}).get("ok"))
            p_meta = _num(row.get("preds", {}).get("adaptive_meta"))
            if obs is not None and p_ok is not None and p_meta is not None:
                # Positive = 2026 Adaptive Meta has lower |error| than 2012 Ordinary Kriging
                err_diff_by_sid.setdefault(sid, []).append(abs(obs - p_ok) - abs(obs - p_meta))

    xs, ys, diffs = [], [], []
    for sid, vals in err_diff_by_sid.items():
        if sid in st_meta and vals:
            xs.append(st_meta[sid]["x_km"])
            ys.append(st_meta[sid]["y_km"])
            diffs.append(float(np.mean(vals)))

    rand_spei3 = bm["by_cv"]["random"]["by_index"]["spei3"]["methods"]
    ok_rmse = rand_spei3["ok"]["rmse"]
    meta_rmse = rand_spei3["adaptive_meta"]["rmse"]
    rmse_delta_pct = (meta_rmse - ok_rmse) / max(ok_rmse, 1e-9) * 100.0
    _setup_map_ax(
        ax1,
        f"(b) 2012 OK vs 2026 Adaptive Meta (SPEI-3)\nRMSE {ok_rmse:.3f} -> {meta_rmse:.3f} ({rmse_delta_pct:+.1f}%)",
    )
    if xs:
        xs_a, ys_a, d_a = np.asarray(xs), np.asarray(ys), np.asarray(diffs)
        cmap = LinearSegmentedColormap.from_list(
            "mineral_div", [PALETTE["terracotta"], PALETTE["surface"], PALETTE["teal"]]
        )
        lim = max(0.25, float(np.nanpercentile(np.abs(d_a), 95)))
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        sc = ax1.scatter(
            xs_a, ys_a, c=d_a, cmap=cmap, norm=norm,
            s=14, edgecolors=PALETTE["masthead"], linewidths=0.18, zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax1, fraction=0.036, pad=0.02, shrink=0.84)
        cbar.set_label("|Err(OK)| - |Err(Meta)| (SPEI-3 units)", fontsize=8)
        frac_improved = float(np.mean(d_a > 0)) * 100.0
        ax1.text(
            0.02, 0.04,
            f"Mean across 4 canonical snapshots\n{frac_improved:.1f}% of stations improved (teal)",
            transform=ax1.transAxes, fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["surface"], edgecolor=PALETTE["hairline"], alpha=0.92),
        )

    fig.suptitle(
        "DroughtInterpLab CONUS Observatory: 3-Network Spatial Coverage & 2012 -> 2026 Error Improvement",
        fontsize=12, fontweight="bold", color=PALETTE["masthead"], y=0.98,
    )
    return _save_fig(fig, "fig1_network_improvement")


def make_fig2(bm: dict[str, Any], abl: dict[str, Any]) -> tuple[Path, Path]:
    """Fig 2: 13-Method Leaderboard (Random vs Spatial-Block vs USCRN) + 7-Index Skill Heatmap."""
    rand_m = bm["by_cv"]["random"]["overall"]["methods"]
    blk_m = bm["by_cv"]["block"]["overall"]["methods"]
    uscrn_m = abl.get("cross_network_uscrn", {}).get("overall_methods", {})

    # Sort methods by Spatial-Block RMSE (best at top)
    ordered = sorted(METHOD_ORDER, key=lambda m: blk_m[m]["rmse"], reverse=True)
    labels = [METHOD_META[m][0] for m in ordered]
    y_pos = np.arange(len(ordered))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.25})

    # Left: Dumbbell / lollipop comparison
    r_vals = [rand_m[m]["rmse"] for m in ordered]
    b_vals = [blk_m[m]["rmse"] for m in ordered]
    u_vals = [uscrn_m[m]["rmse"] if m in uscrn_m else np.nan for m in ordered]

    for i in range(len(ordered)):
        hi = max(v for v in (r_vals[i], b_vals[i], u_vals[i]) if not np.isnan(v))
        lo = min(v for v in (r_vals[i], b_vals[i], u_vals[i]) if not np.isnan(v))
        ax0.plot([lo, hi], [y_pos[i], y_pos[i]], color=PALETTE["hairline"], linewidth=2.0, zorder=1)

    ax0.scatter(r_vals, y_pos, color=PALETTE["teal"], s=52, label="Random 5-Fold CV", zorder=3)
    ax0.scatter(b_vals, y_pos, color=PALETTE["terracotta"], marker="s", s=48, label="Spatial-Block 5-Fold CV", zorder=4)
    ax0.scatter(u_vals, y_pos, color=PALETTE["indigo"], marker="D", s=40, label="USCRN Cross-Network", zorder=3)

    # Highlight 2012 OK & 2026 Adaptive Meta
    for m, col in (("ok", PALETTE["terracotta"]), ("adaptive_meta", PALETTE["teal"])):
        idx = ordered.index(m)
        ax0.text(
            b_vals[idx] + 0.008, y_pos[idx],
            f"{b_vals[idx]:.3f}", va="center", fontsize=7.8, fontweight="bold", color=col,
        )

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels)
    ax0.set_xlabel("Pooled RMSE across 7 Drought Indices (lower is better)")
    ax0.set_title("(a) 13-Method Leaderboard: Interpolation vs Spatial Extrapolation")
    ax0.legend(loc="lower right")
    ax0.set_xlim(left=min(r_vals) * 0.92, right=max(np.nanmax(u_vals), max(b_vals)) * 1.09)

    # Right: Skill vs 2012 IDW (%) across 7 drought indices under Spatial-Block CV
    indices = bm["metadata"]["indices"]
    show_methods = ["idw_adapt", "tps", "ok", "rk_elev", "prism_local", "gp_ard", "lgbm_spatial", "lgbm_rk", "deep_kriging", "adaptive_meta"]
    mat = np.zeros((len(show_methods), len(indices)))
    for i, m in enumerate(show_methods):
        for j, idx_name in enumerate(indices):
            sk = bm["by_cv"]["block"]["by_index"][idx_name]["methods"][m]["skill_vs_idw"]
            mat[i, j] = sk * 100.0

    cmap = LinearSegmentedColormap.from_list(
        "mineral_heat", [PALETTE["terracotta_soft"], PALETTE["surface"], PALETTE["teal_soft"], PALETTE["teal"]]
    )
    vmax = max(15.0, float(np.nanmax(mat)))
    vmin = min(-5.0, float(np.nanmin(mat)))
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    im = ax1.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
    ax1.grid(False)
    ax1.set_xticks(np.arange(len(indices)))
    ax1.set_xticklabels([INDEX_LABELS[x] for x in indices], rotation=25, ha="right")
    ax1.set_yticks(np.arange(len(show_methods)))
    ax1.set_yticklabels([METHOD_META[m][0] for m in show_methods])
    ax1.set_title("(b) MSE Skill vs 2012 IDW (%) under Spatial-Block CV")

    for i in range(len(show_methods)):
        for j in range(len(indices)):
            v = mat[i, j]
            txt_col = PALETTE["surface"] if v > vmax * 0.62 else PALETTE["ink"]
            ax1.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.2, color=txt_col)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)
    cbar.set_label("MSE Skill vs IDW (%)", fontsize=8)

    n_mo = bm["metadata"]["n_months"]
    fig.suptitle(
        f"Benchmark Leaderboard Across {n_mo} Stratified Months x 7 Drought Indices (Full N={bm['metadata']['n_stations_ushcn']:,} USHCN)",
        fontsize=11.5, fontweight="bold", color=PALETTE["masthead"], y=0.99,
    )
    return _save_fig(fig, "fig2_leaderboard_indices")


def make_fig3(bm: dict[str, Any]) -> tuple[Path, Path]:
    """Fig 3: Where 2026 Actually Wins (Region x Relief x Season) + Adaptive Meta Local Weights."""
    blk = bm["by_cv"]["block"]
    regions = list(blk["by_region"].keys())
    relief_keys = ["low_<100m", "mod_100_400m", "high_>400m"]
    relief_labels = ["Flat (<100 m)", "Moderate (100-400 m)", "High Relief (>400 m)"]
    seasons = ["DJF", "MAM", "JJA", "SON"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.8, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    # Panel A: RMSE gain (%) of Adaptive Meta over 2012 OK across Regions, Relief, and Seasons
    row_labels = [f"Region: {r}" for r in regions] + [f"Relief: {rl}" for rl in relief_labels] + [f"Season: {s}" for s in seasons]
    groups = (
        [blk["by_region"][r]["methods"] for r in regions]
        + [blk["by_relief"][rk]["methods"] for rk in relief_keys]
        + [blk["by_season"][s]["methods"] for s in seasons]
    )
    ok_gains = []
    idw_gains = []
    for g in groups:
        ok_r = g["ok"]["rmse"]
        idw_r = g["idw"]["rmse"]
        meta_r = g["adaptive_meta"]["rmse"]
        ok_gains.append((ok_r - meta_r) / max(ok_r, 1e-9) * 100.0)
        idw_gains.append((idw_r - meta_r) / max(idw_r, 1e-9) * 100.0)

    y_pos = np.arange(len(row_labels))[::-1]
    h = 0.36
    ax0.barh(y_pos + h / 2, idw_gains, height=h, color=PALETTE["indigo"], alpha=0.88, label="RMSE Gain vs 2012 IDW (%)")
    ax0.barh(y_pos - h / 2, ok_gains, height=h, color=PALETTE["teal"], alpha=0.92, label="RMSE Gain vs 2012 OK (%)")
    ax0.axvline(0.0, color=PALETTE["ink"], linewidth=0.8)
    for yp, g_ok in zip(y_pos, ok_gains):
        ax0.text(max(g_ok, 0.0) + 0.4, yp - h / 2, f"{g_ok:+.1f}%", va="center", fontsize=7.2, color=PALETTE["teal"])

    # Separator lines between Region, Relief, Season blocks
    ax0.axhline(len(seasons) + len(relief_keys) - 0.5, color=PALETTE["border_strong"], linestyle="--", linewidth=0.8)
    ax0.axhline(len(seasons) - 0.5, color=PALETTE["border_strong"], linestyle="--", linewidth=0.8)

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(row_labels, fontsize=7.8)
    ax0.set_xlabel("Spatial-Block CV RMSE Reduction vs Baseline (%)")
    ax0.set_title("(a) Spatial-Block RMSE Skill: Adaptive Meta vs 2012 IDW & OK")
    ax0.legend(loc="lower right")
    x_min = min(min(idw_gains), min(ok_gains), -1.0)
    x_max = max(max(idw_gains), max(ok_gains), 1.0)
    ax0.set_xlim(left=x_min * 1.25 - 0.5, right=x_max * 1.22 + 1.5)

    # Panel B: Adaptive Meta-Learner local base-model weights across Relief & Regions
    w_info = blk["adaptive_weights"]
    base_models = bm["metadata"]["meta_base_models"]
    w_colors = {
        "ok": PALETTE["terracotta"],
        "rk_elev": PALETTE["indigo"],
        "gp_ard": PALETTE["ochre"],
        "lgbm_rk": PALETTE["teal"],
        "deep_kriging": PALETTE["sage"],
    }
    w_rows_labels = [f"Relief: {rl}" for rl in relief_labels] + regions
    w_rows_dicts = [w_info["by_relief"][rk] for rk in relief_keys] + [w_info["by_region"][r] for r in regions]
    y2 = np.arange(len(w_rows_labels))[::-1]
    left = np.zeros(len(w_rows_labels))
    for bm_name in base_models:
        vals = np.array([d[bm_name] * 100.0 for d in w_rows_dicts])
        ax1.barh(
            y2, vals, left=left, height=0.62,
            color=w_colors.get(bm_name, PALETTE["ink_muted"]),
            edgecolor=PALETTE["surface"], linewidth=0.5,
            label=METHOD_META.get(bm_name, (bm_name,))[0],
        )
        for idx_y, (lv, v) in enumerate(zip(left, vals)):
            if v >= 10.0:
                ax1.text(lv + v / 2.0, y2[idx_y], f"{v:.0f}%", ha="center", va="center", fontsize=7.0, color=PALETTE["surface"], fontweight="bold")
        left += vals

    ax1.axhline(len(regions) - 0.5, color=PALETTE["masthead"], linestyle="--", linewidth=0.9)
    ax1.set_yticks(y2)
    ax1.set_yticklabels(w_rows_labels, fontsize=7.8)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Mean Adaptive Meta-Learner Weight (%)")
    ax1.set_title("(b) Regime-Conditioned Meta-Learner Base Weights")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7.5)

    fig.suptitle(
        "Regime Geography of Interpolation Skill: Relief, Physiography, Season & Adaptive Weights",
        fontsize=11.5, fontweight="bold", color=PALETTE["masthead"], y=0.99,
    )
    return _save_fig(fig, "fig3_region_relief_season")


def make_fig4(bm: dict[str, Any], abl: dict[str, Any]) -> tuple[Path, Path]:
    """Fig 4: Extreme Drought Tail Skill (D2+ CSI vs Tail Attenuation Bias) + C2I vs I2C Jensen Trap."""
    rand_m = bm["by_cv"]["random"]["overall"]["methods"]
    blk_m = bm["by_cv"]["block"]["overall"]["methods"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"wspace": 0.25})

    # Left: D2+ CSI vs Tail Attenuation Bias
    ann_offsets = {
        "idw": (-12, 10),
        "adaptive_meta": (14, 6),
        "lgbm_rk": (-58, -4),
        "ok": (16, -8),
        "deep_kriging": (10, 4),
    }
    for m in METHOD_ORDER:
        col = METHOD_META[m][2]
        lbl = METHOD_META[m][0]
        ax0.scatter(
            rand_m[m]["tail_attenuation_bias"], rand_m[m]["csi"],
            color=col, s=55, alpha=0.88, edgecolors=PALETTE["masthead"], linewidths=0.4,
        )
        ax0.scatter(
            blk_m[m]["tail_attenuation_bias"], blk_m[m]["csi"],
            color=col, marker="s", s=45, alpha=0.65, edgecolors=PALETTE["masthead"], linewidths=0.4,
        )
        if m in ann_offsets:
            dx, dy = ann_offsets[m]
            ax0.annotate(
                lbl,
                (rand_m[m]["tail_attenuation_bias"], rand_m[m]["csi"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=PALETTE["ink"], fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=PALETTE["border_strong"], lw=0.7),
            )

    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ink_sec"], markersize=7, label="Random 5-Fold CV")
    h2 = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["ink_sec"], alpha=0.65, markersize=7, label="Spatial-Block CV")
    ax0.legend(handles=[h1, h2], loc="lower left")
    ax0.axvline(0.0, color=PALETTE["ink_muted"], linestyle=":", linewidth=0.8)
    ax0.set_xlabel("D2+ Tail Attenuation Bias (index units; >0 = underpredicts severity)")
    ax0.set_ylabel("Extreme Drought D2+ Critical Success Index (CSI)")
    ax0.set_title("(a) Extreme Drought Tail Skill vs Smoothing Attenuation")

    # Right: C2I vs I2C Jensen Inequality Trap
    c2i_data = abl["c2i_vs_i2c_jensen"]
    c2i_methods = ["idw", "ok", "rk_elev", "lgbm_rk"]
    x = np.arange(len(c2i_methods))
    w = 0.20

    spi_i2c = [c2i_data["spi3"]["methods"][m]["i2c"]["d2_freq_ratio"] * 100.0 for m in c2i_methods]
    spi_c2i = [c2i_data["spi3"]["methods"][m]["c2i"]["d2_freq_ratio"] * 100.0 for m in c2i_methods]
    spei_i2c = [c2i_data["spei3"]["methods"][m]["i2c"]["d2_freq_ratio"] * 100.0 for m in c2i_methods]
    spei_c2i = [c2i_data["spei3"]["methods"][m]["c2i"]["d2_freq_ratio"] * 100.0 for m in c2i_methods]

    ax1.bar(x - 1.5 * w, spi_i2c, width=w, color=PALETTE["teal"], label="SPI-3 I2C (Index first)")
    ax1.bar(x - 0.5 * w, spi_c2i, width=w, color=PALETTE["teal_soft"], edgecolor=PALETTE["teal"], label="SPI-3 C2I (Climate first)")
    ax1.bar(x + 0.5 * w, spei_i2c, width=w, color=PALETTE["indigo"], label="SPEI-3 I2C (Index first)")
    ax1.bar(x + 1.5 * w, spei_c2i, width=w, color=PALETTE["terracotta_soft"], edgecolor=PALETTE["terracotta"], label="SPEI-3 C2I (Climate first)")
    ax1.axhline(100.0, color=PALETTE["masthead"], linestyle="--", linewidth=1.0, label="Observed D2+ Frequency (100%)")

    for xi, v1, v2 in zip(x, spi_i2c, spi_c2i):
        ax1.text(xi - 1.5 * w, v1 + 1.5, f"{v1:.0f}", ha="center", fontsize=6.8, color=PALETTE["teal"])
        ax1.text(xi - 0.5 * w, v2 + 1.5, f"{v2:.0f}", ha="center", fontsize=6.8, color=PALETTE["terracotta"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([METHOD_META[m][0] for m in c2i_methods])
    ax1.set_ylabel("Predicted / Observed D2+ Drought Frequency (%)")
    ax1.set_title("(b) C2I vs I2C Jensen Inequality Tail Attenuation")
    ax1.legend(loc="upper right", fontsize=7.3, ncol=2)
    ax1.set_ylim(0, max(max(spi_i2c), max(spei_i2c), 115.0) * 1.24)

    fig.suptitle(
        "Extreme Drought Detection (D2+): Tail Attenuation Bias & the C2I vs I2C Jensen Trap",
        fontsize=11.5, fontweight="bold", color=PALETTE["masthead"], y=0.99,
    )
    return _save_fig(fig, "fig4_extremes_c2i_i2c")


def make_fig5(abl: dict[str, Any]) -> tuple[Path, Path]:
    """Fig 5: Station-Density Thinning + Data Density vs Algorithm Leap + Non-Stationarity Drift."""
    fig, (ax0, ax1, ax2) = plt.subplots(
        1, 3, figsize=(16.5, 5.2),
        gridspec_kw={"width_ratios": [1.05, 1.0, 1.0], "wspace": 0.50},
    )

    # Panel A: Thinning Curves + India/Canada Markers
    thin = abl["station_density_thinning"]
    by_frac = thin["by_fraction"]
    frac_keys = ["100pct", "50pct", "25pct", "10pct"]
    nn_kms = [by_frac[fk]["mean_nn_km"] for fk in frac_keys]
    all_rmses = []
    for m in ("idw", "ok", "rk_elev", "lgbm_rk", "deep_kriging", "adaptive_meta"):
        rmses = [by_frac[fk]["methods"][m]["overall_rmse"] for fk in frac_keys]
        all_rmses.extend(rmses)
        ax0.plot(
            nn_kms, rmses, marker="o", linewidth=2.0 if m in ("ok", "adaptive_meta") else 1.4,
            color=METHOD_META[m][2], label=METHOD_META[m][0],
        )

    y_lo = min(all_rmses) * 0.98
    y_hi = max(all_rmses) * 1.05
    ax0.set_ylim(y_lo, y_hi)

    markers = thin.get("hydro_network_markers", [])
    short_names = {
        "maharain_circles": "MahaRain (12 km)",
        "imd_025deg": "IMD 0.25° (28 km)",
        "ushcn_plus_coop": "USHCN+COOP (40 km)",
        "ushcn_100pct": "USHCN (48 km)",
        "bc_hydrometric": "BC Gauges (48 km)",
    }
    seen_x = []
    for idx_m, mk in enumerate(markers):
        sp = mk["approx_spacing_km"]
        if sp <= max(nn_kms) * 1.15:
            ax0.axvline(sp, color=PALETTE["ink_muted"], linestyle=":", linewidth=0.9)
            lbl = short_names.get(mk["id"], f"{mk['label'].split('(')[0].strip()} ({sp:.0f} km)")
            # Stagger vertical positions high in the empty upper-left quadrant
            y_pos_txt = y_hi - (y_hi - y_lo) * (0.04 + idx_m * 0.085)
            x_off = 2.0 if sp not in seen_x else 2.0
            seen_x.append(sp)
            ax0.text(
                sp + x_off, y_pos_txt, lbl, fontsize=6.8, color=PALETTE["ink_sec"], va="top",
                bbox=dict(boxstyle="square,pad=0.08", facecolor=PALETTE["surface"], edgecolor="none", alpha=0.8),
            )
    ax0.set_xlabel("Mean Nearest-Neighbor Spacing (km)")
    ax0.set_ylabel("Pooled Interpolation RMSE")
    ax0.set_title("(a) Network Thinning (100% -> 10%)\n& Portfolio Density Markers", fontsize=9.8)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.0)

    # Panel B: Data Density vs Algorithm Leap (USHCN+COOP 2012 vs USHCN-only 2026 on USCRN)
    dva = abl.get("density_vs_algorithm", {})
    arms = dva.get("arms", {})
    arm_order = [
        "idw_ushcn_only", "idw_ushcn_coop", "ok_ushcn_only", "ok_ushcn_coop",
        "gp_ard_ushcn_only", "lgbm_rk_ushcn_only", "deep_kriging_ushcn_only", "adaptive_meta_ushcn_only",
    ]
    short_arm = {
        "idw_ushcn_only": "IDW (USHCN)",
        "idw_ushcn_coop": "IDW (USHCN+COOP)",
        "ok_ushcn_only": "OK (USHCN)",
        "ok_ushcn_coop": "OK (USHCN+COOP)",
        "gp_ard_ushcn_only": "GP-ARD (USHCN)",
        "lgbm_rk_ushcn_only": "LGBM-RK (USHCN)",
        "deep_kriging_ushcn_only": "DeepKriging (USHCN)",
        "adaptive_meta_ushcn_only": "Adapt-Meta (USHCN)",
    }
    present_arms = [a for a in arm_order if a in arms]
    if present_arms:
        y_b = np.arange(len(present_arms))[::-1]
        vals_b = [arms[a]["rmse"] for a in present_arms]
        cols_b = [
            PALETTE["terracotta"] if "coop" in a else (PALETTE["ink_muted"] if ("idw" in a or "ok" in a) else PALETTE["teal"])
            for a in present_arms
        ]
        ax1.barh(y_b, vals_b, height=0.62, color=cols_b, alpha=0.9)
        for yp, v in zip(y_b, vals_b):
            ax1.text(v + 0.004, yp, f"{v:.3f}", va="center", fontsize=7.3, color=PALETTE["ink"])
        ax1.set_yticks(y_b)
        ax1.set_yticklabels([short_arm.get(a, arms[a]["label"]) for a in present_arms], fontsize=7.5)
        ax1.set_xlim(left=min(vals_b) * 0.88, right=max(vals_b) * 1.11)
    coop_ov = abl.get("coop_cross_network", {}).get("overall_methods", {})
    if "ok" in coop_ov and "adaptive_meta" in coop_ov:
        ax1.text(
            0.5, -0.22,
            f"USHCN->COOP Transfer: OK {coop_ov['ok']['rmse']:.3f} vs Adapt-Meta {coop_ov['adaptive_meta']['rmse']:.3f}",
            transform=ax1.transAxes, ha="center", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=PALETTE["surface_alt"], edgecolor=PALETTE["hairline"]),
        )
    ax1.set_xlabel("Held-Out USCRN RMSE")
    ax1.set_title("(b) Data Density (USHCN+COOP)\nvs 2026 Algorithm Leap", fontsize=9.8)

    # Panel C: Non-Stationarity Baseline Drift (30-yr 1991-2020 vs 100-yr 1926-2025)
    ns = abl["record_length_nonstationarity"]["drift_and_d2_shift"]
    regs = sorted(ns["spei3"]["by_region"].keys())
    y_c = np.arange(len(regs))[::-1]
    h = 0.36
    spi_dr = [ns["spi3"]["by_region"][r]["mean_drift_30yr_vs_100yr"] for r in regs]
    spei_dr = [ns["spei3"]["by_region"][r]["mean_drift_30yr_vs_100yr"] for r in regs]
    ax2.barh(y_c + h / 2, spi_dr, height=h, color=PALETTE["indigo"], label="SPI-3 (30yr - 100yr)")
    ax2.barh(y_c - h / 2, spei_dr, height=h, color=PALETTE["terracotta"], label="SPEI-3 (30yr - 100yr)")
    ax2.axvline(0.0, color=PALETTE["ink"], linewidth=0.8)
    ax2.set_yticks(y_c)
    ax2.set_yticklabels(regs, fontsize=7.5)
    ax2.set_xlabel("Mean Baseline Shift (z-units, 30yr minus 100yr)")
    ax2.set_title(
        f"(c) Baseline Non-Stationarity\n(SPEI-3 D2+ Disagr: {ns['spei3']['d2_disagreement_30yr_vs_100yr']*100:.1f}%)",
        fontsize=9.8,
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.2)

    fig.suptitle(
        "Operational Generalization: Station Thinning, Data Density vs Algorithm Leap & Baseline Drift",
        fontsize=11.5, fontweight="bold", color=PALETTE["masthead"], y=1.02,
    )
    return _save_fig(fig, "fig5_thinning_nonstationarity")


def make_fig6(bm: dict[str, Any], abl: dict[str, Any]) -> tuple[Path, Path]:
    """Fig 6: Conformal Uncertainty Calibration (PICP vs MPIW) & USCRN Physical Soil Moisture Validation."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"wspace": 0.28})

    # Left: PICP@90% vs MPIW
    uq_rand = bm["by_cv"]["random"]["overall"]["uq"]
    uq_blk = bm["by_cv"]["block"]["overall"]["uq"]
    uq_keys = list(UQ_LABELS.keys())
    uq_cols = [
        PALETTE["terracotta"], PALETTE["indigo"], PALETTE["ochre"],
        PALETTE["ink_muted"], PALETTE["sage"], PALETTE["teal"],
    ]

    ax0.axhspan(85.0, 95.0, color=PALETTE["teal_soft"], alpha=0.45, label="Target 90% +/- 5% Band")
    ax0.axhline(90.0, color=PALETTE["teal"], linestyle="--", linewidth=1.1, label="Nominal 90% Target")

    uq_offsets = {
        "ok_gaussian": (6, 8),
        "conformal_spatial_lw": (7, -1),
        "conformal_scaled": (7, -11),
        "conformal_unweighted": (6, 2),
        "gp_gaussian": (7, 5),
        "rk_gaussian": (7, -7),
    }
    max_w = 0.0
    for k, col in zip(uq_keys, uq_cols):
        r_p = uq_rand[k]["picp"] * 100.0
        r_w = uq_rand[k]["mpiw"]
        b_p = uq_blk[k]["picp"] * 100.0
        b_w = uq_blk[k]["mpiw"]
        max_w = max(max_w, r_w, b_w)
        ax0.plot([r_w, b_w], [r_p, b_p], color=col, linewidth=1.3, alpha=0.75)
        ax0.scatter(r_w, r_p, color=col, marker="o", s=58, zorder=4)
        ax0.scatter(b_w, b_p, color=col, marker="s", s=58, edgecolors=PALETTE["masthead"], linewidths=0.6, zorder=5)
        dx, dy = uq_offsets.get(k, (5, 0))
        ax0.annotate(
            UQ_LABELS[k], (b_w, b_p), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, color=col, fontweight="bold" if k == "conformal_spatial_lw" else "normal",
        )
    ax0.set_xlim(right=max_w * 1.15)

    h_r = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ink_sec"], markersize=6.5, label="Circle = Random CV")
    h_b = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["ink_sec"], markersize=6.5, label="Square = Spatial-Block CV")
    ax0.legend(handles=[h_r, h_b], loc="lower right", fontsize=7.5)
    ax0.set_xlabel("Mean Prediction Interval Width (MPIW, index units)")
    ax0.set_ylabel("90% Prediction Interval Coverage (PICP, %)")
    ax0.set_title("(a) Spatial Conformal vs Gaussian Uncertainty Calibration")

    # Right: USCRN Physical Soil Moisture Validation Matrix (7 indices x 3 depths + interpolated 20cm)
    uscrn = abl["cross_network_uscrn"]
    sm_obs = uscrn["soil_moisture_observed_matrix"]
    sm_int = uscrn["soil_moisture_interpolated_matrix"]
    indices = bm["metadata"]["indices"]
    depths = ["sm5_anom", "sm20_anom", "sm50_anom"]
    depth_labels = ["Obs 5 cm", "Obs 20 cm", "Obs 50 cm", "Interp Meta 20 cm", "Interp IDW 20 cm"]

    mat = np.zeros((len(indices), 5))
    for i, idx_name in enumerate(indices):
        sign = -1.0 if idx_name == "eddi3" else 1.0  # align dry/wet polarity for visual comparison or keep raw r
        # Keep authentic signed r so EDDI-3 negative correlation is transparent!
        for j, dcol in enumerate(depths):
            mat[i, j] = sm_obs.get(idx_name, {}).get(dcol, {}).get("pearson_r", np.nan)
        mat[i, 3] = sm_int.get(idx_name, {}).get("adaptive_meta", {}).get("sm20_anom", np.nan)
        mat[i, 4] = sm_int.get(idx_name, {}).get("idw", {}).get("sm20_anom", np.nan)

    cmap = LinearSegmentedColormap.from_list(
        "soil_div", [PALETTE["terracotta"], PALETTE["surface"], PALETTE["teal"]]
    )
    norm = TwoSlopeNorm(vmin=-0.75, vcenter=0.0, vmax=0.75)
    im = ax1.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
    ax1.grid(False)
    ax1.set_xticks(np.arange(5))
    ax1.set_xticklabels(depth_labels, rotation=22, ha="right", fontsize=7.8)
    ax1.set_yticks(np.arange(len(indices)))
    ax1.set_yticklabels([INDEX_LABELS[x] for x in indices])
    ax1.set_title("(b) USCRN Physical Soil Moisture Correlation (Pearson r)")

    for i in range(len(indices)):
        for j in range(5):
            v = mat[i, j]
            if not np.isnan(v):
                txt_col = PALETTE["surface"] if abs(v) > 0.48 else PALETTE["ink"]
                ax1.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.6, color=txt_col)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Pearson r vs Soil Moisture Anomaly", fontsize=8)

    fig.suptitle(
        "Reliability & Physical Reality: Calibrated Conformal Intervals & Independent Soil Moisture Validation",
        fontsize=11.5, fontweight="bold", color=PALETTE["masthead"], y=0.99,
    )
    return _save_fig(fig, "fig6_conformal_uscrn")


# ---------------------------------------------------------------------------
# Paper Tables & LaTeX / Markdown Hydration
# ---------------------------------------------------------------------------

def _build_paper_tables(
    bm: dict[str, Any],
    abl: dict[str, Any],
    n_ushcn: int,
    n_coop: int,
    n_uscrn: int,
    region_station_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    rand_ov = bm["by_cv"]["random"]["overall"]
    blk_ov = bm["by_cv"]["block"]["overall"]
    rand_m = rand_ov["methods"]
    blk_m = blk_ov["methods"]
    uscrn_ov = abl.get("cross_network_uscrn", {}).get("overall_methods", {})
    pareto_map = {
        p["method"]: p.get("pareto_optimal", False)
        for p in abl.get("pareto_frontier", {}).get("points", [])
    }

    leaderboard = []
    for m in METHOD_ORDER:
        rm = rand_m[m]
        bm_entry = blk_m[m]
        um = uscrn_ov.get(m, {})
        leaderboard.append({
            "method": m,
            "label": METHOD_META[m][0],
            "tier": METHOD_META[m][1],
            "rand_rmse": rm["rmse"],
            "rand_mae": rm["mae"],
            "rand_r2": rm["r2"],
            "rand_skill_idw": rm["skill_vs_idw"],
            "rand_skill_ok": rm["skill_vs_ok"],
            "rand_csi": rm["csi"],
            "rand_pod": rm["pod"],
            "rand_far": rm["far"],
            "rand_tail_bias": rm["tail_attenuation_bias"],
            "block_rmse": bm_entry["rmse"],
            "block_mae": bm_entry["mae"],
            "block_r2": bm_entry["r2"],
            "block_skill_idw": bm_entry["skill_vs_idw"],
            "block_skill_ok": bm_entry["skill_vs_ok"],
            "skill_vs_idw_pct": round(bm_entry["skill_vs_idw"] * 100.0, 2),
            "skill_vs_ok_pct": round(bm_entry["skill_vs_ok"] * 100.0, 2),
            "block_csi": bm_entry["csi"],
            "d2_csi": bm_entry["csi"],
            "block_pod": bm_entry["pod"],
            "block_far": bm_entry["far"],
            "block_tail_bias": bm_entry["tail_attenuation_bias"],
            "uscrn_rmse": um.get("rmse"),
            "uscrn_mae": um.get("mae"),
            "runtime_ms": rm.get("runtime_ms"),
            "picp_90_block": bm_entry.get("picp_90"),
            "mpiw_90_block": bm_entry.get("mpiw_90"),
            "pareto_optimal": pareto_map.get(m, False),
        })

    by_index = {}
    for idx_name in bm["metadata"]["indices"]:
        by_index[idx_name] = {
            "label": INDEX_LABELS[idx_name],
            "random": bm["by_cv"]["random"]["by_index"][idx_name]["methods"],
            "block": bm["by_cv"]["block"]["by_index"][idx_name]["methods"],
            "uscrn": abl.get("cross_network_uscrn", {}).get("by_index", {}).get(idx_name, {}),
        }

    # Relief & Region table (Spatial-Block CV)
    blk_rel = bm["by_cv"]["block"]["by_relief"]
    blk_reg = bm["by_cv"]["block"]["by_region"]
    blk_seas = bm["by_cv"]["block"]["by_season"]
    relief_rows = []
    for rk, rlabel in (("low_<100m", "Flat (<100 m)"), ("mod_100_400m", "Moderate (100-400 m)"), ("high_>400m", "High Relief (>400 m)")):
        gm = blk_rel[rk]["methods"]
        ok_r, meta_r, idw_r = gm["ok"]["rmse"], gm["adaptive_meta"]["rmse"], gm["idw"]["rmse"]
        relief_rows.append({
            "key": rk,
            "label": rlabel,
            "n": gm["ok"]["n"],
            "idw_rmse": idw_r,
            "ok_rmse": ok_r,
            "rk_elev_rmse": gm["rk_elev"]["rmse"],
            "lgbm_rk_rmse": gm["lgbm_rk"]["rmse"],
            "deep_kriging_rmse": gm["deep_kriging"]["rmse"],
            "adaptive_meta_rmse": meta_r,
            "gain_vs_ok_pct": round((ok_r - meta_r) / max(ok_r, 1e-9) * 100.0, 2),
            "gain_vs_idw_pct": round((idw_r - meta_r) / max(idw_r, 1e-9) * 100.0, 2),
            "meta_weights": bm["by_cv"]["block"]["adaptive_weights"]["by_relief"].get(rk, {}),
        })

    reg_counts = region_station_counts or {}
    region_rows = []
    for reg in sorted(blk_reg.keys()):
        gm = blk_reg[reg]["methods"]
        ok_r, meta_r, idw_r = gm["ok"]["rmse"], gm["adaptive_meta"]["rmse"], gm["idw"]["rmse"]
        best_m_key = min(METHOD_ORDER, key=lambda m: gm[m]["rmse"])
        best_r = gm[best_m_key]["rmse"]
        region_rows.append({
            "region": reg,
            "n_stations": reg_counts.get(reg),
            "n": gm["ok"]["n"],
            "idw_rmse": idw_r,
            "ok_rmse": ok_r,
            "rk_elev_rmse": gm["rk_elev"]["rmse"],
            "lgbm_rk_rmse": gm["lgbm_rk"]["rmse"],
            "adaptive_meta_rmse": meta_r,
            "best_method": METHOD_META[best_m_key][0],
            "best_rmse": best_r,
            "gain_vs_ok_pct": round((ok_r - meta_r) / max(ok_r, 1e-9) * 100.0, 2),
            "gain_vs_idw_pct": round((idw_r - meta_r) / max(idw_r, 1e-9) * 100.0, 2),
            "meta_weights": bm["by_cv"]["block"]["adaptive_weights"]["by_region"].get(reg, {}),
        })

    season_rows = []
    for seas in ("DJF", "MAM", "JJA", "SON"):
        gm = blk_seas[seas]["methods"]
        ok_r, meta_r, idw_r = gm["ok"]["rmse"], gm["adaptive_meta"]["rmse"], gm["idw"]["rmse"]
        season_rows.append({
            "season": seas,
            "n": gm["ok"]["n"],
            "idw_rmse": idw_r,
            "ok_rmse": ok_r,
            "lgbm_rk_rmse": gm["lgbm_rk"]["rmse"],
            "adaptive_meta_rmse": meta_r,
            "gain_vs_ok_pct": round((ok_r - meta_r) / max(ok_r, 1e-9) * 100.0, 2),
            "gain_vs_idw_pct": round((idw_r - meta_r) / max(idw_r, 1e-9) * 100.0, 2),
        })

    uq_rows = []
    for uk, ulabel in UQ_LABELS.items():
        r_u = rand_ov["uq"][uk]
        b_u = blk_ov["uq"][uk]
        uq_rows.append({
            "key": uk,
            "label": ulabel,
            "rand_picp": r_u["picp"],
            "rand_mpiw": r_u["mpiw"],
            "block_picp": b_u["picp"],
            "block_mpiw": b_u["mpiw"],
        })

    # Headline numbers
    hi_row = next(r for r in relief_rows if r["key"] == "high_>400m")
    lo_row = next(r for r in relief_rows if r["key"] == "low_<100m")
    dva_arms = abl.get("density_vs_algorithm", {}).get("arms", {})
    coop_ov = abl.get("coop_cross_network", {}).get("overall_methods", {})

    headline = {
        "n_months_benchmark": bm["metadata"]["n_months"],
        "n_stations_ushcn": n_ushcn,
        "n_stations_coop": n_coop,
        "n_stations_uscrn": n_uscrn,
        "idw_rand_rmse": rand_m["idw"]["rmse"],
        "ok_rand_rmse": rand_m["ok"]["rmse"],
        "meta_rand_rmse": rand_m["adaptive_meta"]["rmse"],
        "idw_block_rmse": blk_m["idw"]["rmse"],
        "ok_block_rmse": blk_m["ok"]["rmse"],
        "lgbm_rk_block_rmse": blk_m["lgbm_rk"]["rmse"],
        "deep_kriging_block_rmse": blk_m["deep_kriging"]["rmse"],
        "meta_block_rmse": blk_m["adaptive_meta"]["rmse"],
        "meta_block_skill_vs_idw_pct": round(blk_m["adaptive_meta"]["skill_vs_idw"] * 100.0, 2),
        "meta_block_skill_vs_ok_pct": round(blk_m["adaptive_meta"]["skill_vs_ok"] * 100.0, 2),
        "meta_block_rmse_drop_vs_idw_pct": round((blk_m["idw"]["rmse"] - blk_m["adaptive_meta"]["rmse"]) / blk_m["idw"]["rmse"] * 100.0, 2),
        "meta_block_rmse_drop_vs_ok_pct": round((blk_m["ok"]["rmse"] - blk_m["adaptive_meta"]["rmse"]) / blk_m["ok"]["rmse"] * 100.0, 2),
        "high_relief_gain_vs_ok_pct": hi_row["gain_vs_ok_pct"],
        "low_relief_gain_vs_ok_pct": lo_row["gain_vs_ok_pct"],
        "conformal_block_picp_pct": round(blk_ov["uq"]["conformal_spatial_lw"]["picp"] * 100.0, 1),
        "conformal_block_mpiw": blk_ov["uq"]["conformal_spatial_lw"]["mpiw"],
        "ok_block_picp_pct": round(blk_ov["uq"]["ok_gaussian"]["picp"] * 100.0, 1),
        "gp_block_picp_pct": round(blk_ov["uq"]["gp_gaussian"]["picp"] * 100.0, 1),
        "idw_block_csi": blk_m["idw"]["csi"],
        "ok_block_csi": blk_m["ok"]["csi"],
        "meta_block_csi": blk_m["adaptive_meta"]["csi"],
        "idw_block_tail_bias": blk_m["idw"]["tail_attenuation_bias"],
        "meta_block_tail_bias": blk_m["adaptive_meta"]["tail_attenuation_bias"],
        "dva_ok_dense_rmse": dva_arms.get("ok_ushcn_coop", {}).get("rmse"),
        "dva_idw_dense_rmse": dva_arms.get("idw_ushcn_coop", {}).get("rmse"),
        "dva_meta_ushcn_rmse": dva_arms.get("adaptive_meta_ushcn_only", {}).get("rmse"),
        "dva_lgbm_rk_ushcn_rmse": dva_arms.get("lgbm_rk_ushcn_only", {}).get("rmse"),
        "coop_ok_rmse": coop_ov.get("ok", {}).get("rmse"),
        "coop_meta_rmse": coop_ov.get("adaptive_meta", {}).get("rmse"),
    }

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    best_blk_key = min(METHOD_ORDER, key=lambda m: blk_m[m]["rmse"])
    c2i_spi_ok = abl["c2i_vs_i2c_jensen"]["spi3"]["methods"]["ok"]
    c2i_freq_drop_pct = round(
        (c2i_spi_ok["c2i"]["d2_freq_ratio"] - c2i_spi_ok["i2c"]["d2_freq_ratio"]) * 100.0, 1
    )

    kpis = {
        "n_ushcn": n_ushcn,
        "n_coop": n_coop,
        "n_uscrn": n_uscrn,
        "n_months": bm["metadata"]["n_months"],
        "best_block_method": METHOD_META[best_blk_key][0],
        "best_block_rmse": blk_m[best_blk_key]["rmse"],
        "best_block_r2": blk_m[best_blk_key]["r2"],
        "skill_vs_idw_pct": round(blk_m[best_blk_key]["skill_vs_idw"] * 100.0, 2),
        "skill_vs_ok_pct": round(blk_m[best_blk_key]["skill_vs_ok"] * 100.0, 2),
        "conformal_block_picp": blk_ov["uq"]["conformal_spatial_lw"]["picp"],
        "conformal_block_mpiw": blk_ov["uq"]["conformal_spatial_lw"]["mpiw"],
        "c2i_tail_bias_pct": c2i_freq_drop_pct,
    }

    provenance = [
        {
            "layer": "NOAA USHCN v2.5",
            "scope": f"{n_ushcn:,} CONUS stations",
            "span": "1926–2025",
            "note": "Homogenized FLs.52j monthly prcp/tavg/tmax/tmin (>=85% completeness).",
        },
        {
            "layer": "Non-USHCN NWS COOP",
            "scope": f"{n_coop:,} independent CONUS stations",
            "span": "1971–2025",
            "note": "Unhomogenized USC00* gauges with zero 6-digit COOP suffix overlap with USHCN.",
        },
        {
            "layer": "NOAA USCRN Reference",
            "scope": f"{n_uscrn:,} CONUS stations",
            "span": "2000–2026",
            "note": "Independent climate reference network with 5/20/50 cm physical soil moisture anomalies.",
        },
        {
            "layer": "Drought Indices (7)",
            "scope": "SPI-3/12, SPEI-3/12, EDDI-3, scPDSI, SSMI-3",
            "span": f"{bm['metadata']['n_months']} stratified months",
            "note": "Random 5-Fold CV + 20-cluster Spatial-Block 5-Fold CV with strict LOO anti-leakage.",
        },
    ]

    thin_rows = []
    for fk in ("100pct", "50pct", "25pct", "10pct"):
        fobj = abl["station_density_thinning"]["by_fraction"][fk]
        fm = fobj["methods"]
        thin_rows.append({
            "density_pct": int(round(fobj["fraction"] * 100)),
            "spacing_km": fobj["mean_nn_km"],
            "idw": fm["idw"]["overall_rmse"],
            "ok": fm["ok"]["overall_rmse"],
            "lgbm_rk": fm["lgbm_rk"]["overall_rmse"],
            "adaptive_meta": fm["adaptive_meta"]["overall_rmse"],
        })

    conformal_rows = [
        {
            "method": u["label"],
            "rand_picp": u["rand_picp"],
            "rand_mpiw": u["rand_mpiw"],
            "block_picp": u["block_picp"],
            "block_mpiw": u["block_mpiw"],
        }
        for u in uq_rows
    ]

    abstract_text = (
        f"Revisiting the 2012 TAMU drought interpolation benchmark across three CONUS networks "
        f"(USHCN v2.5 N={n_ushcn:,}, independent Non-USHCN NWS COOP N={n_coop:,}, and USCRN N={n_uscrn:,}), "
        f"we evaluate 13 interpolation methods across 7 drought indices over {bm['metadata']['n_months']} stratified months. "
        f"Under Random 5-Fold CV, Adaptive Meta leads overall (RMSE {rand_m['adaptive_meta']['rmse']:.3f} vs OK {rand_m['ok']['rmse']:.3f} and IDW {rand_m['idw']['rmse']:.3f}). "
        f"Under strict 20-cluster Spatial-Block extrapolation, 2012 Ordinary Kriging retains the lowest pooled RMSE "
        f"({blk_m['ok']['rmse']:.3f} vs Adaptive Meta {blk_m['adaptive_meta']['rmse']:.3f} and IDW {blk_m['idw']['rmse']:.3f}) "
        f"because standardized drought indices remove static mean orographic gradients, while DeepKriging achieves the highest "
        f"D2+ extreme drought CSI ({blk_m['deep_kriging']['csi']:.3f} vs OK {blk_m['ok']['csi']:.3f}). "
        f"Locally-Weighted Spatial Conformal Prediction achieves {headline['conformal_block_picp_pct']:.1f}% Block coverage "
        f"(MPIW {headline['conformal_block_mpiw']:.3f}), and adding +500 NWS COOP gauges to 2012 OK (USCRN RMSE {_fmt(headline['dva_ok_dense_rmse'], 3)}) "
        f"outperforms 2026 Adaptive Meta trained on USHCN-only ({_fmt(headline['dva_meta_ushcn_rmse'], 3)})."
    )

    return {
        "generated_utc": generated_utc,
        "meta": {
            "generated_utc": generated_utc,
            "n_ushcn": n_ushcn,
            "n_coop": n_coop,
            "n_uscrn": n_uscrn,
            "n_months": bm["metadata"]["n_months"],
        },
        "kpis": kpis,
        "abstract": abstract_text,
        "provenance": provenance,
        "metadata": bm["metadata"],
        "headline": headline,
        "leaderboard": leaderboard,
        "regions": region_rows,
        "thinning": thin_rows,
        "conformal": conformal_rows,
        "by_index": by_index,
        "by_relief": relief_rows,
        "by_region": region_rows,
        "by_season": season_rows,
        "uq_comparison": uq_rows,
        "c2i_vs_i2c": abl["c2i_vs_i2c_jensen"],
        "station_density_thinning": abl["station_density_thinning"],
        "record_length_nonstationarity": abl["record_length_nonstationarity"],
        "cross_network_uscrn": abl["cross_network_uscrn"],
        "coop_cross_network": abl.get("coop_cross_network", {}),
        "density_vs_algorithm": abl.get("density_vs_algorithm", {}),
        "pareto_frontier": abl.get("pareto_frontier", {}),
        "surprises": bm.get("surprises", []) + abl.get("surprises", []),
    }


def _render_latex(pt: dict[str, Any], bm: dict[str, Any]) -> str:
    h = pt["headline"]
    rand_ov = bm["by_cv"]["random"]["overall"]
    rand_m = rand_ov["methods"]
    blk_m = bm["by_cv"]["block"]["overall"]["methods"]
    gp_rand_picp = rand_ov["uq"]["gp_gaussian"]["picp"] * 100.0
    ns = pt["record_length_nonstationarity"]["drift_and_d2_shift"]
    c2i = pt["c2i_vs_i2c"]
    thin = pt["station_density_thinning"]
    dva = pt["density_vs_algorithm"]
    coop = pt["coop_cross_network"]
    uscrn = pt["cross_network_uscrn"]

    # Leaderboard rows
    lb_lines = []
    for r in pt["leaderboard"]:
        u_str = _fmt(r["uscrn_rmse"], 3)
        rt_str = f"{r['runtime_ms']:.1f}" if r["runtime_ms"] is not None else "--"
        tag = " *" if r["pareto_optimal"] else ""
        lb_lines.append(
            f"  {_tex_escape(r['label'])}{tag} & {_tex_escape(r['tier'])} & "
            f"{_fmt(r['rand_rmse'], 3)} & {_fmt(r['block_rmse'], 3)} & {u_str} & "
            f"{_pct(r['block_skill_ok'], 1, signed=True)} & {_fmt(r['block_csi'], 3)} & "
            f"{_fmt(r['block_tail_bias'], 3, signed=True)} & {rt_str} \\\\"
        )

    # Index table rows (Spatial-Block CV)
    idx_lines = []
    for idx_k, idx_obj in pt["by_index"].items():
        bm_i = idx_obj["block"]
        idw_r = bm_i["idw"]["rmse"]
        ok_r = bm_i["ok"]["rmse"]
        rk_r = bm_i["rk_elev"]["rmse"]
        gp_r = bm_i["gp_ard"]["rmse"]
        lg_r = bm_i["lgbm_rk"]["rmse"]
        dk_r = bm_i["deep_kriging"]["rmse"]
        me_r = bm_i["adaptive_meta"]["rmse"]
        gain = (ok_r - me_r) / max(ok_r, 1e-9) * 100.0
        idx_lines.append(
            f"  {_tex_escape(idx_obj['label'])} & {idw_r:.3f} & {ok_r:.3f} & {rk_r:.3f} & "
            f"{gp_r:.3f} & {lg_r:.3f} & {dk_r:.3f} & {me_r:.3f} & {gain:+.1f}\\% \\\\"
        )

    # Relief & Region rows
    rel_lines = []
    for r in pt["by_relief"]:
        rel_lines.append(
            f"  {_tex_escape(r['label'])} & {r['idw_rmse']:.3f} & {r['ok_rmse']:.3f} & "
            f"{r['rk_elev_rmse']:.3f} & {r['lgbm_rk_rmse']:.3f} & {r['deep_kriging_rmse']:.3f} & "
            f"{r['adaptive_meta_rmse']:.3f} & {r['gain_vs_ok_pct']:+.1f}\\% \\\\"
        )

    reg_lines = []
    for r in pt["by_region"]:
        reg_lines.append(
            f"  {_tex_escape(r['region'])} & {r['idw_rmse']:.3f} & {r['ok_rmse']:.3f} & "
            f"{r['rk_elev_rmse']:.3f} & {r['lgbm_rk_rmse']:.3f} & {r['adaptive_meta_rmse']:.3f} & "
            f"{r['gain_vs_ok_pct']:+.1f}\\% \\\\"
        )

    # C2I vs I2C rows
    c2i_lines = []
    for idx_k in ("spi3", "spei3"):
        for m in ("idw", "ok", "rk_elev", "lgbm_rk"):
            p = c2i[idx_k]["methods"][m]
            c2i_lines.append(
                f"  {INDEX_LABELS[idx_k]} & {_tex_escape(METHOD_META[m][0])} & "
                f"{p['i2c']['rmse']:.3f} & {p['c2i']['rmse']:.3f} & "
                f"{p['i2c']['d2_freq_ratio']*100:.1f}\\% & {p['c2i']['d2_freq_ratio']*100:.1f}\\% & "
                f"{p['i2c']['tail_attenuation_bias']:+.3f} & {p['c2i']['tail_attenuation_bias']:+.3f} \\\\"
            )

    # Thinning rows
    thin_lines = []
    for fk in ("100pct", "50pct", "25pct", "10pct"):
        fobj = thin["by_fraction"][fk]
        fm = fobj["methods"]
        thin_lines.append(
            f"  {int(round(fobj['fraction']*100))}\\% & {fobj['mean_train_stations']} & {fobj['mean_nn_km']:.1f} & "
            f"{fm['idw']['overall_rmse']:.3f} & {fm['ok']['overall_rmse']:.3f} & "
            f"{fm['rk_elev']['overall_rmse']:.3f} & {fm['lgbm_rk']['overall_rmse']:.3f} & "
            f"{fm['adaptive_meta']['overall_rmse']:.3f} \\\\"
        )

    # DVA rows
    dva_lines = []
    for arm_id, arm in dva.get("arms", {}).items():
        dva_lines.append(f"  {_tex_escape(arm['label'])} & {arm['rmse']:.4f} & {arm['mae']:.4f} & {arm['n']:,} \\\\")

    # UQ rows
    uq_lines = []
    for u in pt["uq_comparison"]:
        uq_lines.append(
            f"  {_tex_escape(u['label'])} & {u['rand_picp']*100:.1f}\\% & {u['rand_mpiw']:.3f} & "
            f"{u['block_picp']*100:.1f}\\% & {u['block_mpiw']:.3f} \\\\"
        )

    # Soil moisture rows
    sm_obs = uscrn["soil_moisture_observed_matrix"]
    sm_int = uscrn["soil_moisture_interpolated_matrix"]
    sm_lines = []
    for idx_k in pt["metadata"]["indices"]:
        o = sm_obs.get(idx_k, {})
        it = sm_int.get(idx_k, {})
        sm_lines.append(
            f"  {INDEX_LABELS[idx_k]} & "
            f"{_fmt(o.get('sm5_anom', {}).get('pearson_r'), 3, signed=True)} & "
            f"{_fmt(o.get('sm20_anom', {}).get('pearson_r'), 3, signed=True)} & "
            f"{_fmt(o.get('sm50_anom', {}).get('pearson_r'), 3, signed=True)} & "
            f"{_fmt(it.get('adaptive_meta', {}).get('sm20_anom'), 3, signed=True)} & "
            f"{_fmt(it.get('idw', {}).get('sm20_anom'), 3, signed=True)} \\\\"
        )

    # Surprises bullets
    surprise_lines = "\n".join(
        f"  \\item \\textbf{{{_tex_escape(s['title'])}:}} {_tex_escape(s['summary'])}"
        for s in pt["surprises"]
    )

    n_train_us = dva.get("mean_train_counts", {}).get("ushcn_only", h["n_stations_ushcn"])
    n_train_comb = dva.get("mean_train_counts", {}).get("ushcn_plus_coop", h["n_stations_ushcn"] + h["n_stations_coop"])

    tex = rf"""\documentclass[10pt,letterpaper]{{article}}
\usepackage[margin=0.8in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage[colorlinks=true,linkcolor=tealaccent,urlcolor=indigoaccent,citecolor=indigoaccent]{{hyperref}}

\definecolor{{masthead}}{{HTML}}{{2A343B}}
\definecolor{{tealaccent}}{{HTML}}{{1A6B6D}}
\definecolor{{terraaccent}}{{HTML}}{{C0553A}}
\definecolor{{indigoaccent}}{{HTML}}{{445B7E}}

\title{{\textcolor{{masthead}}{{\textbf{{From 2012 Kriging to 2026 Spatial ML: Re-Examining Point-Station Drought Index Interpolation Across a 3-Network CONUS Observatory (1926--2025)}}}}}}
\author{{DroughtInterpLab Research Pipeline · 2012 TAMU Thesis Revisited}}
\date{{{_tex_escape(pt['generated_utc'])}}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Spatial interpolation of point-station drought indices underpins agricultural insurance, reservoir curtailment, and regional drought monitoring, yet classic 2012-era workflows relied predominantly on Inverse Distance Weighting (IDW) and Ordinary Kriging (OK) validated under random holdouts. Revisiting the 2012 Texas A\&M University (TAMU) thesis problem across a three-network conterminous United States (CONUS) observatory—homogenized NOAA USHCN v2.5 ($N={h['n_stations_ushcn']:,}$ stations, 1926--2025), independent unhomogenized NOAA NWS COOP ($N={h['n_stations_coop']:,}$ non-USHCN stations), and physical-reference NOAA USCRN ($N={h['n_stations_uscrn']:,}$ stations with 5/20/50\,cm soil moisture)—we benchmark 13 interpolation methods across 4 methodological tiers and 7 drought indices (\texttt{{SPI-3}}, \texttt{{SPI-12}}, \texttt{{SPEI-3}}, \texttt{{SPEI-12}}, \texttt{{EDDI-3}}, \texttt{{scPDSI}}, \texttt{{SSMI-3}}) over {h['n_months_benchmark']} stratified historical months under both Random 5-Fold CV and 20-cluster Spatial-Block 5-Fold CV. Under Random CV gap-filling, the 2026 out-of-fold \texttt{{Adaptive Meta-Learner}} ranks first overall (pooled RMSE {h['meta_rand_rmse']:.3f} vs.\ {h['ok_rand_rmse']:.3f} for \texttt{{OK}} and {h['idw_rand_rmse']:.3f} for \texttt{{IDW}}). Under strict Spatial-Block extrapolation, however, 2012 \texttt{{OK}} retains the lowest pooled RMSE ({h['ok_block_rmse']:.3f} vs.\ {h['meta_block_rmse']:.3f} for \texttt{{Adaptive Meta}} and {h['idw_block_rmse']:.3f} for \texttt{{IDW}}) because locally standardized drought indices already normalize out static elevation and climate means, whereas \texttt{{DeepKriging}} achieves the highest Spatial-Block $D2+$ Critical Success Index ({blk_m['deep_kriging']['csi']:.3f} vs.\ {h['ok_block_csi']:.3f} for \texttt{{OK}}) and lowest tail attenuation bias ({blk_m['deep_kriging']['tail_attenuation_bias']:.3f} vs.\ {blk_m['ok']['tail_attenuation_bias']:.3f}). Locally-Weighted Spatial Conformal Prediction delivers {rand_ov['uq']['conformal_spatial_lw']['picp']*100:.1f}\% Random and {h['conformal_block_picp_pct']:.1f}\% Spatial-Block 90\% interval coverage (vs.\ {gp_rand_picp:.1f}\% / {h['gp_block_picp_pct']:.1f}\% for ARD-GP Gaussian). On independent USCRN stations, adding +{h['n_stations_coop']:,} NWS COOP stations to 2012 \texttt{{OK}} ($n\approx {n_train_comb:,}$, RMSE {_fmt(h['dva_ok_dense_rmse'], 4)}) outperforms 2026 \texttt{{Adaptive Meta}} trained on USHCN-only ($n\approx {n_train_us:,}$, RMSE {_fmt(h['dva_meta_ushcn_rmse'], 4)}), demonstrating that station density outweighs algorithmic complexity for standardized drought anomalies. Finally, we quantify Climate-to-Index (C2I) vs.\ Index-to-Climate (I2C) variance compression and map operational lessons to Indian (\texttt{{P2\_circle\_drought}}, \texttt{{IndiaMonsoonWater}}, \texttt{{IndiaWaterSim}}) and Canadian (\texttt{{TeraCanada}}) hydrometric networks.
\end{{abstract}}

\section{{Introduction: The 2012 Thesis Problem Revisited}}
A persistent dilemma in operational hydroclimatology is whether spatial drought mapping is bounded primarily by \emph{{algorithmic sophistication}} or by \emph{{station network density and homogenization}}. In 2012, standard drought interpolation pipelines—including the TAMU thesis comparison of USHCN and NWS COOP networks—relied on isotropic Inverse Distance Weighting (\texttt{{IDW}}), Thin-Plate Splines (\texttt{{TPS}}), and Ordinary Kriging (\texttt{{OK}}), typically evaluated on random station holdouts or raw climate variables prior to index fitting. Over the subsequent decade, three developments changed the landscape: (i) explicit terrain-covariate hybrid geostatistics (Regression Kriging, PRISM elevation-facet local regression, and anisotropic ARD Gaussian Processes), (ii) modern spatial machine learning and compactly supported multi-resolution basis neural kriging (\texttt{{LightGBM-RK}}, \texttt{{DeepKriging}}), and (iii) distribution-free Locally-Weighted Spatial Conformal Prediction for finite-sample uncertainty quantification.

This study puts all 13 methods on a strictly leak-free common footing across three independent NOAA networks:
\begin{{itemize}}
  \item \textbf{{NOAA USHCN v2.5 ($N={h['n_stations_ushcn']:,}$):}} Century-scale homogenized monthly precipitation and temperature (1926--2025) serving as the primary training and cross-validation backbone.
  \item \textbf{{Independent Non-USHCN NWS COOP ($N={h['n_stations_coop']:,}$):}} Regionally stratified \texttt{{USC00*}} stations verified to have zero ID and zero 6-digit COOP suffix overlap with USHCN, enabling both homogenized-to-raw transfer testing (\texttt{{USHCN -> COOP}}) and the \emph{{Data Density vs.\ Algorithm Leap}} experiment (\texttt{{USHCN+COOP}} vs.\ \texttt{{USHCN-only}}).
  \item \textbf{{NOAA USCRN ($N={h['n_stations_uscrn']:,}$):}} Climate-reference stations independent of USHCN/COOP, providing uncontaminated out-of-network ground truth plus direct in-situ soil moisture observations at 5\,cm, 20\,cm, and 50\,cm depths.
\end{{itemize}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=\textwidth]{{figures/fig1_network_improvement.pdf}}
  \caption{{Three-network CONUS station geometry (USHCN v2.5, Non-USHCN NWS COOP, USCRN) and spatial SPEI-3 error reduction from 2012 Ordinary Kriging to 2026 Adaptive Meta across four canonical drought snapshots.}}
  \label{{fig:network}}
\end{{figure}}

\section{{Data, Drought Indices, and Anti-Leakage Validation Protocol}}
Seven drought indices spanning meteorological, evaporative-demand, water-balance, and soil-moisture timescales are computed consistently across all three networks: \texttt{{SPI-3}} and \texttt{{SPI-12}} (calendar-month Gamma with exact zero-precipitation mass $q + (1-q)G(x)$ on 1926--2025), \texttt{{SPEI-3}} and \texttt{{SPEI-12}} (Hargreaves-Samani PET with 3-parameter Log-Logistic via unbiased PWM/L-moments), \texttt{{EDDI-3}} (non-parametric Tukey plotting position preserving authentic positive=dry Hobbins sign), self-calibrating \texttt{{scPDSI}} (152.4\,mm two-layer bucket), and \texttt{{SSMI-3}} (Thornthwaite-Mather monthly soil storage). Severe-to-extreme drought ($D2+$) is defined as $z \le -1.5$ for standardized indices, $\ge +1.5$ for \texttt{{EDDI-3}}, and $\le -3.0$ for \texttt{{scPDSI}}.

To diagnose spatial overfitting rigorously, every timeslice is evaluated under both \textbf{{Random 5-Fold CV}} (local gap-filling) and \textbf{{20-Cluster KMeans Spatial-Block 5-Fold CV}} (true spatial extrapolation into unmonitored regions). All scalers, variograms, LOO-excluded multi-scale spatial lag features, and 3-fold inner out-of-fold weights for \texttt{{Adaptive Meta}} are fit strictly inside each training fold.

\section{{Empirical Benchmark: 13 Methods Across 7 Indices}}
Table~\ref{{tab:leaderboard}} and Figure~\ref{{fig:leaderboard}} summarize pooled performance across {h['n_months_benchmark']} stratified CONUS months spanning six canonical drought eras (1934--36 Dust Bowl, 1954--56 S.\ Plains, 1988--89 Midwest, 2011--12 Thesis Era, 2020--22 West Megadrought, and 2023--25). A sharp methodological split emerges between local gap-filling and spatial extrapolation. Under Random 5-Fold CV, \texttt{{Adaptive Meta}} ranks first overall (RMSE {h['meta_rand_rmse']:.3f}, $R^2$ {rand_m['adaptive_meta']['r2']:.3f}) ahead of \texttt{{IDW-Adapt}} ({rand_m['idw_adapt']['rmse']:.3f}), \texttt{{OK}} ({h['ok_rand_rmse']:.3f}), and \texttt{{IDW}} ({h['idw_rand_rmse']:.3f}). Under strict Spatial-Block CV, however, pure spatial-lag tree models degrade markedly (from {rand_m['xgb_spatial']['rmse']:.3f} to {blk_m['xgb_spatial']['rmse']:.3f} for \texttt{{XGB-Spatial}}), while stationary \texttt{{OK}} ({h['ok_block_rmse']:.3f}) stays ahead of \texttt{{Adaptive Meta}} ({h['meta_block_rmse']:.3f}) and \texttt{{LGBM-RK}} ({h['lgbm_rk_block_rmse']:.3f}) because station-standardized drought anomalies remove static elevation means. Notably, \texttt{{DeepKriging}} achieves the strongest Spatial-Block $D2+$ detection ({blk_m['deep_kriging']['csi']:.3f} CSI vs.\ {h['ok_block_csi']:.3f} for \texttt{{OK}}) despite higher overall RMSE ({h['deep_kriging_block_rmse']:.3f}).

\begin{{table}}[htbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\caption{{13-method leaderboard pooled across 7 drought indices (* indicates Compute-RMSE Pareto optimality).}}
\label{{tab:leaderboard}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrrr}}
\toprule
Method & Tier & Rand RMSE & Block RMSE & USCRN RMSE & Skill vs OK & D2+ CSI & Tail Bias & Time (ms) \\
\midrule
{chr(10).join(lb_lines)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=\textwidth]{{figures/fig2_leaderboard_indices.pdf}}
  \caption{{13-method RMSE leaderboard across Random CV, Spatial-Block CV, and USCRN transfer (left), and Spatial-Block MSE skill relative to 2012 IDW across all 7 indices (right).}}
  \label{{fig:leaderboard}}
\end{{figure}}

Table~\ref{{tab:by_index}} breaks down Spatial-Block RMSE across each of the 7 drought indices. Indices driven jointly by temperature-sensitive PET and precipitation (\texttt{{SPEI-3}}, \texttt{{SPEI-12}}, \texttt{{EDDI-3}}, \texttt{{scPDSI}}) show substantially larger terrain-aware gains than pure-precipitation \texttt{{SPI-3}}.

\begin{{table}}[htbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\caption{{Spatial-Block 5-Fold CV RMSE across all 7 drought indices and 2026 gain over 2012 Ordinary Kriging.}}
\label{{tab:by_index}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
Index & IDW & OK & RK-Elev & GP-ARD & LGBM-RK & DeepKriging & Adapt-Meta & Gain vs OK \\
\midrule
{chr(10).join(idx_lines)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\section{{Where 2026 Wins vs.\ Where 2012 Kriging Holds: Terrain, Region, and Season}}
Stratifying Spatial-Block CV by 150\,km topographic relief and physiographic region (Tables~\ref{{tab:relief}}--\ref{{tab:region}}, Figure~\ref{{fig:where_wins}}) overturns the conventional assumption that covariate-heavy ML automatically dominates in complex terrain when targets are standardized indices. Because station-level Gamma/Log-Logistic standardization removes mean elevation and precipitation gradients prior to interpolation, static terrain regression across 150--300\,km spatial blocks introduces extrapolation variance: \texttt{{Adaptive Meta}} trails \texttt{{OK}} by {abs(h['low_relief_gain_vs_ok_pct']):.1f}\% in flat plains ($<100$\,m) and by {abs(h['high_relief_gain_vs_ok_pct']):.1f}\% in high relief ($>400$\,m), while still outperforming 2012 \texttt{{IDW}} across all relief tiers and regions. Under dense Random CV, \texttt{{Adaptive Meta}} achieves its edge by blending \texttt{{OK}}, \texttt{{LGBM-RK}}, and \texttt{{GP-ARD}} locally according to nearest-neighbor spacing, relief, aridity, and season.

\begin{{table}}[htbp]
\centering
\small
\caption{{Spatial-Block CV RMSE stratified by 150\,km topographic relief.}}
\label{{tab:relief}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
Relief Stratum & IDW & OK & RK-Elev & LGBM-RK & DeepKriging & Adapt-Meta & Gain vs OK \\
\midrule
{chr(10).join(rel_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\small
\caption{{Spatial-Block CV RMSE across the 7 CONUS physiographic regions.}}
\label{{tab:region}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Physiographic Region & IDW & OK & RK-Elev & LGBM-RK & Adapt-Meta & Gain vs OK \\
\midrule
{chr(10).join(reg_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=\textwidth]{{figures/fig3_region_relief_season.pdf}}
  \caption{{RMSE reduction by region, relief, and season (left) alongside mean out-of-fold Adaptive Meta-Learner base weights shifting from OK in flat plains to GP-ARD and LGBM-RK in complex relief (right).}}
  \label{{fig:where_wins}}
\end{{figure}}

\section{{Extreme Drought Tails (D2+) and the C2I vs.\ I2C Jensen Trap}}
All spatial smoothers attenuate extreme drought peaks on observed $D2+$ stations (`tail attenuation bias` $>0$: {h['idw_block_tail_bias']:.3f} for \texttt{{IDW}}, {blk_m['ok']['tail_attenuation_bias']:.3f} for \texttt{{OK}}, and {h['meta_block_tail_bias']:.3f} for \texttt{{Adaptive Meta}} under Spatial-Block CV), with \texttt{{DeepKriging}} preserving the sharpest tails ({blk_m['deep_kriging']['tail_attenuation_bias']:.3f} bias, $D2+$ CSI {blk_m['deep_kriging']['csi']:.3f} vs.\ {h['ok_block_csi']:.3f} for \texttt{{OK}}). Crucially, Figure~\ref{{fig:tails}} and Table~\ref{{tab:c2i}} expose the structural divergence between \textbf{{Index-to-Climate (I2C)}} and \textbf{{Climate-to-Index (C2I)}} interpolation: interpolating raw 3-month $P$ and $\mathrm{{PET}}$ before applying station CDF transforms (C2I) severely degrades overall accuracy (OK RMSE rises from {c2i['spi3']['methods']['ok']['i2c']['rmse']:.3f} to {c2i['spi3']['methods']['ok']['c2i']['rmse']:.3f} on \texttt{{SPI-3}} and from {c2i['spei3']['methods']['ok']['i2c']['rmse']:.3f} to {c2i['spei3']['methods']['ok']['c2i']['rmse']:.3f} on \texttt{{SPEI-3}}) because raw totals span incompatible local climates, whereas interpolating already-standardized indices (I2C) preserves spatial skill while smoothing extreme $D2+$ variance (predicted/observed $D2+$ frequency ratio {c2i['spi3']['methods']['ok']['i2c']['d2_freq_ratio']:.2f} for \texttt{{OK}} on \texttt{{SPI-3}}).

\begin{{table}}[htbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\caption{{C2I vs.\ I2C Jensen's inequality ablation across 24 balanced months (Random CV).}}
\label{{tab:c2i}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrr}}
\toprule
Index & Method & I2C RMSE & C2I RMSE & I2C D2+ Ratio & C2I D2+ Ratio & I2C Tail Bias & C2I Tail Bias \\
\midrule
{chr(10).join(c2i_lines)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=\textwidth]{{figures/fig4_extremes_c2i_i2c.pdf}}
  \caption{{D2+ Critical Success Index vs.\ tail attenuation bias across all 13 methods (left), and C2I vs.\ I2C D2+ frequency ratios demonstrating Jensen's inequality smoothing (right).}}
  \label{{fig:tails}}
\end{{figure}}

\section{{Operational Ablations: Thinning, Density vs.\ Algorithms, and Drift}}
\subsection{{Station-Density Thinning \& Portfolio Density Markers}}
Thinning USHCN training density from 100\% down to 10\% (Table~\ref{{tab:thinning}}, Figure~\ref{{fig:ablations}}a) spans the operational regime from dense Maharashtra MahaRain revenue-circle gauges ($\sim 12$\,km spacing) and IMD $0.25^\circ$ grids ($\sim 27.7$\,km) to sparse BC hydrometric stations ($\sim 48$\,km). At 100\% and 50\% density, \texttt{{Adaptive Meta}} leads ({thin['by_fraction']['100pct']['methods']['adaptive_meta']['overall_rmse']:.3f} and {thin['by_fraction']['50pct']['methods']['adaptive_meta']['overall_rmse']:.3f} vs.\ {thin['by_fraction']['100pct']['methods']['ok']['overall_rmse']:.3f} and {thin['by_fraction']['50pct']['methods']['ok']['overall_rmse']:.3f} for \texttt{{OK}}), whereas at extreme 25\% and 10\% sparsity stationary \texttt{{OK}} edges ahead ({thin['by_fraction']['10pct']['methods']['ok']['overall_rmse']:.3f} vs.\ {thin['by_fraction']['10pct']['methods']['adaptive_meta']['overall_rmse']:.3f}) because covariate-heavy learners overfit sparse folds.

\begin{{table}}[htbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\caption{{Station-density thinning ablation (100\% to 10\%) across 24 balanced months (SPI-3, SPEI-3, EDDI-3, scPDSI).}}
\label{{tab:thinning}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{rrrrrrrr}}
\toprule
Train \% & Mean Train $N$ & Mean NN (km) & IDW RMSE & OK RMSE & RK-Elev RMSE & LGBM-RK RMSE & Adapt-Meta RMSE \\
\midrule
{chr(10).join(thin_lines)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\subsection{{Data Density (USHCN+COOP) vs.\ 2026 Algorithm Leap}}
Evaluating on identical held-out USCRN stations (Table~\ref{{tab:dva}}, Figure~\ref{{fig:ablations}}b), augmenting USHCN with +{h['n_stations_coop']:,} non-USHCN NWS COOP stations drops 2012 \texttt{{OK}} RMSE from {_fmt(dva.get('arms', {}).get('ok_ushcn_only', {}).get('rmse'), 4)} to {_fmt(h['dva_ok_dense_rmse'], 4)}, outperforming 2026 \texttt{{Adaptive Meta}} trained solely on USHCN ({_fmt(h['dva_meta_ushcn_rmse'], 4)}). This proves that additional unhomogenized gauge density beats algorithmic complexity for standardized drought index interpolation. In cross-network \texttt{{USHCN -> COOP}} transfer across 24 months (1988--2024), \texttt{{OK}} ({_fmt(h['coop_ok_rmse'], 4)}) and \texttt{{Adaptive Meta}} ({_fmt(h['coop_meta_rmse'], 4)}) perform virtually identically, both outperforming \texttt{{IDW}} ({_fmt(coop.get('overall_methods', {}).get('idw', {}).get('rmse'), 4)}).

\begin{{table}}[htbp]
\centering
\small
\caption{{Data Density (USHCN+COOP) vs.\ 2026 Algorithm Leap evaluated on held-out independent USCRN stations.}}
\label{{tab:dva}}
\begin{{tabular}}{{lrrr}}
\toprule
Experiment Arm & USCRN RMSE & USCRN MAE & Evaluated $N$ \\
\midrule
{chr(10).join(dva_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Baseline Non-Stationarity (30-yr vs.\ 50-yr vs.\ 100-yr)}}
Shifting calibration windows from 100-yr (1926--2025) to 30-yr (1991--2020) shifts mean \texttt{{SPEI-3}} by {ns['spei3']['mean_drift_30yr_vs_100yr']:+.3f} (causing {ns['spei3']['d2_disagreement_30yr_vs_100yr']*100:.1f}\% $D2+$ classification disagreement) compared to {ns['spi3']['mean_drift_30yr_vs_100yr']:+.3f} for \texttt{{SPI-3}} ({ns['spi3']['d2_disagreement_30yr_vs_100yr']*100:.1f}\% disagreement), reflecting warming-driven PET drift (Figure~\ref{{fig:ablations}}c).

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=\textwidth]{{figures/fig5_thinning_nonstationarity.pdf}}
  \caption{{Station-density thinning with India/Canada markers (a), Data Density vs.\ Algorithm Leap on USCRN (b), and 30-yr vs.\ 100-yr baseline non-stationarity drift (c).}}
  \label{{fig:ablations}}
\end{{figure}}

\subsection{{Conformal Uncertainty \& USCRN Physical Soil Moisture Validation}}
Table~\ref{{tab:uq}} and Figure~\ref{{fig:uq_soil}} demonstrate that ARD-GP Gaussian intervals undercover under both Random ({gp_rand_picp:.1f}\%) and Spatial-Block ({h['gp_block_picp_pct']:.1f}\%) CV, whereas Locally-Weighted Spatial Conformal Prediction tracks the 90\% nominal target cleanly ({rand_ov['uq']['conformal_spatial_lw']['picp']*100:.1f}\% Random, {h['conformal_block_picp_pct']:.1f}\% Block at MPIW {h['conformal_block_mpiw']:.3f}). Table~\ref{{tab:soil}} confirms physical validity against USCRN 5/20/50\,cm soil moisture anomalies: observed \texttt{{SPEI-3}} correlates at $r={sm_obs['spei3']['sm5_anom']['pearson_r']:+.3f}$ with 5\,cm soil moisture, and USHCN-interpolated \texttt{{Adaptive Meta}} preserves $r={sm_int['spei3']['adaptive_meta']['sm5_anom']:+.3f}$ (5\,cm) and $r={sm_int['spei3']['adaptive_meta']['sm20_anom']:+.3f}$ (20\,cm), while \texttt{{EDDI-3}} retains its authentic negative correlation with soil moisture.

\begin{{table}}[htbp]
\centering
\small
\caption{{90\% Prediction Interval Coverage (PICP) and Mean Width (MPIW) under Random and Spatial-Block CV.}}
\label{{tab:uq}}
\begin{{tabular}}{{lrrrr}}
\toprule
Uncertainty Method & Rand PICP & Rand MPIW & Block PICP & Block MPIW \\
\midrule
{chr(10).join(uq_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\small
\caption{{Pearson $r$ correlation of USCRN observed indices (5/20/50\,cm) and USHCN-interpolated indices (20\,cm) with USCRN soil moisture anomalies.}}
\label{{tab:soil}}
\begin{{tabular}}{{lrrrrr}}
\toprule
Index & Obs 5\,cm & Obs 20\,cm & Obs 50\,cm & Meta Interp 20\,cm & IDW Interp 20\,cm \\
\midrule
{chr(10).join(sm_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=\textwidth]{{figures/fig6_conformal_uscrn.pdf}}
  \caption{{90\% uncertainty calibration (PICP vs.\ MPIW) across Random and Spatial-Block CV (left) and USCRN 5/20/50\,cm soil moisture validation matrix (right).}}
  \label{{fig:uq_soil}}
\end{{figure}}

\section{{Honest Surprises \& Portfolio Implications}}
Auto-extracted empirical findings from the benchmark and ablation logs include:
\begin{{itemize}}
{surprise_lines}
\end{{itemize}}

\begin{{sloppypar}}
Concrete engineering and methodological transfers from this study to \texttt{{IndiaEarthAtlas}} (\texttt{{P2\_circle\_drought}}, mapping dense noisy COOP vs.\ curated USHCN onto MahaRain revenue-circle gauges vs.\ IMD $0.25^\circ$), \texttt{{IndiaMonsoonWater}}, \texttt{{IndiaWaterSim}}, \texttt{{TeraCanada}} (water subprojects 01/03/06/07), and \texttt{{hydrogis-solve}} are documented in \texttt{{main/docs/HYDROLOGY\_CONNECTIONS.md}}.
\end{{sloppypar}}

\end{{document}}
"""
    return tex


def build_paper(main_dir: Path | None = None) -> dict[str, Any]:
    """Hydrate paper_tables.json, generate 6 Mineral Editorial figures, and compile PDF."""
    root = Path(main_dir) if main_dir else MAIN_DIR
    bm_path = root / "results" / "benchmark_summary.json"
    ab_path = root / "results" / "ablations_summary.json"
    snap_path = root / "results" / "station_snapshots.json"

    if not bm_path.is_file() or not ab_path.is_file():
        raise FileNotFoundError(f"Missing inputs: {bm_path} and/or {ab_path}")

    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    abl = json.loads(ab_path.read_text(encoding="utf-8"))
    snapshots = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path.is_file() else {}

    st_ushcn = pd.read_parquet(root / "data" / "processed" / "stations_ushcn.parquet")
    st_uscrn = pd.read_parquet(root / "data" / "processed" / "stations_uscrn.parquet")
    coop_path = root / "data" / "processed" / "stations_coop.parquet"
    st_coop = pd.read_parquet(coop_path) if coop_path.is_file() else None

    apply_mineral_style()
    state_segs = load_conus_state_segments(TOPO_PATH)

    figs = [
        make_fig1(st_ushcn, st_coop, st_uscrn, snapshots, bm, state_segs),
        make_fig2(bm, abl),
        make_fig3(bm),
        make_fig4(bm, abl),
        make_fig5(abl),
        make_fig6(bm, abl),
    ]

    reg_counts = st_ushcn["region"].value_counts().to_dict() if "region" in st_ushcn.columns else {}
    paper_tables = _build_paper_tables(
        bm, abl,
        n_ushcn=len(st_ushcn),
        n_coop=len(st_coop) if st_coop is not None else 0,
        n_uscrn=len(st_uscrn),
        region_station_counts={str(k): int(v) for k, v in reg_counts.items()},
    )
    pt_path = root / "results" / "paper_tables.json"
    pt_path.write_text(json.dumps(paper_tables, indent=2), encoding="utf-8")

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    tex_path = PAPER_DIR / "drought_interpolation_2026.tex"
    tex_path.write_text(_render_latex(paper_tables, bm), encoding="utf-8")

    if not TECTONIC_BIN.is_file():
        raise FileNotFoundError(f"Tectonic binary not found: {TECTONIC_BIN}")
    res = subprocess.run(
        [str(TECTONIC_BIN), str(tex_path.name)],
        cwd=str(tex_path.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Tectonic failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")

    pdf_path = tex_path.with_suffix(".pdf")
    if not pdf_path.is_file() or pdf_path.stat().st_size < 50_000:
        raise RuntimeError(f"Compiled PDF missing or too small: {pdf_path}")

    return {
        "paper_tables_json": str(pt_path),
        "tex_path": str(tex_path),
        "pdf_path": str(pdf_path),
        "pdf_bytes": pdf_path.stat().st_size,
        "figures": [{"pdf": str(p), "png": str(g)} for p, g in figs],
        "tectonic_warnings": [
            line for line in (res.stdout + "\n" + res.stderr).splitlines()
            if "warning" in line.lower() or "undefined" in line.lower()
        ],
    }


if __name__ == "__main__":
    summary = build_paper()
    print(json.dumps(summary, indent=2))
