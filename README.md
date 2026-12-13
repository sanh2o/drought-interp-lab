# DroughtInterpLab — 2012 TAMU Thesis Revisited (1926–2025 CONUS Benchmark)

Empirical, anti-leakage spatial drought interpolation observatory benchmarking **13 interpolation methods** across **7 drought indices** (`SPI-3`, `SPI-12`, `SPEI-3`, `SPEI-12`, `EDDI-3`, `scPDSI`, `SSMI-3`) over **3 independent CONUS networks**:

1. **NOAA USHCN v2.5** (`1926–2025`, homogenized century-scale monthly station archive)
2. **NOAA NWS COOP (Non-USHCN)** (`~500` independent `USC00*` stations via NCEI GSOM)
3. **NOAA USCRN** (`2005–2026`, independent climate reference network with `5/20/50 cm` physical soil moisture)

Live Observatory & Monograph:
- **Cloudflare Worker:** https://drought-interp-lab.aih2o.workers.dev
- **GitHub Pages:** https://sanh2o.github.io/drought-interp-lab/

## Methods Benchmarked (4 Tiers)
- **Tier 1 (2012 Baselines):** `idw`, `idw_adapt`, `tps`, `ok` (Ordinary Kriging with per-slice variogram fitting)
- **Tier 2 (Terrain & GP):** `rk_elev`, `prism_local` (elevation-facet weighted regression), `gp_ard` (anisotropic ARD Matérn-3/2)
- **Tier 3 (Spatial ML):** `rf_spatial`, `lgbm_spatial`, `xgb_spatial`, `lgbm_rk`, `deep_kriging` (multi-resolution Wendland basis + PyTorch MLP)
- **Tier 4 (2026 Adaptive + UQ):** `adaptive_meta` (inner out-of-fold regime-conditioned convex stack) + **Locally-Weighted Spatial Conformal 90% Prediction Intervals**

## Repository Structure
- `drought_interp/` — Vectorized drought index engine, terrain/spatial-block features, 13-method interpolation models, and spatial conformal UQ.
- `scripts/` — Reproducible 5-stage pipeline (`01_fetch_data.py` through `05_build_paper.py`).
- `tests/` — Pytest suite checking physical index invariants, synthetic anti-leakage guarantees, paper sync, and offline web assets.
- `docs/` — Complete offline-capable Mineral Editorial web observatory (`index.html`, `lab.html`, `paper.html`), D3 visualizations, figures, and compiled PDF monograph (`docs/paper/drought_interpolation_2026.pdf`).

## Reproducing Locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy pandas pyarrow scikit-learn lightgbm xgboost torch matplotlib joblib requests pytest
python3 scripts/01_fetch_data.py
python3 scripts/02_compute_indices.py
python3 scripts/03_run_benchmark.py
python3 scripts/04_run_ablations.py
python3 scripts/05_build_paper.py
pytest -q tests/
```

## License
- Code (`drought_interp/`, `scripts/`, `tests/`): **MIT License**
- Monograph, figures, and benchmark summaries (`docs/`): **CC-BY-4.0**
