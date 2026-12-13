# Hydrology Portfolio Connections — DroughtInterpLab Bridge

> **Purpose:** Map concrete code modules, statistical lessons, anti-leakage safeguards, and empirical findings from **DroughtInterpLab** (CONUS 3-network study: USHCN v2.5 + ~500 independent Non-USHCN NWS COOP + USCRN physical reference; 13-method spatial interpolation benchmark) directly into active and planned hydrology projects across this workspace.
> **Note:** Quantitative summary numbers are synchronized from `main/results/benchmark_summary.json` and `main/results/ablations_summary.json` via `main/scripts/05_build_paper.py` (`main/results/paper_tables.json`).

---

## 1. Code & Methodology Inventory in DroughtInterpLab

| Component | Path | Reusable Capability |
|---|---|---|
| Vectorized Index Engine | `main/drought_interp/indices.py` | Gamma SPI-3/12 (with exact zero-precip mass $q + (1-q)G(x)$), Hargreaves-Samani PET + 3-param Log-Logistic SPEI-3/12 (unbiased PWM/L-moments), non-parametric EDDI-3, two-layer self-calibrating scPDSI, Thornthwaite-Mather SSMI-3, and multi-window (30/50/100-yr) baselines. |
| Terrain & Regime Features | `main/drought_interp/features.py` | Coastline distance, 150 km topographic relief & elevation std, aridity index ($P/\mathrm{PET}$), spatial-block KMeans clustering (20 blocks), and non-leaking 5-fold Random vs. Spatial-Block CV splits. |
| 13-Method Interpolation Suite | `main/drought_interp/models.py` | Tier 1 (`idw`, `idw_adapt`, `tps`, `ok`), Tier 2 (`rk_elev`, `prism_local` elevation-facet regression, `gp_ard`), Tier 3 (`rf_spatial`, `lgbm_spatial`, `xgb_spatial`, `lgbm_rk`, `deep_kriging` multi-resolution Wendland basis + PyTorch residual MLP), Tier 4 (`adaptive_meta` OOF regime-conditioned convex stack). |
| Spatial Uncertainty Quantification | `main/drought_interp/conformal.py` | Locally-weighted Spatial Conformal Prediction producing finite-sample calibrated 90% prediction intervals (`PICP@90%`, `MPIW`) that adapt to local station density and relief. |

---

## 2. Bridge to `IndiaEarthAtlas` (`P2_circle_drought` — Maharashtra Circle Drought Monitor)

- **Target Project:** `~/projects/IndiaEarthAtlas/main/projects/P2_circle_drought/` (comparing `maharain_circle` revenue-circle gauges since 2013 against IMD `0.25°` gridded rainfall `imd_grid_rain` and state drought-declaration GRs).
- **Direct Lessons & Code Transfer:**
  1. **I2C vs. C2I Variance & Error Tradeoff (`P2-G2`, `P2-G3`):** `P2` computes SPI-1/SPI-3 per Maharashtra revenue circle from point circle gauges vs. IMD `0.25°` cells vs. IMERG. DroughtInterpLab's **C2I vs. I2C** ablation proves two key operational facts: (a) interpolating raw precipitation and PET *before* index transformation (`C2I`) degrades SPI-3/SPEI-3 RMSE dramatically (`0.568 -> 0.810` and `0.507 -> 0.934` for OK) because raw climate spans incompatible local regimes, whereas interpolating station-computed standardized indices (`I2C`) preserves spatial skill while compressing extreme $D2+$ variance (predicted/observed $D2+$ frequency ratio `0.52-0.67`). **Action for P2:** Compute SPI-1/SPI-3 at each `maharain_circle` gauge *first* (I2C) and explicitly account for spatial smoothing bias on extreme drought declarations.
  2. **Orographic & Relief Effects on Standardized vs. Raw Fields (`models.py`):** Across CONUS, because standardized drought indices normalize out static station elevation means, pure stationary Ordinary Kriging (`ok`, `0.935` Block RMSE) actually outlasts static terrain-regression ML (`rk_elev`, `lgbm_rk`) under 150–300 km Spatial-Block extrapolation—whereas `DeepKriging` preserves the sharpest $D2+$ drought extremes (`0.340` CSI vs. `0.305` OK). For `P2`, this means interpolating *standardized SPI* across Western Ghats rain-shadow gradients does not suffer the same raw-precipitation lapse bias as C2I, provided gauge density is high!
  3. **Dense Noisy COOP vs. Curated USHCN — Direct Analog to MahaRain Circles vs. IMD `0.25°` (`P2-G1`..`P2-G3`):** DroughtInterpLab's **Data Density vs. Algorithm Leap** experiment settles a critical operational question: augmenting USHCN with +500 unhomogenized NWS COOP gauges lifts 2012 `OK` on independent USCRN from `0.893` to **`0.861` RMSE**, beating 2026 `Adaptive Meta` (`0.892`) trained on USHCN-only. In Maharashtra, **MahaRain revenue-circle gauges** (~1 gauge per 150–250 $\mathrm{km}^2$, revised day+4, subject to `P2-G1` gauge QC flags) play the exact structural role of dense raw COOP gauges, whereas **IMD `0.25°` / IMD-curated reference stations** play the role of homogenized USHCN. The empirical lesson for `P2` is decisive: **keep and QC the dense MahaRain circle gauges—station density beats algorithmic complexity for standardized drought indices.**
  4. **Station-Density Thinning Benchmark:** MahaRain's revenue-circle gauge density (~1 gauge per 150–250 $\mathrm{km}^2$, spacing ~12–16 km) is far denser than USHCN (~60–80 km) and IMD `0.25°` (~28 km). DroughtInterpLab's thinning curve (`100% -> 50% -> 25% -> 10%`) includes explicit **IMD `0.25°`** and **Maharashtra MahaRain** density markers, quantifying the exact RMSE penalty suffered when falling back from circle gauges to `0.25°` grids during `maharain_circle` outages (`P1-G4` gaps).
  5. **Calibrated Uncertainty for Drought Declarations (`P2-G4`):** Wrapping interpolated circle SPI in `conformal.py` locally-weighted 90% intervals lets `P2` distinguish genuine SPI trigger breaches from interpolation uncertainty in sparse Marathwada/Vidarbha circles.

---

## 3. Bridge to `TeraIndia / IndiaMonsoonWater` (641-District Monsoon Whiplash Atlas)

- **Target Project:** `~/projects/TeraIndia/main/themes/monsoon-water/` (641 Census 2011 districts, 1901–2025 IMD `0.25°` rain + `1.0°` temp/PET, `scripts/04_build_paper.py`).
- **Direct Lessons & Code Transfer:**
  1. **30-yr vs. 50-yr vs. 100-yr Baseline Non-Stationarity:** `IndiaMonsoonWater` compares `1996–2025` against `1951–1980` over a 1951–2025 PET record and 1901–2025 rainfall record. DroughtInterpLab's non-stationarity ablation (`1991–2020` 30-yr vs. `1976–2025` 50-yr vs. `1926–2025` 100-yr) isolates two distinct effects: (a) how shifting the climatological reference period alters apparent $D2+$ severity via warming-driven PET trend (SPEI-3 vs. SPI-3 divergence), and (b) whether interpolation RMSE itself changes under different calibration baselines. **Action:** Report sensitivity of `IndiaMonsoonWater` whiplash $z$-scores and Hargreaves-Samani PET trends to 30-yr vs. 75-yr baseline normalization.
  2. **EDDI-3 Complement to Hargreaves PET:** Both projects rely on Hargreaves-Samani PET with FAO-56 $R_a(\mathrm{lat}, \mathrm{month})$. DroughtInterpLab's `indices.py` adds non-parametric **EDDI-3** (Hobbins et al. 2016 Tukey plotting position) and two-layer **scPDSI**, providing an evaporative-demand flash-drought metric (`EDDI >= +1.5`) that can plug directly into `IndiaMonsoonWater` Stage 02 without requiring wind/humidity data.
  3. **Machine-Synced Monograph & Mineral Editorial Pattern:** DroughtInterpLab adopts and extends `IndiaMonsoonWater`'s zero-hand-typed `04_build_paper.py` -> `paper_tables.json` + LaTeX pipeline and `DESIGN_PREFERENCES.md` Mineral Editorial Atlas aesthetic, adding standalone station-level conformal whisker diagnostics (`lab.html`).

---

## 4. Bridge to `IndiaWaterSim` (All-India Sub-Basin Daily HBV Simulator)

- **Target Project:** `~/projects/IndiaWaterSim/` (paused waiting on HydroSHEDS browser downloads; `src_build/core.js` daily water balance driven by IMD `0.25°` rain, IMD `1.0°` lapse-rate corrected temperature, and planned CHIRPS v3 fill for upstream Nepal/Tibet/Bhutan/Pakistan basins).
- **Direct Lessons & Code Transfer:**
  1. **Lapse-Rate & Elevation Residual Kriging for IMD `1.0°` Temperature:** `IndiaWaterSim` currently applies a simple elevation lapse rate to `1.0°` (~111 km) IMD temperature grids before forcing sub-basins. DroughtInterpLab's Tier 2/3 comparison (`rk_elev`, `prism_local`, `lgbm_rk`) demonstrates empirically in high-relief terrain (`relief_150km_m > 400 m`, analogous to the Upper Indus, Sutlej, Ganga, and Brahmaputra headwaters) where simple linear lapse rates fail (cold-air pooling, aspect/coast distance) and where hybrid `lgbm_rk` / `rk_elev` cuts elevation-induced PET error.
  2. **Cross-Border Upstream Gap Filling (CHIRPS + Sparse Gauges):** Upstream Himalayan basins lack IMD gauges; DroughtInterpLab's `10%` sparse-density thinning regime (~190–250 km effective spacing) and **Spatial-Block CV** (which explicitly tests extrapolation into unmonitored 150–300 km spatial blocks, unlike optimistic Random CV) give `IndiaWaterSim` a realistic error bound—and warn against trusting Random CV error estimates for ungauged transboundary basins.
  3. **Soil Moisture Validation via Independent Networks:** DroughtInterpLab's **USHCN -> USCRN** soil moisture correlation matrix (`sm5_anom`, `sm20_anom`, `sm50_anom` vs. `ssmi3`, `scpdsi`, `spei3`) provides a blueprint for validating `IndiaWaterSim`'s uncalibrated `core.js` soil-moisture state against SAC-ISRO MOSDAC / SMAP / ESA-CCI satellite soil moisture anomalies once CWC/HydroSHEDS forcing runs resume.

---

## 5. Bridge to `TeraCanada` (BC Water Subprojects 01, 03, 06, 07)

- **Target Projects:** `~/projects/TeraCanada/main/subprojects/` — `01_flood_map_audit`, `03_licensed_low_flow` (August / 7Q10 low flows vs. water licences across BC assessment watersheds), `06_hydrometric_memory` (400–500 BC ECCC real-time hydrometric stations archived hourly), and `07_dry_dams` (BC Hydro reservoir inflows, snow pillows, and drought-year import deficits).
- **Direct Lessons & Code Transfer:**
  1. **Complex Relief & Coastal-Interior Gradients (`03_licensed_low_flow` & `07_dry_dams`):** British Columbia's Coast Mountains, Interior Plateau, and Rockies mirror CONUS's Pacific/Cascades and Rockies/Intermountain `>400 m` high-relief regimes—precisely where 2012 `idw` and isotropic `ok` break down and `prism_local` / `rk_elev` / `lgbm_rk` / `gp_ard` deliver their largest skill gains using `elev_m`, `coast_dist_km`, and `relief_150km_m`.
  2. **Sparse Gauge Density & Spatial-Block Validation (`03` & `06`):** With ~400–500 BC stations spread over ~944,735 $\mathrm{km}^2$ (~45–50 km nominal spacing, heavily skewed to valley bottoms and sparse in northern/alpine watersheds), BC hydrometric density sits near DroughtInterpLab's `25%–50%` USHCN thinning band. Using **Spatial-Block CV** (instead of Random CV) when regionalizing 7Q10 low flows or drought indices to ungauged BC assessment watersheds prevents over-optimistic valley-to-ridge accuracy claims.
  3. **Conformal Low-Flow & Curtailment Risk Intervals (`03` & `07`):** Applying `conformal.py` locally-weighted intervals to interpolated snow-pillow anomalies (`07_dry_dams`) or drought/low-flow indices (`03_licensed_low_flow`, e.g., Bessette Creek / Salmon River fish-protection curtailments) gives watershed-level upper/lower confidence bounds calibrated to local gauge sparsity.
  4. **Atmospheric River vs. Drought Regime Switching (`01` & `06`):** DroughtInterpLab's `adaptive_meta` demonstrates how local regime features (`nn_dist_km`, `relief_150km_m`, `aridity_idx`, `season_sin/cos`) dynamically re-weight smooth geostatistical vs. terrain-ML predictors across seasons—directly transferable to BC's sharp seasonal shift between winter coastal atmospheric rivers (`01`) and summer snowmelt-deficit droughts (`03`, `07`).

---

## 6. Bridge to `hydrogis-solve` (Automated Open-Problem & Benchmark Pipeline)

- **Target Project:** `~/projects/hydrogis-solve/` (`benchmarks/*/run.py` sandboxed verification against `claim.json`, `open/math`, `open/physics`, `atlas`).
- **Direct Lessons & Code Transfer:**
  1. **Reproducible Spatial-CV Benchmark Template (`benchmarks/`):** DroughtInterpLab's strict anti-leakage contract—LOO-safe spatial lag features inside training folds, Spatial-Block CV vs. Random CV separation, and out-of-fold conformal calibration—can be packaged as a standalone `hydrogis-solve` benchmark (`benchmarks/spatial_drought_cv/run.py`) testing whether candidate spatial ML methods preserve calibrated `PICP@90%` and beat Ordinary Kriging under true spatial-block holdouts.
  2. **Jensen's Inequality C2I vs. I2C Formalization (`atlas` / `open/math`):** The discrepancy between interpolating precipitation fields before nonlinear drought-index transformation (C2I) vs. interpolating station-computed indices (I2C) is a clean candidate for `hydrogis-solve`'s `atlas` or `benchmarks` shelf: bounding the exact extreme-tail ($D2+$) bias as a function of local precipitation variance and Gamma shape parameter $\alpha$.
  3. **Zero-Hand-Typed Verification Discipline:** Mirroring `hydrogis-solve`'s `claim.json` interval check, `05_build_paper.py` enforces programmatic provenance between raw JSON outputs (`benchmark_summary.json`, `ablations_summary.json`) and every published table, figure annotation, and LaTeX claim.
