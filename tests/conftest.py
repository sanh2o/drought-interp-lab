"""Shared paths and fixtures for DroughtInterpLab verification tests."""
from pathlib import Path
import pytest

MAIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MAIN_DIR.parent
DATA_PROCESSED = MAIN_DIR / "data" / "processed"
RESULTS_DIR = MAIN_DIR / "results"
PAPER_DIR = MAIN_DIR / "paper"
WEB_DIR = MAIN_DIR / "web"
CF_DIR = MAIN_DIR / "cf"

EXPECTED_METHODS = [
    "idw",
    "idw_adapt",
    "tps",
    "ok",
    "rk_elev",
    "prism_local",
    "gp_ard",
    "rf_spatial",
    "lgbm_spatial",
    "xgb_spatial",
    "lgbm_rk",
    "deep_kriging",
    "adaptive_meta",
]

EXPECTED_INDICES = [
    "spi3",
    "spi12",
    "spei3",
    "spei12",
    "eddi3",
    "scpdsi",
    "ssmi3",
]

EXPECTED_REGIONS = {
    "Pacific/Cascades",
    "Rockies/Intermountain",
    "Southwest Arid",
    "Northern Plains",
    "Southern Plains/TX",
    "Midwest",
    "East/Southeast",
}
