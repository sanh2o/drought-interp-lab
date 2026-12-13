import shutil
"""Gate 3 verification tests: tectonic clean build, 6 figures, and exact .tex + JSON table sync."""
import json
import re
import subprocess
from pathlib import Path
import pytest

from conftest import EXPECTED_INDICES, EXPECTED_METHODS, PAPER_DIR, RESULTS_DIR


TECTONIC_BIN = Path(shutil.which("tectonic") or "tectonic")


def _load_json(path: Path) -> dict:
    if not path.exists():
        pytest.skip(f"Artifact not yet generated: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_table_rows(tex_text: str, label: str) -> list[list[str]]:
    """Extract data rows (between \\midrule and \\bottomrule) for a LaTeX table by \\label."""
    pattern = rf"\\label\{{{re.escape(label)}\}}.*?\\midrule\s*(.*?)\s*\\bottomrule"
    m = re.search(pattern, tex_text, re.DOTALL)
    assert m is not None, f"Could not find table with \\label{{{label}}}"
    body = m.group(1)
    rows = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = line.rstrip("\\").strip()
        cells = [c.strip().replace("\\%", "%").replace("\\,", " ") for c in line.split("&")]
        rows.append(cells)
    return rows


def test_paper_pdf_and_figures_exist():
    """Verify compiled PDF is non-empty and all 6 figures exist in PDF and PNG formats."""
    pdf_path = PAPER_DIR / "drought_interpolation_2026.pdf"
    if not pdf_path.exists():
        pytest.skip(f"Gate 3 artifact not yet compiled: {pdf_path}")

    assert pdf_path.stat().st_size > 50_000, f"PDF looks unexpectedly small: {pdf_path.stat().st_size} bytes"

    fig_dir = PAPER_DIR / "figures"
    assert fig_dir.is_dir(), f"Missing figures directory: {fig_dir}"
    for i in range(1, 7):
        pdfs = list(fig_dir.glob(f"fig{i}_*.pdf"))
        pngs = list(fig_dir.glob(f"fig{i}_*.png"))
        assert len(pdfs) >= 1, f"Missing PDF for Figure {i}"
        assert len(pngs) >= 1, f"Missing PNG for Figure {i}"
        assert pngs[0].stat().st_size > 10_000, f"PNG for Figure {i} looks empty"


def test_tectonic_compiles_cleanly(tmp_path):
    """Verify tectonic compiles drought_interpolation_2026.tex cleanly with 0 undefined refs."""
    tex_path = PAPER_DIR / "drought_interpolation_2026.tex"
    if not tex_path.exists():
        pytest.skip("TeX source not yet generated")
    if not TECTONIC_BIN.exists():
        pytest.skip("tectonic binary not found")

    res = subprocess.run(
        [str(TECTONIC_BIN), "-C", "-o", str(tmp_path), str(tex_path)],
        cwd=str(PAPER_DIR),
        capture_output=True,
        text=True,
        timeout=120,
    )
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode == 0, f"tectonic failed:\n{combined}"
    assert "undefined" not in combined.lower(), f"Undefined references/citations in tectonic output:\n{combined}"
    compiled_pdf = tmp_path / "drought_interpolation_2026.pdf"
    assert compiled_pdf.exists() and compiled_pdf.stat().st_size > 50_000


def test_paper_tables_json_syncs_with_benchmark_and_ablations():
    """Verify paper_tables.json matches benchmark_summary.json and ablations_summary.json."""
    pt = _load_json(RESULTS_DIR / "paper_tables.json")
    bm = _load_json(RESULTS_DIR / "benchmark_summary.json")
    ab = _load_json(RESULTS_DIR / "ablations_summary.json")

    rand_m = bm["by_cv"]["random"]["overall"]["methods"]
    blk_m = bm["by_cv"]["block"]["overall"]["methods"]
    uscrn_m = ab["cross_network_uscrn"]["overall_methods"]

    # Leaderboard (13 methods)
    lb = {r["method"]: r for r in pt["leaderboard"]}
    assert set(lb.keys()) == set(EXPECTED_METHODS)
    for m in EXPECTED_METHODS:
        assert abs(lb[m]["rand_rmse"] - rand_m[m]["rmse"]) < 1e-5
        assert abs(lb[m]["block_rmse"] - blk_m[m]["rmse"]) < 1e-5
        assert abs(lb[m]["uscrn_rmse"] - uscrn_m[m]["rmse"]) < 1e-5
        assert abs(lb[m]["block_csi"] - blk_m[m]["csi"]) < 1e-5
        assert abs(lb[m]["block_tail_bias"] - blk_m[m]["tail_attenuation_bias"]) < 1e-5

    # By index
    for idx in EXPECTED_INDICES:
        for m in EXPECTED_METHODS:
            assert abs(pt["by_index"][idx]["block"][m]["rmse"] - bm["by_cv"]["block"]["by_index"][idx]["methods"][m]["rmse"]) < 1e-5

    # COOP ablations
    assert pt["coop_cross_network"] == ab["coop_cross_network"]
    assert pt["density_vs_algorithm"] == ab["density_vs_algorithm"]


def test_latex_tables_sync_every_number_to_displayed_precision():
    """Parse all 9 LaTeX tables in .tex and verify every cell against benchmark/ablations JSONs."""
    tex_path = PAPER_DIR / "drought_interpolation_2026.tex"
    if not tex_path.exists():
        pytest.skip("TeX source not yet generated")
    tex = tex_path.read_text(encoding="utf-8")
    bm = _load_json(RESULTS_DIR / "benchmark_summary.json")
    ab = _load_json(RESULTS_DIR / "ablations_summary.json")

    rand_m = bm["by_cv"]["random"]["overall"]["methods"]
    blk_m = bm["by_cv"]["block"]["overall"]["methods"]
    uscrn_m = ab["cross_network_uscrn"]["overall_methods"]

    # 1. tab:leaderboard
    label_to_m = {
        "IDW (2012)": "idw",
        "IDW-Adapt": "idw_adapt",
        "TPS": "tps",
        "Ord. Kriging": "ok",
        "RK-Elev": "rk_elev",
        "PRISM-Local": "prism_local",
        "ARD-GP": "gp_ard",
        "RF-Spatial": "rf_spatial",
        "LGBM-Spatial": "lgbm_spatial",
        "XGB-Spatial": "xgb_spatial",
        "LGBM-RK": "lgbm_rk",
        "DeepKriging": "deep_kriging",
        "Adaptive Meta": "adaptive_meta",
    }
    lb_rows = _extract_table_rows(tex, "tab:leaderboard")
    assert len(lb_rows) == 13
    for cells in lb_rows:
        m_label = cells[0].replace(" *", "").strip()
        m = label_to_m[m_label]
        assert cells[2] == f"{rand_m[m]['rmse']:.3f}"
        assert cells[3] == f"{blk_m[m]['rmse']:.3f}"
        assert cells[4] == f"{uscrn_m[m]['rmse']:.3f}"
        assert cells[6] == f"{blk_m[m]['csi']:.3f}"
        assert cells[7] == f"{blk_m[m]['tail_attenuation_bias']:+.3f}"
        assert cells[8] == f"{rand_m[m]['runtime_ms']:.1f}"

    # 2. tab:by_index
    idx_label_to_k = {
        "SPI-3": "spi3",
        "SPI-12": "spi12",
        "SPEI-3": "spei3",
        "SPEI-12": "spei12",
        "EDDI-3": "eddi3",
        "scPDSI": "scpdsi",
        "SSMI-3": "ssmi3",
    }
    idx_rows = _extract_table_rows(tex, "tab:by_index")
    assert len(idx_rows) == 7
    for cells in idx_rows:
        ik = idx_label_to_k[cells[0]]
        bm_i = bm["by_cv"]["block"]["by_index"][ik]["methods"]
        for col_i, m in enumerate(["idw", "ok", "rk_elev", "gp_ard", "lgbm_rk", "deep_kriging", "adaptive_meta"], start=1):
            assert cells[col_i] == f"{bm_i[m]['rmse']:.3f}", f"{ik} {m} mismatch"
        gain = (bm_i["ok"]["rmse"] - bm_i["adaptive_meta"]["rmse"]) / bm_i["ok"]["rmse"] * 100.0
        assert cells[8] == f"{gain:+.1f}%"

    # 3. tab:relief
    rel_map = {
        "Flat (<100 m)": "low_<100m",
        "Moderate (100-400 m)": "mod_100_400m",
        "High Relief (>400 m)": "high_>400m",
    }
    rel_rows = _extract_table_rows(tex, "tab:relief")
    assert len(rel_rows) == 3
    for cells in rel_rows:
        rk = rel_map[cells[0]]
        rm = bm["by_cv"]["block"]["by_relief"][rk]["methods"]
        for col_i, m in enumerate(["idw", "ok", "rk_elev", "lgbm_rk", "deep_kriging", "adaptive_meta"], start=1):
            assert cells[col_i] == f"{rm[m]['rmse']:.3f}"

    # 4. tab:region
    reg_rows = _extract_table_rows(tex, "tab:region")
    assert len(reg_rows) == 7
    for cells in reg_rows:
        reg = cells[0]
        rm = bm["by_cv"]["block"]["by_region"][reg]["methods"]
        for col_i, m in enumerate(["idw", "ok", "rk_elev", "lgbm_rk", "adaptive_meta"], start=1):
            assert cells[col_i] == f"{rm[m]['rmse']:.3f}"

    # 5. tab:c2i
    c2i_rows = _extract_table_rows(tex, "tab:c2i")
    assert len(c2i_rows) == 8
    c2i_data = ab["c2i_vs_i2c_jensen"]
    for cells in c2i_rows:
        ik = idx_label_to_k[cells[0]]
        m = label_to_m[cells[1]]
        pair = c2i_data[ik]["methods"][m]
        assert cells[2] == f"{pair['i2c']['rmse']:.3f}"
        assert cells[3] == f"{pair['c2i']['rmse']:.3f}"
        assert cells[4] == f"{pair['i2c']['d2_freq_ratio'] * 100:.1f}%"
        assert cells[5] == f"{pair['c2i']['d2_freq_ratio'] * 100:.1f}%"
        assert cells[6] == f"{pair['i2c']['tail_attenuation_bias']:+.3f}"
        assert cells[7] == f"{pair['c2i']['tail_attenuation_bias']:+.3f}"

    # 6. tab:thinning
    thin_rows = _extract_table_rows(tex, "tab:thinning")
    assert len(thin_rows) == 4
    thin_data = ab["station_density_thinning"]["by_fraction"]
    for cells, fk in zip(thin_rows, ("100pct", "50pct", "25pct", "10pct")):
        fobj = thin_data[fk]
        fm = fobj["methods"]
        assert cells[1] == str(fobj["mean_train_stations"])
        assert cells[2] == f"{fobj['mean_nn_km']:.1f}"
        for col_i, m in enumerate(["idw", "ok", "rk_elev", "lgbm_rk", "adaptive_meta"], start=3):
            assert cells[col_i] == f"{fm[m]['overall_rmse']:.3f}"

    # 7. tab:dva (COOP Data Density vs Algorithm Leap)
    dva_rows = _extract_table_rows(tex, "tab:dva")
    arms = ab["density_vs_algorithm"]["arms"]
    assert len(dva_rows) == len(arms)
    for cells, arm in zip(dva_rows, arms.values()):
        assert cells[1] == f"{arm['rmse']:.4f}"
        assert cells[2] == f"{arm['mae']:.4f}"
        assert cells[3] == f"{arm['n']:,}"

    # 8. tab:uq
    uq_rows = _extract_table_rows(tex, "tab:uq")
    assert len(uq_rows) == 6
    uq_keys = [
        "ok_gaussian",
        "rk_gaussian",
        "gp_gaussian",
        "conformal_unweighted",
        "conformal_scaled",
        "conformal_spatial_lw",
    ]
    rand_uq = bm["by_cv"]["random"]["overall"]["uq"]
    blk_uq = bm["by_cv"]["block"]["overall"]["uq"]
    for cells, uk in zip(uq_rows, uq_keys):
        assert cells[1] == f"{rand_uq[uk]['picp'] * 100:.1f}%"
        assert cells[2] == f"{rand_uq[uk]['mpiw']:.3f}"
        assert cells[3] == f"{blk_uq[uk]['picp'] * 100:.1f}%"
        assert cells[4] == f"{blk_uq[uk]['mpiw']:.3f}"

    # 9. tab:soil
    soil_rows = _extract_table_rows(tex, "tab:soil")
    assert len(soil_rows) == 7
    sm_obs = ab["cross_network_uscrn"]["soil_moisture_observed_matrix"]
    sm_int = ab["cross_network_uscrn"]["soil_moisture_interpolated_matrix"]
    for cells in soil_rows:
        ik = idx_label_to_k[cells[0]]
        assert cells[1] == f"{sm_obs[ik]['sm5_anom']['pearson_r']:+.3f}"
        assert cells[2] == f"{sm_obs[ik]['sm20_anom']['pearson_r']:+.3f}"
        assert cells[3] == f"{sm_obs[ik]['sm50_anom']['pearson_r']:+.3f}"
        assert cells[4] == f"{sm_int[ik]['adaptive_meta']['sm20_anom']:+.3f}"
        assert cells[5] == f"{sm_int[ik]['idw']['sm20_anom']:+.3f}"
