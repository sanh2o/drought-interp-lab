"""Gate 4 verification tests: offline web assets, Cloudflare config, and staged repo."""
import json
import re
from pathlib import Path
import pytest

from conftest import CF_DIR, WEB_DIR


REQUIRED_WEB_FILES = [
    "index.html",
    "app.js",
    "lab.html",
    "lab.js",
    "paper.html",
    "paper.js",
    "vendor/d3.v7.min.js",
    "data/web_payload.json",
    "data/ablations_summary.json",
    "data/station_snapshots.json",
    "data/paper_tables.json",
    "paper/drought_interpolation_2026.pdf",
]


def test_web_bundle_complete_and_offline():
    """Verify all required web files exist and HTML files contain no external CDN links."""
    if not (WEB_DIR / "index.html").exists():
        pytest.skip("Gate 4 web assets not yet built")

    for rel in REQUIRED_WEB_FILES:
        p = WEB_DIR / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty web asset: {p}"

    # Verify bundled CONUS TopoJSON/GeoJSON < 150 KB
    geo_files = list((WEB_DIR / "vendor").glob("*.json")) + list((WEB_DIR / "vendor").glob("*.topojson")) + list((WEB_DIR / "vendor").glob("*.geojson"))
    assert len(geo_files) >= 1, "Missing bundled CONUS states TopoJSON/GeoJSON in main/web/vendor/"
    for gf in geo_files:
        assert gf.stat().st_size < 150_000, f"Bundled geo file {gf.name} exceeds 150 KB: {gf.stat().st_size}"

    # Verify all 6 figures copied to web/figures/
    for i in range(1, 7):
        pngs = list((WEB_DIR / "figures").glob(f"fig{i}_*.png"))
        assert len(pngs) >= 1, f"Missing web figure PNG for Figure {i}"

    # Ensure zero external CDN script/link references in HTML
    cdn_re = re.compile(r"""(?:src|href)=["']https?://""", re.IGNORECASE)
    for html_name in ("index.html", "lab.html", "paper.html"):
        html_text = (WEB_DIR / html_name).read_text(encoding="utf-8")
        matches = cdn_re.findall(html_text)
        # Allow canonical/meta or explicit external outbound links on <a> tags if any,
        # but forbid <script src="http..."> and <link href="http...">
        bad_tags = re.findall(r"""<(?:script|link)\b[^>]+(?:src|href)=["']https?://[^"']+["']""", html_text, re.IGNORECASE)
        assert not bad_tags, f"External CDN script/link found in {html_name}: {bad_tags}"


def test_wrangler_config():
    """Verify main/cf/wrangler.jsonc exists and points to ../web."""
    cfg = CF_DIR / "wrangler.jsonc"
    if not cfg.exists():
        pytest.skip("wrangler.jsonc not yet created")
    text = cfg.read_text(encoding="utf-8")
    assert "drought-interp-lab" in text
    assert "../web" in text
