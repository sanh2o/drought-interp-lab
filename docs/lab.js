/* DroughtInterpLab — Deep-linkable Station Inspector & Hydrology Portfolio Bridge */
(function () {
  "use strict";

  const PALETTE = {
    teal: "#1A6B6D",
    terracotta: "#C0553A",
    ochre: "#B58129",
    sage: "#4B7957",
    indigo: "#445B7E",
    muted: "#6C767E",
    ink: "#1F272D",
    inkSec: "#4C5760",
    hairline: "#D3CEC2"
  };

  const METHOD_LABELS = {
    idw: "IDW (2012)",
    idw_adapt: "IDW-Adapt",
    tps: "TPS",
    ok: "Ordinary Kriging",
    rk_elev: "RK-Elev",
    prism_local: "PRISM-Local",
    gp_ard: "ARD-GP",
    rf_spatial: "RF-Spatial",
    lgbm_spatial: "LGBM-Spatial",
    xgb_spatial: "XGB-Spatial",
    lgbm_rk: "LightGBM-RK",
    deep_kriging: "DeepKriging",
    adaptive_meta: "Adaptive Meta (2026)"
  };

  const METHOD_ORDER = Object.keys(METHOD_LABELS);

  const INDEX_LABELS = {
    spi3: "SPI-3 (3-mo Precip)",
    spi12: "SPI-12 (12-mo Precip)",
    spei3: "SPEI-3 (3-mo P−PET)",
    spei12: "SPEI-12 (12-mo P−PET)",
    eddi3: "EDDI-3 (Evap Demand)",
    scpdsi: "scPDSI (Water Balance)",
    ssmi3: "SSMI-3 (Soil Moisture)"
  };

  const SNAPSHOT_LABELS = {
    dustbowl_1934_07: "1934-07 · Dust Bowl Peak",
    tx_drought_2011_08: "2011-08 · Texas Thesis Drought",
    west_mega_2021_07: "2021-07 · West Megadrought",
    recent_2024_09: "2024-09 · Recent CONUS"
  };

  const WEIGHT_COLORS = {
    ok: PALETTE.terracotta,
    rk_elev: PALETTE.indigo,
    gp_ard: PALETTE.ochre,
    lgbm_rk: PALETTE.teal,
    deep_kriging: PALETTE.sage
  };

  const state = {
    snapshots: null,
    ablations: null,
    payload: null,
    snapshotKey: "tx_drought_2011_08",
    indexKey: "spei3",
    stationId: null,
    search: "",
    activeTab: "inspector"
  };

  function num(v) {
    if (v === null || v === undefined || typeof v === "boolean" || Number.isNaN(Number(v))) return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }

  function fmt(v, dec = 3, signed = false) {
    const n = num(v);
    if (n === null) return "—";
    const s = n.toFixed(dec);
    return signed && n > 0 ? `+${s}` : s;
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
  }

  function showTooltip(html, evt) {
    const tip = document.getElementById("d3-tooltip");
    tip.innerHTML = html;
    tip.hidden = false;
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 10) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 10) y = evt.clientY - r.height - pad;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTooltip() {
    document.getElementById("d3-tooltip").hidden = true;
  }

  async function loadJson(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url} (${r.status})`);
    return r.json();
  }

  function getSnapshotsDict() {
    return state.snapshots?.snapshots || {};
  }

  function getStationMeta(stationId) {
    return state.snapshots?.stations?.[stationId] || {};
  }

  function getStations() {
    const snaps = getSnapshotsDict();
    const snap = snaps[state.snapshotKey];
    if (!snap) return [];
    const arr = snap.indices?.[state.indexKey] || [];
    return arr.map(r => Object.assign({}, getStationMeta(r.station_id), r));
  }

  function syncUrl() {
    const url = new URL(window.location.href);
    url.searchParams.set("snapshot", state.snapshotKey);
    url.searchParams.set("index", state.indexKey);
    if (state.stationId) url.searchParams.set("station", state.stationId);
    if (state.activeTab === "portfolio") url.searchParams.set("tab", "portfolio");
    else url.searchParams.delete("tab");
    window.history.replaceState({}, "", url.toString());
  }

  function readUrlParams() {
    const p = new URLSearchParams(window.location.search);
    if (p.get("snapshot")) state.snapshotKey = p.get("snapshot");
    if (p.get("index")) state.indexKey = p.get("index");
    if (p.get("station")) state.stationId = p.get("station");
    if (p.get("tab") === "portfolio") state.activeTab = "portfolio";
  }

  async function init() {
    readUrlParams();
    setupTabs();
    try {
      const [snapshots, ablations, payload] = await Promise.all([
        loadJson("data/station_snapshots.json"),
        loadJson("data/ablations_summary.json").catch(() => null),
        loadJson("data/web_payload.json").catch(() => null)
      ]);
      state.snapshots = snapshots;
      state.ablations = ablations;
      state.payload = payload;

      populateControls();
      renderInspector();
      renderPortfolioDensityChart();
      if (state.activeTab === "portfolio") switchTab("portfolio");
      document.getElementById("lab-footer-status").textContent =
        `Synced · ${Object.keys(getSnapshotsDict()).length} snapshots loaded`;
    } catch (err) {
      const banner = document.getElementById("lab-alert");
      banner.hidden = false;
      banner.textContent = `Station Inspector notice: ${err.message}`;
      document.getElementById("lab-footer-status").textContent = "Awaiting station_snapshots.json";
    }
  }

  function setupTabs() {
    document.querySelectorAll(".subtab-btn").forEach(btn => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.getElementById("btn-copy-link").addEventListener("click", async () => {
      syncUrl();
      try {
        await navigator.clipboard.writeText(window.location.href);
        const btn = document.getElementById("btn-copy-link");
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = "Copy Station Link"), 1400);
      } catch (_) {}
    });
  }

  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll(".subtab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
    document.getElementById("panel-inspector").hidden = tab !== "inspector";
    document.getElementById("panel-portfolio").hidden = tab !== "portfolio";
    syncUrl();
  }

  function populateControls() {
    const snaps = getSnapshotsDict();
    const snapKeys = Object.keys(snaps);
    const selSnap = document.getElementById("lab-snapshot");
    selSnap.innerHTML = snapKeys.map(k =>
      `<option value="${esc(k)}">${esc(SNAPSHOT_LABELS[k] || snaps[k]?.regime || k)}</option>`
    ).join("");
    if (snapKeys.length && !snapKeys.includes(state.snapshotKey)) state.snapshotKey = snapKeys[0];
    selSnap.value = state.snapshotKey;
    selSnap.addEventListener("change", () => {
      state.snapshotKey = selSnap.value;
      populateStationDropdown();
      renderInspector();
    });

    const idxKeys = Object.keys(INDEX_LABELS);
    const selIdx = document.getElementById("lab-index");
    selIdx.innerHTML = idxKeys.map(k => `<option value="${k}">${INDEX_LABELS[k]}</option>`).join("");
    if (!idxKeys.includes(state.indexKey)) state.indexKey = "spei3";
    selIdx.value = state.indexKey;
    selIdx.addEventListener("change", () => {
      state.indexKey = selIdx.value;
      populateStationDropdown();
      renderInspector();
    });

    const searchEl = document.getElementById("lab-search");
    searchEl.addEventListener("input", () => {
      state.search = searchEl.value.trim().toLowerCase();
      populateStationDropdown();
      const firstVal = document.getElementById("lab-station-select").value;
      if (firstVal && firstVal !== state.stationId) {
        state.stationId = firstVal;
        renderInspector();
      }
    });

    const selStation = document.getElementById("lab-station-select");
    selStation.addEventListener("change", () => {
      state.stationId = selStation.value;
      renderInspector();
    });

    document.querySelectorAll(".jump-pill").forEach(pill => {
      pill.addEventListener("click", () => {
        const sid = pill.dataset.station;
        const stations = getStations();
        const hit = (sid && stations.find(r => r.station_id === sid)) || stations[0];
        if (hit) {
          state.stationId = hit.station_id;
          state.search = "";
          searchEl.value = "";
          populateStationDropdown();
          renderInspector();
        }
      });
    });

    populateStationDropdown();
  }

  function populateStationDropdown() {
    const stations = getStations();
    const filtered = state.search
      ? stations.filter(r =>
          `${r.name || ""} ${r.state || ""} ${r.station_id || ""} ${r.region || ""}`.toLowerCase().includes(state.search)
        )
      : stations;

    const sel = document.getElementById("lab-station-select");
    sel.innerHTML = filtered
      .slice()
      .sort((a, b) => String(a.state || "").localeCompare(String(b.state || "")) || String(a.name || "").localeCompare(String(b.name || "")))
      .map(r => `<option value="${esc(r.station_id)}">${esc(r.state || "")} · ${esc(r.name || r.station_id)} (${esc(r.station_id)})</option>`)
      .join("");

    if (!state.stationId || !filtered.some(r => r.station_id === state.stationId)) {
      const def =
        filtered.find(r => r.station_id === "USH00411048") ||
        filtered.find(r => String(r.state || "") === "TX") ||
        filtered[0];
      state.stationId = def ? def.station_id : null;
    }
    if (state.stationId) sel.value = state.stationId;
  }

  function renderInspector() {
    const stations = getStations();
    const row = stations.find(r => r.station_id === state.stationId) || stations[0];
    if (!row) return;
    state.stationId = row.station_id;
    syncUrl();

    const obs = num(row.obs);
    const preds = row.preds || {};
    const adapt = num(preds.adaptive_meta);
    const idw = num(preds.idw);
    const ok = num(preds.ok);
    const lo = num(row.conformal_lo90);
    const hi = num(row.conformal_hi90);

    document.getElementById("lab-mh-station").textContent = `${row.name || row.station_id} (${row.state || ""})`;
    document.getElementById("lab-mh-snap").textContent = state.snapshotKey;
    document.getElementById("lab-mh-obs").textContent = fmt(obs, 3, true);
    document.getElementById("lab-mh-pred").textContent = fmt(adapt, 3, true);

    document.getElementById("lab-station-id-tag").textContent = row.station_id;
    document.getElementById("lab-region-pill").textContent = row.region || "CONUS";
    document.getElementById("lab-coords").textContent = `${fmt(row.lat, 2)}°, ${fmt(row.lon, 2)}°`;
    document.getElementById("lab-state").textContent = `State: ${row.state || "—"}`;
    document.getElementById("lab-elev").textContent = `${Math.round(num(row.elev_m) || 0)} m`;
    document.getElementById("lab-relief").textContent = `150 km relief: ${fmt(row.relief_150km_m, 0, true)} m`;
    document.getElementById("lab-coast").textContent = `${Math.round(num(row.coast_dist_km) || 0)} km`;
    document.getElementById("lab-aridity").textContent = `Aridity P/PET: ${fmt(row.aridity_idx, 2)}`;
    document.getElementById("lab-nn").textContent = `${fmt(row.nn_dist_km, 1)} km`;
    document.getElementById("lab-cv-fold").textContent = `Coords (${Math.round(num(row.x_km) || 0)}, ${Math.round(num(row.y_km) || 0)}) km`;

    document.getElementById("lab-kpi-obs").textContent = fmt(obs, 3, true);
    document.getElementById("lab-kpi-obs-sub").textContent = INDEX_LABELS[state.indexKey] || state.indexKey;
    document.getElementById("lab-kpi-adapt").textContent = fmt(adapt, 3, true);
    document.getElementById("lab-kpi-adapt-err").textContent =
      (obs !== null && adapt !== null) ? `Abs error ${Math.abs(adapt - obs).toFixed(3)}` : "—";
    document.getElementById("lab-kpi-ci").textContent =
      (lo !== null && hi !== null) ? `[${lo.toFixed(2)}, ${hi.toFixed(2)}]` : "—";
    const inside = (obs !== null && lo !== null && hi !== null) ? (obs >= lo && obs <= hi) : null;
    document.getElementById("lab-kpi-ci-status").textContent =
      inside === null ? "—" : (inside ? `Width ${(hi - lo).toFixed(2)} · Covered ✓` : `Width ${(hi - lo).toFixed(2)} · Outside`);
    document.getElementById("lab-kpi-idw").textContent = `IDW ${fmt(idw, 2, true)}`;
    document.getElementById("lab-kpi-ok").textContent = `OK ${fmt(ok, 2, true)}`;

    renderMethodsWhiskerChart(obs, preds, lo, hi);
    renderWeightsPanel(row.adaptive_weights || {});
  }

  function renderMethodsWhiskerChart(obs, preds, lo, hi) {
    const box = d3.select("#lab-methods-chart");
    box.selectAll("*").remove();

    const ordered = METHOD_ORDER.filter(m => num(preds[m]) !== null);
    const extras = Object.keys(preds).filter(m => !ordered.includes(m) && num(preds[m]) !== null);
    const keys = ordered.concat(extras);
    if (!keys.length) {
      box.append("div").attr("class", "mono").style("padding", "18px").text("No method predictions present for this station.");
      return;
    }

    const items = keys.map(m => ({ method: m, label: METHOD_LABELS[m] || m, val: num(preds[m]) }));
    const w = 720, h = items.length * 29 + 46, ml = 152, mr = 32, mt = 18, mb = 28;
    const allVals = items.map(i => i.val);
    if (obs !== null) allVals.push(obs);
    if (lo !== null) allVals.push(lo);
    if (hi !== null) allVals.push(hi);
    const ext = d3.extent(allVals);
    const pad = Math.max(0.35, (ext[1] - ext[0]) * 0.14);
    const x = d3.scaleLinear().domain([ext[0] - pad, ext[1] + pad]).range([ml, w - mr]);

    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);

    if (lo !== null && hi !== null) {
      svg.append("rect")
        .attr("x", x(lo)).attr("y", mt)
        .attr("width", Math.max(2, x(hi) - x(lo))).attr("height", h - mt - mb)
        .attr("fill", "#D6E7E6").attr("opacity", 0.55);
      svg.append("text").attr("x", x((lo + hi) / 2)).attr("y", mt + 11).attr("text-anchor", "middle")
        .attr("font-family", "var(--font-mono)").attr("font-size", "9.5px").attr("fill", PALETTE.teal)
        .text(`90% Conformal Band [${lo.toFixed(2)}, ${hi.toFixed(2)}]`);
    }

    if (obs !== null) {
      svg.append("line")
        .attr("x1", x(obs)).attr("x2", x(obs)).attr("y1", mt).attr("y2", h - mb)
        .attr("stroke", PALETTE.terracotta).attr("stroke-width", 2.2).attr("stroke-dasharray", "4,3");
      svg.append("text").attr("x", x(obs) + 4).attr("y", h - mb - 4)
        .attr("font-family", "var(--font-mono)").attr("font-size", "10px").attr("font-weight", "600").attr("fill", PALETTE.terracotta)
        .text(`Observed = ${obs.toFixed(3)}`);
    }

    items.forEach((it, i) => {
      const cy = mt + 26 + i * 28;
      const isAdapt = it.method === "adaptive_meta";
      const isBaseline = it.method === "idw" || it.method === "ok";
      const col = isAdapt ? PALETTE.teal : (isBaseline ? PALETTE.terracotta : PALETTE.indigo);

      if (obs !== null) {
        svg.append("line")
          .attr("x1", x(obs)).attr("x2", x(it.val)).attr("y1", cy).attr("y2", cy)
          .attr("stroke", col).attr("stroke-width", isAdapt ? 2.4 : 1.3).attr("opacity", 0.45);
      }

      svg.append("text").attr("x", ml - 10).attr("y", cy + 4).attr("text-anchor", "end")
        .attr("font-family", "var(--font-mono)").attr("font-size", "11px")
        .attr("font-weight", isAdapt ? "700" : "500").attr("fill", isAdapt ? PALETTE.teal : PALETTE.ink)
        .text(it.label);

      if (isAdapt && lo !== null && hi !== null) {
        svg.append("line")
          .attr("x1", x(lo)).attr("x2", x(hi)).attr("y1", cy).attr("y2", cy)
          .attr("stroke", PALETTE.teal).attr("stroke-width", 2.4);
        svg.append("line").attr("x1", x(lo)).attr("x2", x(lo)).attr("y1", cy - 5).attr("y2", cy + 5).attr("stroke", PALETTE.teal).attr("stroke-width", 2);
        svg.append("line").attr("x1", x(hi)).attr("x2", x(hi)).attr("y1", cy - 5).attr("y2", cy + 5).attr("stroke", PALETTE.teal).attr("stroke-width", 2);
      }

      svg.append("circle")
        .attr("cx", x(it.val)).attr("cy", cy).attr("r", isAdapt ? 6 : 4.5)
        .attr("fill", col).attr("stroke", "#FFF").attr("stroke-width", 1)
        .style("cursor", "pointer")
        .on("mousemove", evt => {
          const err = obs !== null ? (it.val - obs) : null;
          showTooltip(
            `<strong>${esc(it.label)}</strong>` +
            `<div class="tip-grid">` +
            `<span>Prediction:</span><span>${it.val.toFixed(3)}</span>` +
            `<span>Observed:</span><span>${fmt(obs, 3, true)}</span>` +
            `<span>Error (Pred−Obs):</span><span>${fmt(err, 3, true)}</span>` +
            `</div>`,
            evt
          );
        }).on("mouseleave", hideTooltip);
    });

    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x).ticks(7))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "10px");
  }

  function renderWeightsPanel(weights) {
    const bar = document.getElementById("lab-weights-bar");
    const leg = document.getElementById("lab-weights-legend");
    const detail = d3.select("#lab-weights-detail");
    detail.selectAll("*").remove();

    const entries = Object.entries(weights).map(([k, v]) => [k, num(v) || 0]).sort((a, b) => b[1] - a[1]);
    if (!entries.length) {
      bar.innerHTML = "";
      leg.innerHTML = "<span class='mono'>Adaptive meta-learner weights unavailable for this station.</span>";
      return;
    }

    bar.innerHTML = entries.map(([k, v]) =>
      `<div style="width:${(v * 100).toFixed(1)}%;background:${WEIGHT_COLORS[k] || PALETTE.muted};" title="${METHOD_LABELS[k] || k}: ${(v * 100).toFixed(1)}%"></div>`
    ).join("");

    leg.innerHTML = entries.map(([k, v]) =>
      `<span><span class="swatch" style="background:${WEIGHT_COLORS[k] || PALETTE.muted};"></span>${esc(METHOD_LABELS[k] || k)} <b class="mono">${(v * 100).toFixed(1)}%</b></span>`
    ).join("");
  }

  function renderPortfolioDensityChart() {
    const box = d3.select("#portfolio-density-chart");
    box.selectAll("*").remove();
    const ab = state.ablations || {};
    const thin = ab.station_density_thinning || {};
    const markers = thin.hydro_network_markers || [
      { label: "Maharashtra MahaRain (~12 km)", approx_spacing_km: 12 },
      { label: "IMD 0.25° Grid (~28 km)", approx_spacing_km: 27.7 },
      { label: "BC Hydrometric (~48 km)", approx_spacing_km: 48 },
      { label: "USHCN 100% (~68 km)", approx_spacing_km: 68 }
    ];

    const w = 820, h = 160, ml = 40, mr = 40, mt = 38, mb = 44;
    const x = d3.scaleLog().domain([10, 240]).range([ml, w - mr]).clamp(true);
    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);

    svg.append("line").attr("x1", ml).attr("x2", w - mr).attr("y1", 82).attr("y2", 82)
      .attr("stroke", PALETTE.hairline).attr("stroke-width", 3);
    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x).tickValues([12, 28, 48, 68, 100, 150, 220]).tickFormat(d => `${d} km`))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "10.5px");

    markers.forEach((m, idx) => {
      const sp = num(m.approx_spacing_km ?? m.spacing_km);
      if (!sp) return;
      const cx = x(sp);
      const yOff = idx % 2 === 0 ? -24 : 26;
      svg.append("line").attr("x1", cx).attr("x2", cx).attr("y1", 82).attr("y2", 82 + yOff).attr("stroke", PALETTE.teal).attr("stroke-width", 1.5);
      svg.append("circle").attr("cx", cx).attr("cy", 82).attr("r", 6).attr("fill", idx < 2 ? PALETTE.terracotta : PALETTE.teal);
      svg.append("text").attr("x", cx).attr("y", 82 + yOff + (yOff < 0 ? -6 : 13)).attr("text-anchor", "middle")
        .attr("font-family", "var(--font-mono)").attr("font-size", "10.5px").attr("font-weight", "600").attr("fill", PALETTE.ink)
        .text((m.label || m.id || "").split(" (")[0]);
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
