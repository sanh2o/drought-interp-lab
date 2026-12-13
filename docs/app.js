/* DroughtInterpLab — CONUS Observatory, Slopegraph, Terrain Matrix, Thinning & UQ */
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
    hairline: "#D3CEC2",
    surfaceAlt: "#EBE7DE"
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

  const METHOD_TIER_COLORS = {
    idw: PALETTE.muted,
    idw_adapt: PALETTE.muted,
    tps: PALETTE.ochre,
    ok: PALETTE.terracotta,
    rk_elev: PALETTE.indigo,
    prism_local: PALETTE.ochre,
    gp_ard: PALETTE.indigo,
    rf_spatial: PALETTE.sage,
    lgbm_spatial: PALETTE.sage,
    xgb_spatial: PALETTE.sage,
    lgbm_rk: PALETTE.teal,
    deep_kriging: PALETTE.indigo,
    adaptive_meta: PALETTE.teal
  };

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

  const SKIP_FIPS = new Set(["02", "15", "60", "66", "69", "72", "78"]);

  const state = {
    payload: null,
    ablations: null,
    snapshots: null,
    paperTables: null,
    conusGeo: null,
    snapshotKey: "tx_drought_2011_08",
    indexKey: "spei3",
    methodKey: "adaptive_meta",
    mapMode: "improvement_idw",
    selectedStationId: null,
    slopeIndex: "overall",
    matrixMethod: "adaptive_meta",
    matrixMetric: "skill_vs_idw"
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

  async function init() {
    try {
      const [payload, ablations, snapshots, topo, paperTables] = await Promise.all([
        loadJson("data/web_payload.json"),
        loadJson("data/ablations_summary.json"),
        loadJson("data/station_snapshots.json"),
        loadJson("vendor/us-states-10m.topo.json"),
        loadJson("data/paper_tables.json").catch(() => null)
      ]);
      state.payload = payload;
      state.ablations = ablations;
      state.snapshots = snapshots;
      state.paperTables = paperTables;

      const statesFc = topojson.feature(topo, topo.objects.states);
      state.conusGeo = {
        type: "FeatureCollection",
        features: (statesFc.features || []).filter(f => !SKIP_FIPS.has(String(f.id).padStart(2, "0")))
      };

      populateControls();
      hydrateKPIs();
      renderConusMap();
      renderSlopegraph();
      renderMatrix();
      renderThinning();
      renderC2I();
      renderUscrn();
      renderDensityVsAlgo();
      renderCrossNetwork();
      renderSurprises();

      const meta = payload.metadata || payload.meta || {};
      document.getElementById("footer-status").textContent =
        `Synced · ${meta.n_months || 60} benchmark months · ${meta.n_stations_ushcn || "—"} USHCN stations`;
    } catch (err) {
      const banner = document.getElementById("global-alert");
      banner.hidden = false;
      banner.textContent = `Observatory data pending: ${err.message}. Run Stages 03–04 and copy JSON payloads into web/data/.`;
      document.getElementById("footer-status").textContent = "Awaiting pipeline JSON payloads";
    }
  }

  function getSnapshotsDict() {
    return state.snapshots?.snapshots || {};
  }

  function getStationMeta(stationId) {
    return state.snapshots?.stations?.[stationId] || {};
  }

  function getSnapshotRows() {
    const snaps = getSnapshotsDict();
    const snap = snaps[state.snapshotKey];
    if (!snap) return [];
    const arr = snap.indices?.[state.indexKey] || [];
    return arr.map(r => Object.assign({}, getStationMeta(r.station_id), r));
  }

  function getLeaderboardRows(idxKey = "overall") {
    const byCv = state.payload?.by_cv || {};
    const randSrc = idxKey === "overall" ? byCv.random?.overall : byCv.random?.by_index?.[idxKey];
    const blkSrc = idxKey === "overall" ? byCv.block?.overall : byCv.block?.by_index?.[idxKey];
    const rMethods = randSrc?.methods || {};
    const bMethods = blkSrc?.methods || {};
    return METHOD_ORDER.filter(m => bMethods[m] || rMethods[m]).map(m => {
      const rm = rMethods[m] || {};
      const bm = bMethods[m] || {};
      return {
        method: m,
        tier: bm.tier || rm.tier || "",
        rand_rmse: num(rm.rmse),
        block_rmse: num(bm.rmse),
        block_mae: num(bm.mae),
        block_r2: num(bm.r2),
        skill_vs_idw_pct: num(bm.skill_vs_idw) != null ? num(bm.skill_vs_idw) * 100 : null,
        skill_vs_ok_pct: num(bm.skill_vs_ok) != null ? num(bm.skill_vs_ok) * 100 : null,
        d2_csi: num(bm.csi),
        runtime_ms: num(bm.runtime_ms ?? rm.runtime_ms)
      };
    });
  }

  function populateControls() {
    const snaps = getSnapshotsDict();
    const snapKeys = Object.keys(snaps);
    const selSnap = document.getElementById("sel-snapshot");
    selSnap.innerHTML = snapKeys.map(k =>
      `<option value="${esc(k)}">${esc(SNAPSHOT_LABELS[k] || snaps[k]?.regime || k)}</option>`
    ).join("");
    if (snapKeys.length && !snapKeys.includes(state.snapshotKey)) state.snapshotKey = snapKeys[0];
    selSnap.value = state.snapshotKey;
    selSnap.addEventListener("change", () => {
      state.snapshotKey = selSnap.value;
      renderConusMap();
    });

    const idxKeys = Object.keys(INDEX_LABELS);
    const selIdx = document.getElementById("sel-index");
    selIdx.innerHTML = idxKeys.map(k => `<option value="${k}">${INDEX_LABELS[k]}</option>`).join("");
    selIdx.value = state.indexKey;
    selIdx.addEventListener("change", () => {
      state.indexKey = selIdx.value;
      renderConusMap();
    });

    const selMethod = document.getElementById("sel-method");
    selMethod.innerHTML = METHOD_ORDER.map(m => `<option value="${m}">${METHOD_LABELS[m]}</option>`).join("");
    selMethod.value = state.methodKey;
    selMethod.addEventListener("change", () => {
      state.methodKey = selMethod.value;
      renderConusMap();
    });

    const selMode = document.getElementById("sel-map-mode");
    selMode.value = state.mapMode;
    selMode.addEventListener("change", () => {
      state.mapMode = selMode.value;
      renderConusMap();
    });

    const slopeIdx = document.getElementById("slope-index");
    slopeIdx.innerHTML = `<option value="overall">Overall (Mean across 7 indices)</option>` +
      idxKeys.map(k => `<option value="${k}">${INDEX_LABELS[k]}</option>`).join("");
    slopeIdx.addEventListener("change", () => {
      state.slopeIndex = slopeIdx.value;
      renderSlopegraph();
    });

    const matMethod = document.getElementById("matrix-method");
    matMethod.innerHTML = METHOD_ORDER.map(m => `<option value="${m}">${METHOD_LABELS[m]}</option>`).join("");
    matMethod.value = state.matrixMethod;
    matMethod.addEventListener("change", () => {
      state.matrixMethod = matMethod.value;
      renderMatrix();
    });

    const matMetric = document.getElementById("matrix-metric");
    matMetric.addEventListener("change", () => {
      state.matrixMetric = matMetric.value;
      renderMatrix();
    });
  }

  function hydrateKPIs() {
    const p = state.payload || {};
    const ab = state.ablations || {};
    const meta = p.metadata || p.meta || {};

    const ptKpi = state.paperTables?.kpis || {};
    document.getElementById("mh-ushcn").textContent = ptKpi.n_ushcn ?? meta.n_stations_ushcn ?? "—";
    document.getElementById("mh-coop").textContent = ptKpi.n_coop ?? ab.density_vs_algorithm?.mean_train_counts?.coop_added ?? "—";
    document.getElementById("mh-uscrn").textContent = ptKpi.n_uscrn ?? "190";

    const rows = getLeaderboardRows("overall");
    const sorted = [...rows].sort((a, b) => (a.block_rmse ?? 99) - (b.block_rmse ?? 99));
    const best = sorted[0];
    const idw = rows.find(r => r.method === "idw");
    const adapt = rows.find(r => r.method === "adaptive_meta") || best;

    if (best) {
      document.getElementById("kpi-top-method").textContent = METHOD_LABELS[best.method] || best.method;
      document.getElementById("kpi-top-note").textContent =
        `Block RMSE ${fmt(best.block_rmse, 3)} · R² ${fmt(best.block_r2, 3)} · Skill vs OK ${fmt(best.skill_vs_ok_pct, 1, true)}%`;
      document.getElementById("mh-best-skill").textContent = `${fmt(best.skill_vs_idw_pct, 1, true)}%`;
    }

    if (idw && adapt && idw.block_rmse && adapt.block_rmse) {
      const rmseDropPct = ((idw.block_rmse - adapt.block_rmse) / idw.block_rmse) * 100;
      document.getElementById("kpi-leap-val").textContent = `${rmseDropPct.toFixed(1)}%`;
      document.getElementById("kpi-leap-note").textContent =
        `IDW ${fmt(idw.block_rmse, 3)} → ${METHOD_LABELS[adapt.method]} ${fmt(adapt.block_rmse, 3)} RMSE (Block CV)`;
    }

    const uqBlk = p.by_cv?.block?.overall?.uq?.conformal_spatial_lw || {};
    const picp = num(uqBlk.picp);
    const mpiw = num(uqBlk.mpiw);
    document.getElementById("mh-picp").textContent = picp != null ? `${(picp * 100).toFixed(1)}%` : "—";
    document.getElementById("kpi-picp-val").textContent = picp != null ? `${(picp * 100).toFixed(1)}%` : "—";
    document.getElementById("kpi-picp-note").textContent =
      mpiw != null ? `Mean interval width ${mpiw.toFixed(3)} (target 90.0%)` : "Target coverage 90.0%";

    const c2i = ab.c2i_vs_i2c_jensen || {};
    const speiOk = c2i.spei3?.methods?.ok || c2i.spi3?.methods?.ok;
    const i2cRmse = num(speiOk?.i2c?.rmse);
    const c2iRmse = num(speiOk?.c2i?.rmse);
    const i2cCsi = num(speiOk?.i2c?.csi);
    const c2iCsi = num(speiOk?.c2i?.csi);
    document.getElementById("kpi-c2i-val").textContent =
      (i2cRmse != null && c2iRmse != null) ? `${i2cRmse.toFixed(2)} vs ${c2iRmse.toFixed(2)}` : "—";
    document.getElementById("kpi-c2i-note").textContent =
      (i2cCsi != null && c2iCsi != null)
        ? `SPEI-3 OK RMSE (I2C vs C2I) · D2+ CSI ${i2cCsi.toFixed(3)} vs ${c2iCsi.toFixed(3)}`
        : "SPEI-3 I2C (index-first) vs C2I (climate-first) RMSE";
  }

  function computeStationMetric(row) {
    const obs = num(row.obs);
    const preds = row.preds || {};
    const pred = num(preds[state.methodKey]);
    const idw = num(preds.idw);
    const ok = num(preds.ok);
    if (state.mapMode === "observed") return obs;
    if (obs === null || pred === null) return null;
    if (state.mapMode === "residual") return pred - obs;
    if (state.mapMode === "improvement_ok" && ok !== null) return Math.abs(ok - obs) - Math.abs(pred - obs);
    if (state.mapMode === "improvement_idw" && idw !== null) return Math.abs(idw - obs) - Math.abs(pred - obs);
    return Math.abs((idw ?? ok ?? pred) - obs) - Math.abs(pred - obs);
  }

  function renderConusMap() {
    const svg = d3.select("#conus-map-svg");
    svg.selectAll("*").remove();
    const width = 920, height = 560;
    const rows = getSnapshotRows();

    const projection = d3.geoAlbers()
      .parallels([29.5, 45.5])
      .rotate([96, 0])
      .center([0, 38.5])
      .fitExtent([[18, 16], [width - 18, height - 16]], state.conusGeo);

    const path = d3.geoPath(projection);

    svg.append("g")
      .selectAll("path")
      .data(state.conusGeo.features)
      .join("path")
      .attr("class", "conus-state")
      .attr("d", path);

    let domain, colors, unitLabel;
    if (state.mapMode === "observed") {
      domain = [-2.5, 0, 2.5];
      colors = [PALETTE.terracotta, "#EAE5D9", PALETTE.teal];
      unitLabel = `${INDEX_LABELS[state.indexKey] || state.indexKey} (z-score)`;
    } else if (state.mapMode === "residual") {
      domain = [-1.0, 0, 1.0];
      colors = [PALETTE.terracotta, "#EAE5D9", PALETTE.indigo];
      unitLabel = "Residual (Pred − Obs)";
    } else {
      domain = [-0.5, 0, 0.5];
      colors = [PALETTE.terracotta, "#EAE5D9", PALETTE.teal];
      unitLabel = state.mapMode === "improvement_ok" ? "|err_OK| − |err_Method| (+ wins)" : "|err_IDW| − |err_Method| (+ wins)";
    }
    const colorScale = d3.scaleLinear().domain(domain).range(colors).clamp(true);

    document.getElementById("legend-min").textContent = domain[0].toFixed(1);
    document.getElementById("legend-max").textContent = (domain[2] > 0 ? "+" : "") + domain[2].toFixed(1);
    document.getElementById("legend-unit").textContent = unitLabel;
    document.getElementById("legend-ramp").style.background =
      `linear-gradient(90deg, ${colors[0]}, ${colors[1]}, ${colors[2]})`;

    const pts = [];
    for (const r of rows) {
      const xy = projection([num(r.lon), num(r.lat)]);
      if (!xy) continue;
      pts.push({ row: r, xy, val: computeStationMetric(r) });
    }

    if (!state.selectedStationId && pts.length) {
      const tx = pts.find(p => p.row.station_id === "USH00411048") || pts.find(p => p.row.state === "TX") || pts[0];
      state.selectedStationId = tx.row.station_id;
    }

    svg.append("g")
      .selectAll("circle")
      .data(pts)
      .join("circle")
      .attr("class", p => `station-dot${p.row.station_id === state.selectedStationId ? " selected" : ""}`)
      .attr("cx", p => p.xy[0])
      .attr("cy", p => p.xy[1])
      .attr("r", p => p.row.station_id === state.selectedStationId ? 6.2 : 3.9)
      .attr("fill", p => p.val === null ? "#B8B2A4" : colorScale(p.val))
      .attr("stroke", "rgba(31,39,45,0.45)")
      .attr("stroke-width", 0.7)
      .on("mousemove", (evt, p) => {
        const preds = p.row.preds || {};
        const obs = num(p.row.obs);
        const pred = num(preds[state.methodKey]);
        showTooltip(
          `<strong>${esc(p.row.name || p.row.station_id)} (${esc(p.row.state || "")})</strong>` +
          `<div class="tip-meta">${esc(p.row.region || "")} · Elev ${Math.round(num(p.row.elev_m) || 0)} m</div>` +
          `<div class="tip-grid">` +
          `<span>Observed:</span><span>${fmt(obs, 3, true)}</span>` +
          `<span>${esc(METHOD_LABELS[state.methodKey] || state.methodKey)}:</span><span>${fmt(pred, 3, true)}</span>` +
          `<span>IDW / OK:</span><span>${fmt(preds.idw, 2, true)} / ${fmt(preds.ok, 2, true)}</span>` +
          `<span>Map Metric:</span><span>${fmt(p.val, 3, true)}</span>` +
          `</div>`,
          evt
        );
      })
      .on("mouseleave", hideTooltip)
      .on("click", (_, p) => {
        state.selectedStationId = p.row.station_id;
        renderConusMap();
      });

    const selected = pts.find(p => p.row.station_id === state.selectedStationId) || pts[0];
    if (selected) renderStationDossier(selected.row);
  }

  function renderStationDossier(row) {
    document.getElementById("dos-name").textContent = `${row.name || row.station_id}`;
    document.getElementById("dos-sub").textContent = `${row.station_id} · ${row.state || ""} · (${fmt(row.lat, 2)}, ${fmt(row.lon, 2)})`;
    document.getElementById("dos-region").textContent = row.region || "CONUS";

    const obs = num(row.obs);
    const preds = row.preds || {};
    const pred = num(preds[state.methodKey]);
    const lo = num(row.conformal_lo90);
    const hi = num(row.conformal_hi90);

    document.getElementById("dos-obs").textContent = fmt(obs, 3, true);
    document.getElementById("dos-obs-sub").textContent = INDEX_LABELS[state.indexKey] || state.indexKey;
    document.getElementById("dos-pred").textContent = fmt(pred, 3, true);
    document.getElementById("dos-err-sub").textContent =
      (obs !== null && pred !== null) ? `|err| = ${Math.abs(pred - obs).toFixed(3)}` : "—";
    document.getElementById("dos-ci").textContent = (lo !== null && hi !== null) ? `[${lo.toFixed(2)}, ${hi.toFixed(2)}]` : "—";
    const covered = (obs !== null && lo !== null && hi !== null) ? (obs >= lo && obs <= hi) : null;
    document.getElementById("dos-ci-sub").textContent = covered === null ? "—" : (covered ? "Obs inside 90% CI ✓" : "Obs outside 90% CI");
    document.getElementById("dos-elev").textContent = `${Math.round(num(row.elev_m) || 0)} m`;
    document.getElementById("dos-coast").textContent = `Relief ${Math.round(num(row.relief_150km_m) || 0)} m · Coast ${Math.round(num(row.coast_dist_km) || 0)} km`;
    document.getElementById("dos-snap-label").textContent = state.snapshotKey;
    document.getElementById("dos-lab-link").href =
      `lab.html?snapshot=${encodeURIComponent(state.snapshotKey)}&index=${encodeURIComponent(state.indexKey)}&station=${encodeURIComponent(row.station_id)}`;

    const box = d3.select("#dos-methods-viz");
    box.selectAll("*").remove();
    const showList = ["idw", "ok", "rk_elev", "gp_ard", "lgbm_rk", "deep_kriging", "adaptive_meta"];
    const entries = showList.filter(m => num(preds[m]) !== null).map(m => ({ m, v: num(preds[m]) }));
    if (entries.length) {
      const w = 360, h = entries.length * 24 + 26, ml = 116, mr = 18, mt = 8, mb = 18;
      const allVals = entries.map(e => e.v).concat(obs !== null ? [obs] : [], lo !== null ? [lo, hi] : []);
      const ext = d3.extent(allVals);
      const pad = Math.max(0.3, (ext[1] - ext[0]) * 0.15);
      const x = d3.scaleLinear().domain([ext[0] - pad, ext[1] + pad]).range([ml, w - mr]);
      const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);

      if (lo !== null && hi !== null) {
        svg.append("rect")
          .attr("x", x(lo)).attr("y", mt)
          .attr("width", Math.max(2, x(hi) - x(lo))).attr("height", h - mt - mb)
          .attr("fill", "#D6E7E6").attr("opacity", 0.55);
      }
      if (obs !== null) {
        svg.append("line")
          .attr("x1", x(obs)).attr("x2", x(obs)).attr("y1", mt).attr("y2", h - mb)
          .attr("stroke", PALETTE.terracotta).attr("stroke-width", 2).attr("stroke-dasharray", "3,2");
      }
      entries.forEach((e, i) => {
        const cy = mt + 14 + i * 24;
        svg.append("text").attr("x", ml - 6).attr("y", cy + 4).attr("text-anchor", "end")
          .attr("font-size", "10.5px").attr("font-family", "var(--font-mono)")
          .attr("fill", e.m === state.methodKey ? PALETTE.teal : PALETTE.inkSec)
          .attr("font-weight", e.m === state.methodKey ? "700" : "400")
          .text(METHOD_LABELS[e.m] || e.m);
        svg.append("circle").attr("cx", x(e.v)).attr("cy", cy).attr("r", e.m === state.methodKey ? 5 : 3.8)
          .attr("fill", e.m === state.methodKey ? PALETTE.teal : PALETTE.indigo);
      });
      svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x).ticks(4).tickSize(3))
        .selectAll("text").attr("font-size", "9.5px").attr("font-family", "var(--font-mono)");
    }

    const weights = row.adaptive_weights || {};
    const bar = document.getElementById("dos-weights-bar");
    const leg = document.getElementById("dos-weights-legend");
    const wEntries = Object.entries(weights).map(([k, v]) => [k, num(v) || 0]).filter(([, v]) => v > 0.001);
    if (wEntries.length) {
      bar.innerHTML = wEntries.map(([k, v]) =>
        `<div style="width:${(v * 100).toFixed(1)}%;background:${WEIGHT_COLORS[k] || PALETTE.muted};" title="${METHOD_LABELS[k] || k}: ${(v * 100).toFixed(1)}%"></div>`
      ).join("");
      leg.innerHTML = wEntries.map(([k, v]) =>
        `<span><span class="swatch" style="background:${WEIGHT_COLORS[k] || PALETTE.muted};"></span>${esc(METHOD_LABELS[k] || k)} <b class="mono">${(v * 100).toFixed(0)}%</b></span>`
      ).join("");
    } else {
      bar.innerHTML = "";
      leg.innerHTML = "<span class='mono'>Weights unavailable for this snapshot</span>";
    }
  }

  function renderSlopegraph() {
    const box = d3.select("#slopegraph-viz");
    box.selectAll("*").remove();
    const rows = getLeaderboardRows(state.slopeIndex);
    if (!rows.length) return;

    const w = 640, h = 440, ml = 135, mr = 155, mt = 32, mb = 26;
    const vals = [];
    rows.forEach(r => {
      if (r.rand_rmse != null) vals.push(r.rand_rmse);
      if (r.block_rmse != null) vals.push(r.block_rmse);
    });
    const ext = d3.extent(vals);
    const pad = Math.max(0.04, (ext[1] - ext[0]) * 0.12);
    const y = d3.scaleLinear().domain([ext[0] - pad, ext[1] + pad]).range([mt, h - mb]);
    const xL = ml + 30, xR = w - mr - 30;

    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);
    svg.append("line").attr("x1", xL).attr("x2", xL).attr("y1", mt).attr("y2", h - mb).attr("stroke", PALETTE.hairline).attr("stroke-width", 1.5);
    svg.append("line").attr("x1", xR).attr("x2", xR).attr("y1", mt).attr("y2", h - mb).attr("stroke", PALETTE.hairline).attr("stroke-width", 1.5);
    svg.append("text").attr("x", xL).attr("y", 18).attr("text-anchor", "middle").attr("font-size", "11px").attr("font-family", "var(--font-mono)").attr("font-weight", "600").text("Random 5-Fold RMSE");
    svg.append("text").attr("x", xR).attr("y", 18).attr("text-anchor", "middle").attr("font-size", "11px").attr("font-family", "var(--font-mono)").attr("font-weight", "600").text("Spatial-Block 5-Fold RMSE");

    const sortedR = [...rows].sort((a, b) => (a.block_rmse ?? 99) - (b.block_rmse ?? 99));
    sortedR.forEach((r, idx) => {
      const rV = r.rand_rmse, bV = r.block_rmse;
      if (rV === null || bV === null) return;
      const col = METHOD_TIER_COLORS[r.method] || PALETTE.muted;
      const isHero = r.method === "adaptive_meta" || r.method === "lgbm_rk" || r.method === "idw" || r.method === "ok";
      const g = svg.append("g").style("cursor", "pointer");

      g.append("line")
        .attr("x1", xL).attr("x2", xR).attr("y1", y(rV)).attr("y2", y(bV))
        .attr("stroke", col).attr("stroke-width", isHero ? 2.4 : 1.3).attr("opacity", isHero ? 0.92 : 0.55);

      g.append("circle").attr("cx", xL).attr("cy", y(rV)).attr("r", isHero ? 4.5 : 3.2).attr("fill", col);
      g.append("circle").attr("cx", xR).attr("cy", y(bV)).attr("r", isHero ? 4.5 : 3.2).attr("fill", col);

      if (isHero || idx < 4 || idx > sortedR.length - 3) {
        g.append("text").attr("x", xR + 8).attr("y", y(bV) + 3.5)
          .attr("font-size", "10.5px").attr("font-family", "var(--font-mono)").attr("fill", col).attr("font-weight", isHero ? "600" : "400")
          .text(`${METHOD_LABELS[r.method] || r.method} (${bV.toFixed(3)})`);
        g.append("text").attr("x", xL - 8).attr("y", y(rV) + 3.5).attr("text-anchor", "end")
          .attr("font-size", "10px").attr("font-family", "var(--font-mono)").attr("fill", PALETTE.inkSec)
          .text(`${rV.toFixed(3)}`);
      }

      g.on("mousemove", evt => {
        showTooltip(
          `<strong>${esc(METHOD_LABELS[r.method] || r.method)}</strong>` +
          `<div class="tip-meta">${esc(r.tier || "")}</div>` +
          `<div class="tip-grid">` +
          `<span>Random RMSE:</span><span>${fmt(rV, 4)}</span>` +
          `<span>Block RMSE:</span><span>${fmt(bV, 4)}</span>` +
          `<span>Generalization Gap:</span><span>${fmt(bV - rV, 4, true)}</span>` +
          `<span>Skill vs IDW:</span><span>${fmt(r.skill_vs_idw_pct, 1, true)}%</span>` +
          `<span>Skill vs OK:</span><span>${fmt(r.skill_vs_ok_pct, 1, true)}%</span>` +
          `<span>D2+ CSI:</span><span>${fmt(r.d2_csi, 3)}</span>` +
          `</div>`,
          evt
        );
      }).on("mouseleave", hideTooltip);
    });
  }

  function renderMatrix() {
    const box = d3.select("#matrix-viz");
    box.selectAll("*").remove();
    const blk = state.payload?.by_cv?.block || {};
    const byRegion = blk.by_region || {};
    const byRelief = blk.by_relief || {};

    // Render 7 Physiographic Regions + 3 Relief Tiers side-by-side summary rows
    const regNames = Object.keys(byRegion);
    const relKeys = ["low_<100m", "mod_100_400m", "high_>400m"].filter(k => byRelief[k]?.methods);
    const items = [];
    regNames.forEach(reg => {
      const m = byRegion[reg]?.methods?.[state.matrixMethod];
      if (m) items.push({ group: "Region", label: reg, m });
    });
    relKeys.forEach(rk => {
      const m = byRelief[rk]?.methods?.[state.matrixMethod];
      const lbl = rk === "low_<100m" ? "Relief <100 m" : (rk === "mod_100_400m" ? "Relief 100–400 m" : "Relief >400 m");
      if (m) items.push({ group: "Relief", label: lbl, m });
    });

    if (!items.length) {
      box.append("div").attr("class", "mono").style("padding", "18px").text("Region & relief breakdown unavailable.");
      return;
    }

    const metricKey = state.matrixMetric;
    const getVal = m => {
      if (metricKey === "rmse") return num(m.rmse);
      if (metricKey === "skill_vs_ok") return num(m.skill_vs_ok) != null ? num(m.skill_vs_ok) * 100 : null;
      return num(m.skill_vs_idw) != null ? num(m.skill_vs_idw) * 100 : null;
    };

    const w = 640, h = items.length * 32 + 44, ml = 195, mr = 64, mt = 20, mb = 24;
    const vals = items.map(it => getVal(it.m)).filter(v => v !== null);
    const minV = metricKey === "rmse" ? 0 : Math.min(0, d3.min(vals) || -10);
    const maxV = Math.max(metricKey === "rmse" ? 1.0 : 25, d3.max(vals) || 10);
    const x = d3.scaleLinear().domain([minV, maxV]).range([ml, w - mr]);

    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);
    if (minV < 0) {
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", mt).attr("y2", h - mb)
        .attr("stroke", PALETTE.inkSec).attr("stroke-width", 1);
    }

    items.forEach((it, i) => {
      const cy = mt + 14 + i * 32;
      const v = getVal(it.m);
      const col = metricKey === "rmse"
        ? (it.group === "Relief" ? PALETTE.indigo : PALETTE.teal)
        : (v >= 0 ? PALETTE.teal : PALETTE.terracotta);
      svg.append("text").attr("x", ml - 8).attr("y", cy + 4).attr("text-anchor", "end")
        .attr("font-size", "11px").attr("font-family", it.group === "Relief" ? "var(--font-mono)" : "var(--font-sans)")
        .attr("font-weight", it.group === "Relief" ? "600" : "400").attr("fill", PALETTE.ink)
        .text(it.label);

      if (v !== null) {
        const bx = v >= 0 ? x(0) : x(v);
        const bw = Math.max(2, Math.abs(x(v) - x(0)));
        svg.append("rect").attr("x", bx).attr("y", cy - 9).attr("width", bw).attr("height", 18).attr("rx", 3).attr("fill", col)
          .on("mousemove", evt => {
            showTooltip(
              `<strong>${esc(it.label)}</strong>` +
              `<div class="tip-meta">${esc(METHOD_LABELS[state.matrixMethod])}</div>` +
              `<div class="tip-grid">` +
              `<span>Block RMSE:</span><span>${fmt(it.m.rmse, 3)}</span>` +
              `<span>Skill vs IDW:</span><span>${fmt((it.m.skill_vs_idw || 0) * 100, 1, true)}%</span>` +
              `<span>Skill vs OK:</span><span>${fmt((it.m.skill_vs_ok || 0) * 100, 1, true)}%</span>` +
              `<span>D2+ CSI:</span><span>${fmt(it.m.csi, 3)}</span>` +
              `</div>`,
              evt
            );
          }).on("mouseleave", hideTooltip);
        svg.append("text").attr("x", (v >= 0 ? bx + bw + 5 : bx - 5)).attr("y", cy + 4)
          .attr("text-anchor", v >= 0 ? "start" : "end")
          .attr("font-family", "var(--font-mono)").attr("font-size", "10.5px").attr("font-weight", "600").attr("fill", col)
          .text(metricKey === "rmse" ? v.toFixed(3) : `${v > 0 ? "+" : ""}${v.toFixed(1)}%`);
      }
    });

    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x).ticks(5))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "9.5px");
  }

  function renderThinning() {
    const box = d3.select("#thinning-viz");
    box.selectAll("*").remove();
    const ab = state.ablations || {};
    const thin = ab.station_density_thinning || {};
    const byFrac = thin.by_fraction || {};
    const fracKeys = Object.keys(byFrac);
    if (!fracKeys.length) {
      box.append("div").attr("class", "mono").style("padding", "18px").text("Station thinning curve awaiting ablations_summary.json.");
      return;
    }

    const w = 640, h = 340, ml = 54, mr = 24, mt = 28, mb = 44;
    const x = d3.scaleLog().domain([10, 260]).range([ml, w - mr]).clamp(true);
    const methods = ["idw", "ok", "rk_elev", "lgbm_rk", "adaptive_meta"];

    const series = new Map(methods.map(m => [m, []]));
    fracKeys.forEach(fk => {
      const f = byFrac[fk];
      const sp = num(f.mean_nn_km);
      const pct = Math.round((num(f.fraction) || 1) * 100);
      if (!sp) return;
      methods.forEach(m => {
        const rmse = num(f.methods?.[m]?.overall_rmse);
        if (rmse !== null) series.get(m).push({ sp, rmse, pct });
      });
    });

    const allY = [];
    series.forEach(arr => arr.forEach(p => { if (p.rmse != null) allY.push(p.rmse); }));
    const yExt = d3.extent(allY);
    const y = d3.scaleLinear().domain([Math.max(0, (yExt[0] || 0.3) - 0.06), (yExt[1] || 1.0) + 0.06]).range([h - mb, mt]);

    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);
    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x).tickValues([12, 28, 48, 70, 140, 220]).tickFormat(d => `${d} km`))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "10px");
    svg.append("g").attr("transform", `translate(${ml},0)`).call(d3.axisLeft(y).ticks(5))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "10px");

    const markers = thin.hydro_network_markers || [];
    markers.forEach((mk, idx) => {
      const sp = num(mk.approx_spacing_km);
      if (!sp) return;
      svg.append("line").attr("x1", x(sp)).attr("x2", x(sp)).attr("y1", mt).attr("y2", h - mb)
        .attr("stroke", PALETTE.ochre).attr("stroke-dasharray", "4,3").attr("opacity", 0.72);
      svg.append("text").attr("x", x(sp) + 3).attr("y", mt + 10 + (idx % 3) * 13)
        .attr("font-family", "var(--font-mono)").attr("font-size", "9px").attr("fill", PALETTE.ochre)
        .text(mk.label.split(" (")[0]);
    });

    const line = d3.line().x(d => x(d.sp)).y(d => y(d.rmse));
    series.forEach((arr, m) => {
      const clean = arr.filter(d => d.rmse != null).sort((a, b) => a.sp - b.sp);
      if (!clean.length) return;
      const col = METHOD_TIER_COLORS[m] || PALETTE.muted;
      svg.append("path").datum(clean).attr("fill", "none").attr("stroke", col).attr("stroke-width", m === "adaptive_meta" ? 2.8 : 1.8).attr("d", line);
      svg.selectAll(null).data(clean).join("circle").attr("cx", d => x(d.sp)).attr("cy", d => y(d.rmse)).attr("r", 3.5).attr("fill", col)
        .on("mousemove", (evt, d) => showTooltip(`<strong>${METHOD_LABELS[m] || m}</strong><div class="tip-grid"><span>Density:</span><span>${d.pct}% (~${d.sp.toFixed(1)} km)</span><span>RMSE:</span><span>${d.rmse.toFixed(3)}</span></div>`, evt))
        .on("mouseleave", hideTooltip);
    });
  }

  function renderC2I() {
    const box = d3.select("#c2i-viz");
    box.selectAll("*").remove();
    const ab = state.ablations || {};
    const c2i = ab.c2i_vs_i2c_jensen || {};
    const rows = ["spi3", "spei3"].filter(k => c2i[k]?.methods).map(k => {
      const m = c2i[k].methods.adaptive_meta || c2i[k].methods.ok || Object.values(c2i[k].methods)[0];
      return { index: k, c2i_csi: num(m?.c2i?.csi), i2c_csi: num(m?.i2c?.csi), c2i_ratio: num(m?.c2i?.d2_freq_ratio), i2c_ratio: num(m?.i2c?.d2_freq_ratio) };
    });
    if (!rows.length) return;

    const w = 310, h = 250, ml = 46, mr = 14, mt = 24, mb = 36;
    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);
    const groups = rows.map(r => r.index.toUpperCase());
    const x0 = d3.scaleBand().domain(groups).range([ml, w - mr]).padding(0.28);
    const x1 = d3.scaleBand().domain(["C2I", "I2C"]).range([0, x0.bandwidth()]).padding(0.14);
    const maxV = d3.max(rows, r => Math.max(r.c2i_csi || 0, r.i2c_csi || 0, 0.5)) * 1.15;
    const y = d3.scaleLinear().domain([0, maxV]).range([h - mb, mt]);

    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x0)).selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "10px");
    svg.append("g").attr("transform", `translate(${ml},0)`).call(d3.axisLeft(y).ticks(4)).selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "9.5px");
    svg.append("text").attr("x", ml).attr("y", 14).attr("font-family", "var(--font-mono)").attr("font-size", "10px").attr("font-weight", "600").text("D2+ CSI: C2I vs I2C");

    rows.forEach(r => {
      const k = r.index.toUpperCase();
      [["C2I", r.c2i_csi, r.c2i_ratio, PALETTE.terracotta], ["I2C", r.i2c_csi, r.i2c_ratio, PALETTE.teal]].forEach(([lbl, v, ratio, col]) => {
        if (v == null) return;
        svg.append("rect")
          .attr("x", x0(k) + x1(lbl)).attr("y", y(v)).attr("width", x1.bandwidth()).attr("height", y(0) - y(v)).attr("rx", 3)
          .attr("fill", col)
          .on("mousemove", evt => showTooltip(`<strong>${k} · ${lbl}</strong><div class="tip-grid"><span>D2+ CSI:</span><span>${v.toFixed(3)}</span><span>D2+ Freq Ratio:</span><span>${ratio != null ? ratio.toFixed(2) + "×" : "—"}</span></div>`, evt))
          .on("mouseleave", hideTooltip);
      });
    });
  }

  function renderUscrn() {
    const box = d3.select("#uscrn-viz");
    box.selectAll("*").remove();
    const ab = state.ablations || {};
    const mat = ab.cross_network_uscrn?.soil_moisture_observed_matrix || {};
    const indices = Object.keys(mat);
    if (!indices.length) return;

    const depthList = ["sm5_anom", "sm20_anom", "sm50_anom"];
    const cells = [];
    indices.forEach(idx => {
      depthList.forEach(d => {
        const r = num(mat[idx]?.[d]?.pearson_r);
        if (r !== null) cells.push({ index: idx, depth: d, r, rho: num(mat[idx]?.[d]?.spearman_rho) });
      });
    });

    const w = 310, h = 250, ml = 62, mr = 10, mt = 24, mb = 26;
    const x = d3.scaleBand().domain(depthList).range([ml, w - mr]).padding(0.08);
    const y = d3.scaleBand().domain(indices).range([mt, h - mb]).padding(0.1);
    const col = d3.scaleLinear().domain([0, 0.35, 0.7]).range(["#EAE5D9", PALETTE.ochre, PALETTE.teal]).clamp(true);

    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);
    svg.append("text").attr("x", ml).attr("y", 14).attr("font-family", "var(--font-mono)").attr("font-size", "10px").attr("font-weight", "600").text("USCRN Soil Moisture r");
    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x).tickFormat(d => d.replace("_anom", ""))).selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "9.5px");
    svg.append("g").attr("transform", `translate(${ml},0)`).call(d3.axisLeft(y).tickFormat(d => d.toUpperCase())).selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "9.5px");

    svg.selectAll(null).data(cells).join("g").each(function (c) {
      const g = d3.select(this);
      g.append("rect").attr("x", x(c.depth)).attr("y", y(c.index)).attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("rx", 3)
        .attr("fill", col(Math.abs(c.r)))
        .on("mousemove", evt => showTooltip(`<strong>${c.index.toUpperCase()} vs ${c.depth}</strong><div class="tip-grid"><span>Pearson r:</span><span>${c.r.toFixed(3)}</span><span>Spearman ρ:</span><span>${fmt(c.rho, 3)}</span></div>`, evt))
        .on("mouseleave", hideTooltip);
      g.append("text").attr("x", x(c.depth) + x.bandwidth() / 2).attr("y", y(c.index) + y.bandwidth() / 2 + 3.5)
        .attr("text-anchor", "middle").attr("font-family", "var(--font-mono)").attr("font-size", "9.5px").attr("font-weight", "600")
        .text(c.r.toFixed(2));
    });
  }

  function renderDensityVsAlgo() {
    const box = d3.select("#density-vs-algo-viz");
    box.selectAll("*").remove();
    const ab = state.ablations || {};
    const arms = ab.density_vs_algorithm?.arms || {};
    const items = Object.entries(arms).map(([id, v]) => ({
      id,
      label: v.label || id,
      rmse: num(v.rmse),
      is2026: /2026/.test(v.label || id)
    })).filter(d => d.rmse !== null);

    if (!items.length) {
      box.append("div").attr("class", "mono").style("padding", "18px").text("Awaiting density_vs_algorithm results in ablations_summary.json.");
      return;
    }

    const w = 620, h = items.length * 34 + 44, ml = 235, mr = 48, mt = 14, mb = 26;
    const maxV = d3.max(items, d => d.rmse) * 1.15;
    const x = d3.scaleLinear().domain([0, maxV]).range([ml, w - mr]);
    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);

    items.forEach((it, i) => {
      const cy = mt + 16 + i * 34;
      const col = it.is2026 ? PALETTE.teal : PALETTE.terracotta;
      svg.append("text").attr("x", ml - 8).attr("y", cy + 4).attr("text-anchor", "end")
        .attr("font-family", "var(--font-mono)").attr("font-size", "10.5px").attr("fill", PALETTE.ink)
        .text(it.label);
      svg.append("rect").attr("x", ml).attr("y", cy - 9).attr("width", Math.max(2, x(it.rmse) - ml)).attr("height", 18).attr("rx", 3).attr("fill", col);
      svg.append("text").attr("x", x(it.rmse) + 6).attr("y", cy + 4)
        .attr("font-family", "var(--font-mono)").attr("font-size", "10.5px").attr("font-weight", "600").attr("fill", col)
        .text(it.rmse.toFixed(3));
    });
    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x).ticks(5))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "10px");
  }

  function renderCrossNetwork() {
    const box = d3.select("#cross-network-viz");
    box.selectAll("*").remove();
    const ab = state.ablations || {};
    const coop = ab.coop_cross_network?.overall_methods || {};
    const uscrn = ab.cross_network_uscrn?.overall_methods || {};
    const keys = [...new Set(Object.keys(coop).concat(Object.keys(uscrn)))];
    const rows = keys.filter(m => coop[m] || uscrn[m]).map(m => ({
      method: m,
      coop: num(coop[m]?.rmse),
      uscrn: num(uscrn[m]?.rmse)
    })).filter(r => r.coop !== null || r.uscrn !== null);

    if (!rows.length) {
      box.append("div").attr("class", "mono").style("padding", "18px").text("Awaiting coop_cross_network / cross_network_uscrn results.");
      return;
    }

    const w = 620, h = 280, ml = 50, mr = 18, mt = 24, mb = 56;
    const x0 = d3.scaleBand().domain(rows.map(r => r.method)).range([ml, w - mr]).padding(0.24);
    const x1 = d3.scaleBand().domain(["coop", "uscrn"]).range([0, x0.bandwidth()]).padding(0.12);
    const maxY = d3.max(rows, r => Math.max(r.coop || 0, r.uscrn || 0, 0.5)) * 1.15;
    const y = d3.scaleLinear().domain([0, maxY]).range([h - mb, mt]);

    const svg = box.append("svg").attr("viewBox", `0 0 ${w} ${h}`);
    svg.append("g").attr("transform", `translate(0,${h - mb})`).call(d3.axisBottom(x0).tickFormat(m => METHOD_LABELS[m] || m))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "9.5px").attr("transform", "rotate(-18)").style("text-anchor", "end");
    svg.append("g").attr("transform", `translate(${ml},0)`).call(d3.axisLeft(y).ticks(5))
      .selectAll("text").attr("font-family", "var(--font-mono)").attr("font-size", "9.5px");

    rows.forEach(r => {
      [["coop", r.coop, PALETTE.indigo, "USHCN → COOP"], ["uscrn", r.uscrn, PALETTE.teal, "USHCN → USCRN"]].forEach(([k, v, col, lbl]) => {
        if (v == null) return;
        svg.append("rect").attr("x", x0(r.method) + x1(k)).attr("y", y(v)).attr("width", x1.bandwidth()).attr("height", y(0) - y(v)).attr("rx", 3)
          .attr("fill", col)
          .on("mousemove", evt => showTooltip(`<strong>${METHOD_LABELS[r.method] || r.method} · ${lbl}</strong><div class="tip-grid"><span>RMSE:</span><span>${v.toFixed(3)}</span></div>`, evt))
          .on("mouseleave", hideTooltip);
      });
    });
  }

  function renderSurprises() {
    const grid = document.getElementById("surprises-grid");
    const surprises = (state.payload?.surprises || []).concat(state.ablations?.surprises || []);
    const seen = new Set();
    const unique = surprises.filter(s => {
      const key = s.id || s.title || JSON.stringify(s);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
    if (!unique.length) {
      grid.innerHTML = "<div class='surprise-card'><div class='surprise-kicker'>Notice</div><h4>No surprises logged</h4></div>";
      return;
    }
    grid.innerHTML = unique.map((s, i) => {
      const cls = i % 3 === 0 ? "kind-win" : (i % 3 === 1 ? "kind-warn" : "kind-info");
      return `<article class="surprise-card ${cls}">
        <div class="surprise-kicker">${esc(s.category || s.id || `Empirical Finding ${i + 1}`)}</div>
        <h4>${esc(s.title || s.headline || "Finding")}</h4>
        <p>${esc(s.summary || s.detail || s.text || "")}</p>
      </article>`;
    }).join("");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
