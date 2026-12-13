/* DroughtInterpLab — Machine-Synced Research Monograph Renderer */
(function () {
  "use strict";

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

  async function init() {
    try {
      const resp = await fetch("data/paper_tables.json");
      if (!resp.ok) throw new Error(`data/paper_tables.json (${resp.status})`);
      const data = await resp.json();

      hydrateHeader(data);
      renderProvenance(data);
      renderLeaderboard(data);
      renderRegions(data);
      renderThinning(data);
      renderConformal(data);
      renderSurprises(data);

      document.getElementById("paper-footer-status").textContent =
        `Synced from paper_tables.json · ${data.meta?.generated_utc || "Ready"}`;
    } catch (err) {
      const banner = document.getElementById("paper-alert");
      banner.hidden = false;
      banner.textContent = `Monograph data pending: ${err.message}. Run Stage 05 (05_build_paper.py) and copy paper_tables.json into web/data/.`;
      document.getElementById("paper-footer-status").textContent = "Awaiting paper_tables.json";
    }
  }

  function hydrateHeader(data) {
    const k = data.kpis || {};
    const m = data.meta || {};
    document.getElementById("pm-ushcn").textContent = k.n_ushcn ?? m.n_ushcn ?? "—";
    document.getElementById("pm-coop").textContent = k.n_coop ?? m.n_coop ?? "—";
    document.getElementById("pm-uscrn").textContent = k.n_uscrn ?? m.n_uscrn ?? "—";
    if (document.getElementById("paper-n-months") && (k.n_months ?? m.n_months)) {
      document.getElementById("paper-n-months").textContent = k.n_months ?? m.n_months;
    }
    const picp = num(k.conformal_block_picp ?? k.picp_90);
    document.getElementById("pm-picp").textContent = picp != null ? `${(picp * 100).toFixed(1)}%` : "—";
    document.getElementById("paper-gen-ts").textContent = m.generated_utc || "—";

    if (data.abstract_html) {
      document.getElementById("paper-abstract-text").innerHTML = data.abstract_html;
    } else if (data.abstract) {
      document.getElementById("paper-abstract-text").textContent = data.abstract;
    }

    document.getElementById("pk-best").textContent = k.best_block_method || "—";
    document.getElementById("pk-best-sub").textContent =
      k.best_block_rmse != null ? `Block RMSE ${fmt(k.best_block_rmse, 3)} · R² ${fmt(k.best_block_r2, 3)}` : "Spatial-Block 5-Fold CV";
    document.getElementById("pk-gain").textContent =
      k.skill_vs_idw_pct != null ? `${fmt(k.skill_vs_idw_pct, 1, true)}%` : "—";
    document.getElementById("pk-gain-sub").textContent =
      k.skill_vs_ok_pct != null ? `${fmt(k.skill_vs_ok_pct, 1, true)}% vs Ordinary Kriging` : "RMSE reduction vs 2012 IDW";
    document.getElementById("pk-picp").textContent = picp != null ? `${(picp * 100).toFixed(1)}%` : "—";
    document.getElementById("pk-picp-sub").textContent =
      k.conformal_block_mpiw != null ? `MPIW ${fmt(k.conformal_block_mpiw, 3)} (target 90%)` : "Nominal 90% coverage";
    document.getElementById("pk-c2i").textContent =
      k.c2i_tail_bias_pct != null ? `${fmt(k.c2i_tail_bias_pct, 1, true)}%` : (k.c2i_csi_drop != null ? fmt(k.c2i_csi_drop, 3) : "—");
    document.getElementById("pk-c2i-sub").textContent = "D2+ extreme tail compression under C2I gridding";
  }

  function renderProvenance(data) {
    const tbody = document.querySelector("#tbl-provenance tbody");
    const rows = data.provenance || [];
    tbody.innerHTML = rows.map(r =>
      `<tr>
        <td><strong>${esc(r.layer || r.dataset)}</strong></td>
        <td>${esc(r.scope || r.resolution || "")}</td>
        <td class="mono">${esc(r.span || "")}</td>
        <td>${esc(r.note || "")}</td>
      </tr>`
    ).join("");
  }

  function renderLeaderboard(data) {
    const tbody = document.querySelector("#tbl-leaderboard tbody");
    const rows = data.leaderboard || [];
    tbody.innerHTML = rows.map(r =>
      `<tr>
        <td><strong>${esc(r.label || r.method)}</strong></td>
        <td>${esc(r.tier || "")}</td>
        <td class="mono">${fmt(r.rand_rmse, 3)}</td>
        <td class="mono"><strong>${fmt(r.block_rmse, 3)}</strong></td>
        <td class="mono">${fmt(r.block_mae, 3)}</td>
        <td class="mono">${fmt(r.block_r2, 3)}</td>
        <td class="mono">${fmt(r.skill_vs_idw_pct ?? r.skill_vs_idw, 1, true)}%</td>
        <td class="mono">${fmt(r.skill_vs_ok_pct ?? r.skill_vs_ok, 1, true)}%</td>
        <td class="mono">${fmt(r.d2_csi ?? r.csi, 3)}</td>
        <td class="mono">${r.runtime_ms != null ? Math.round(r.runtime_ms) : "—"}</td>
      </tr>`
    ).join("");
  }

  function renderRegions(data) {
    const tbody = document.querySelector("#tbl-regions tbody");
    const rows = data.regions || [];
    tbody.innerHTML = rows.map(r =>
      `<tr>
        <td><strong>${esc(r.region)}</strong></td>
        <td class="mono">${r.n_stations ?? "—"}</td>
        <td class="mono">${fmt(r.idw_rmse, 3)}</td>
        <td class="mono">${fmt(r.ok_rmse, 3)}</td>
        <td>${esc(r.best_method || "—")}</td>
        <td class="mono">${fmt(r.best_rmse, 3)}</td>
        <td class="mono">${fmt(r.gain_vs_ok_pct, 1, true)}%</td>
      </tr>`
    ).join("");
  }

  function renderThinning(data) {
    const tbody = document.querySelector("#tbl-thinning tbody");
    const rows = data.thinning || [];
    tbody.innerHTML = rows.map(r =>
      `<tr>
        <td class="mono">${r.density_pct != null ? `${r.density_pct}%` : "—"}</td>
        <td class="mono">${r.spacing_km != null ? `${Math.round(r.spacing_km)} km` : "—"}</td>
        <td class="mono">${fmt(r.idw, 3)}</td>
        <td class="mono">${fmt(r.ok, 3)}</td>
        <td class="mono">${fmt(r.lgbm_rk, 3)}</td>
        <td class="mono"><strong>${fmt(r.adaptive_meta, 3)}</strong></td>
      </tr>`
    ).join("");
  }

  function renderConformal(data) {
    const tbody = document.querySelector("#tbl-conformal tbody");
    const rows = data.conformal || [];
    tbody.innerHTML = rows.map(r =>
      `<tr>
        <td><strong>${esc(r.method || r.name)}</strong></td>
        <td class="mono">${r.rand_picp != null ? `${(r.rand_picp * 100).toFixed(1)}%` : "—"}</td>
        <td class="mono">${fmt(r.rand_mpiw, 3)}</td>
        <td class="mono"><strong>${r.block_picp != null ? `${(r.block_picp * 100).toFixed(1)}%` : "—"}</strong></td>
        <td class="mono">${fmt(r.block_mpiw, 3)}</td>
      </tr>`
    ).join("");
  }

  function renderSurprises(data) {
    const grid = document.getElementById("paper-surprises");
    const items = data.surprises || [];
    grid.innerHTML = items.map((s, i) => {
      const cls = i % 3 === 0 ? "kind-win" : (i % 3 === 1 ? "kind-warn" : "kind-info");
      return `<article class="surprise-card ${cls}">
        <div class="surprise-kicker">${esc(s.category || `Finding ${i + 1}`)}</div>
        <h4>${esc(s.title || s.headline || "Empirical Finding")}</h4>
        <p>${esc(s.detail || s.summary || s.text || "")}</p>
      </article>`;
    }).join("");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
