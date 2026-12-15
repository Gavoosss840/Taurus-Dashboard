/* ── Taurus Dashboard — logique d'interface ─────────────────────────────
   Vanilla JavaScript, sans dépendance ni étape de compilation : le fichier
   est servi tel quel par FastAPI.                                          */

"use strict";

const el = (id) => document.getElementById(id);

const dom = {
  form:        el("search-form"),
  input:       el("ticker"),
  submit:      el("submit-button"),
  loading:     el("loading"),
  loadingText: el("loading-text"),
  error:       el("error"),
  errorMsg:    el("error-message"),
  result:      el("result"),
  methodPanel: el("method-panel"),
  methodToggle: el("method-toggle"),
  methodWeights: el("method-weights"),
  refresh:     el("refresh-button"),
  diagButton:  el("diagnostics-button"),
  diagPanel:   el("diagnostics"),
  diagBody:    el("diagnostics-body"),
};

let lastTicker = "";

/* ── Formatage ─────────────────────────────────────────────────────────── */

const NBSP = " ";   // espace fine insécable, séparateur de milliers

function formatNumber(value, decimals = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/d";
  return value.toLocaleString("fr-FR", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function formatPrice(value, currency) {
  if (value === null || value === undefined) return "n/d";
  const symbol = { USD: "$", EUR: "€", GBP: "£" }[currency] || "";
  return symbol + formatNumber(value, 2);
}

function formatPercent(value, decimals = 1, signed = true) {
  if (value === null || value === undefined) return "n/d";
  const sign = signed && value > 0 ? "+" : "";
  return `${sign}${formatNumber(value, decimals)}${NBSP}%`;
}

function formatAmount(value, currency) {
  if (value === null || value === undefined) return "n/d";
  const symbol = { USD: "$", EUR: "€", GBP: "£" }[currency] || "";
  const abs = Math.abs(value);
  if (abs >= 1e12) return `${symbol}${formatNumber(value / 1e12, 2)}${NBSP}Bn`;
  if (abs >= 1e9)  return `${symbol}${formatNumber(value / 1e9, 1)}${NBSP}Md`;
  if (abs >= 1e6)  return `${symbol}${formatNumber(value / 1e6, 1)}${NBSP}M`;
  return symbol + formatNumber(value, 0);
}

/* Classe CSS dérivée du verdict, utilisée pour la couleur. */
function verdictKey(verdict) {
  if (verdict === "SOUS-ÉVALUÉE") return "under";
  if (verdict === "SUR-ÉVALUÉE")  return "over";
  return "fair";
}

/* ── Bascule d'affichage ───────────────────────────────────────────────── */

function show(node)  { node.hidden = false; }
function hide(node)  { node.hidden = true; }

function setBusy(busy, ticker) {
  dom.submit.disabled = busy;
  dom.submit.textContent = busy ? "Analyse…" : "Analyser";
  if (busy) {
    dom.loadingText.textContent =
      `Analyse de ${ticker} — téléchargement des cours, des facteurs ` +
      `Fama-French et des comptes déposés à la SEC…`;
    show(dom.loading);
    hide(dom.error);
    hide(dom.result);
  } else {
    hide(dom.loading);
  }
}

function showError(message) {
  dom.errorMsg.textContent = message;
  show(dom.error);
  hide(dom.result);
}

/* ── Rendu du verdict ──────────────────────────────────────────────────── */

function renderVerdict(data) {
  const key = verdictKey(data.verdict);
  const card = el("verdict-card");
  card.dataset.verdict = key;

  el("company-name").textContent = data.company_name || data.ticker;
  el("ticker-badge").textContent = data.ticker;
  el("sector").textContent = translateSector(data.sector);
  el("region").textContent = data.region_label || "—";
  el("verdict-label").textContent = data.verdict_label;
  el("verdict-score").textContent =
    `score composite ${data.composite_score >= 0 ? "+" : ""}${formatNumber(data.composite_score, 2)}`;
  el("summary").textContent = data.summary;

  /* La jauge couvre [-2, +2] : les bornes du score de chaque pilier. */
  const clamped = Math.max(-2, Math.min(2, data.composite_score ?? 0));
  el("gauge-needle").style.left = `${((clamped + 2) / 4) * 100}%`;

  el("metric-price").textContent = formatPrice(data.price, data.currency);

  const valuation = (data.pillars || []).find((p) => p.key === "valuation");
  const vd = (valuation && valuation.details) || {};

  /* Jamais un nombre nu. Un prix sans sa fourchette se lit comme une mesure,
     et un flux de trésorerie actualisé n'en est pas une : en mode estimé la
     demi-largeur vaut 15 à 30 %, parce qu'un point de taux déplace la valeur
     de 15 à 20 % et qu'un point EST l'erreur d'estimation ordinaire. */
  const fair = el("metric-fair");
  if (data.fair_value !== null && data.fair_value !== undefined) {
    const centre = formatPrice(data.fair_value, data.currency);
    if (data.fair_value_low != null && data.fair_value_high != null) {
      fair.textContent = centre;
      fair.title =
        `Fourchette ${formatPrice(data.fair_value_low, data.currency)} – `
        + `${formatPrice(data.fair_value_high, data.currency)}`
        + (data.fair_value_band_pct != null
            ? ` (±${formatNumber(data.fair_value_band_pct, 1)}${NBSP}%)` : "");
      const sub = document.createElement("span");
      sub.className = "metric-range";
      sub.textContent =
        `${formatPrice(data.fair_value_low, data.currency)} – `
        + `${formatPrice(data.fair_value_high, data.currency)}`;
      fair.appendChild(document.createElement("br"));
      fair.appendChild(sub);
    } else {
      fair.textContent = centre;
      fair.title = "";
    }
  } else {
    fair.textContent = vd.likely_quota ? "quota épuisé" : "non valorisée";
    fair.title = (valuation && valuation.explanation) || "";
  }

  const upside = el("metric-upside");
  if (data.upside_pct !== null && data.upside_pct !== undefined) {
    upside.textContent = formatPercent(data.upside_pct, 1);
    upside.className = data.upside_pct > 0 ? "positive" : "negative";
    /* RÈGLE 2 — un RANG, pas un verdict. Au taux exigé presque tout ressort
       surévalué : c'est mécanique, pas un signal de vente. « La moins chère
       des sept » tient, parce que l'hypothèse de taux est partagée et s'annule
       dans la comparaison ; « surévaluée de 40 % » ne tient pas. */
    upside.title =
      "À lire comme un RANG, pas comme un verdict. Au taux exigé, presque "
      + "tout ressort surévalué — c'est mécanique. « La moins chère des sept » "
      + "tient, parce que l'hypothèse de taux est partagée et s'annule dans la "
      + "comparaison ; « surévaluée de 40 % » veut dire « surévaluée de 40 % "
      + "SI ce taux est le bon », et deux points de moins changent la réponse.";
  } else {
    upside.textContent = "—";
    upside.className = "";
  }

  /* RÈGLE 1 — le taux s'affiche À CÔTÉ du prix, jamais caché dans un réglage.
     « 136,53 ± 7,2 % à 10,79 % » est complet. Un point de taux en plus déplace
     le prix de 12 % : sans le taux, la fourchette ment par omission. */
  const band = el("metric-band");
  if (data.required_return_used != null) {
    const estime = data.valuation_mode !== "required";
    band.textContent = formatPercent(data.required_return_used * 100, 2)
      + (estime ? `${NBSP}⚠` : "");
    band.className = estime ? "negative" : "";
    band.title = estime
      ? "MODE ESTIMÉ — ce n'est pas celui que le tableau de bord doit "
        + "utiliser. Sa fourchette fait 15 à 30 % par construction, contre "
        + "environ 5 % en mode exigé, et il télécharge le panel entier d'un "
        + "univers. Le taux exigé n'a pas pu être résolu : fixez "
        + "TAURUS_REQUIRED_RETURN."
      : (vd.rate_source === "configuration"
          ? "Taux de rendement exigé, que vous avez fixé. Son erreur sort du "
            + "calcul : il ne reste que l'incertitude sur la croissance, d'où "
            + "une fourchette d'environ 5 %."
          : "Taux exigé suggéré par l'algorithme : taux sans risque plus prime "
            + "de marché de long terme. Même seuil pour toutes les sociétés, "
            + "donc son erreur sort du calcul — au prix d'ignorer le risque "
            + "propre à chaque société.");
  } else {
    band.textContent = "—";
    band.className = "";
    band.title = (valuation && valuation.explanation) || "";
  }

  /* RÈGLE 3 — les notes du modèle et la part de valeur terminale s'affichent.
     Au-dessus de 75 %, le prix est une hypothèse sur la perpétuité et non une
     analyse des dix prochaines années : Toyota sort à +40,5 % avec ±1,9 % de
     fourchette et 87 % de valeur terminale, ce qui sans la note ressemble à
     une occasion sûre. */
  const alerte = el("valuation-alert");
  if (alerte) {
    const notes = Array.isArray(vd.notes) ? vd.notes.slice() : [];
    if (vd.band_note) {
      notes.unshift(
        "Erreur de configuration : mode « taux estimé », fourchette 15 à 30 % "
        + "par construction. Fixez TAURUS_REQUIRED_RETURN.");
    }
    if (vd.terminal_share != null && vd.terminal_share > 0.75) {
      alerte.classList.add("alert-strong");
    } else {
      alerte.classList.remove("alert-strong");
    }
    alerte.hidden = notes.length === 0;
    alerte.innerHTML = "";
    notes.forEach((note) => {
      const li = document.createElement("li");
      li.textContent = note;
      alerte.appendChild(li);
    });
  }

  el("metric-mcap").textContent = formatAmount(data.market_cap, data.currency);
  el("metric-confidence").textContent =
    data.confidence === null ? "n/d" : `${Math.round(data.confidence * 100)}${NBSP}%`;
}

/* ── Rendu des piliers ─────────────────────────────────────────────────── */

function detailRows(pillar, currency) {
  const d = pillar.details || {};
  const rows = [];
  const pct = (v, n = 1) => v === null || v === undefined ? "n/d" : formatPercent(v * 100, n, false);

  if (pillar.key === "alpha") {
    rows.push(["Alpha annualisé", formatPercent(d.alpha_annual * 100)]);
    rows.push(["Statistique t", formatNumber(d.t_stat, 2)]);
    rows.push(["Seuil de significativité", `±${formatNumber(d.t_critical, 2)}`]);
    rows.push(["Valeur p", formatNumber(d.p_value, 3)]);
    rows.push(["R² de la régression", pct(d.r_squared, 0)]);
    rows.push(["Mois observés", d.n_obs ?? "n/d"]);
    if (d.months_for_significance) {
      rows.push([
        "Mois requis pour conclure",
        `${d.months_for_significance} (${Math.round(d.months_for_significance / 12)} ans)`,
      ]);
    }
    rows.push(["Fenêtre", d.window || "n/d"]);
    if (d.betas) {
      const labels = {
        "Mkt-RF": "β marché", SMB: "β taille", HML: "β valeur",
        RMW: "β rentabilité", CMA: "β investissement",
      };
      for (const [factor, label] of Object.entries(labels)) {
        if (d.betas[factor] !== undefined) {
          rows.push([label, formatNumber(d.betas[factor], 2)]);
        }
      }
    }
  } else if (pillar.key === "valuation") {
    /* Les quatre limites du modèle s'affichent ici, pas en note de bas de
       page : elles décident de la lecture du chiffre. */
    rows.push(["Mode", d.mode === "required"
      ? "taux exigé (votre décision)" : "coût du capital estimé"]);
    rows.push(["Juste valeur", formatAmount(d.fair_value, d.currency || currency)]);
    rows.push(["Fourchette", d.low == null || d.high == null ? "—"
      : `${formatAmount(d.low, d.currency || currency)} – `
        + `${formatAmount(d.high, d.currency || currency)}`]);
    rows.push(["Demi-largeur", d.band_pct == null ? "—"
      : `±${formatNumber(d.band_pct, 1)}${NBSP}%`]);
    rows.push(["Écart au cours", formatPercent(d.upside_pct, 1)]);
    rows.push(["Taux de rendement exigé", pct(d.cost_of_equity, 2)]);
    rows.push(["Taux d'actualisation effectif (WACC)", pct(d.wacc, 2)]);
    rows.push(["Origine du taux", d.rate_source || "—"]);
    rows.push(["Croissance retenue", d.growth == null ? "—"
      : `${pct(d.growth)}${d.growth_source ? ` (${d.growth_source})` : ""}`]);
    rows.push(["Croissance implicite du cours", d.implied_growth == null
      ? "hors bornes" : pct(d.implied_growth)]);
    rows.push(["Écart de croissance", d.growth_gap_pts == null ? "—"
      : `${formatNumber(d.growth_gap_pts, 1)} pts`]);
    /* Limite 1 : la valeur terminale fait la majorité de la réponse. */
    rows.push(["Part venant de la perpétuité", d.terminal_share == null ? "—"
      : `${pct(d.terminal_share, 0)} du prix`]);
    /* Limite 4 : la chaîne complète du bêta, mutualisé puis réendetté. */
    rows.push(["Origine du bêta", d.beta_source || "—"]);
    rows.push(["Région de primes", d.region || "—"]);
    /* Second avis. Il sert là où le flux actualisé échoue, et quand les deux
       divergent fortement l'écart est lui-même l'information. */
    if (d.multiple_fair_value != null) {
      rows.push(["Second avis — multiple sectoriel",
        `${formatAmount(d.multiple_fair_value, d.currency || currency)}`
        + (d.multiple_band_pct != null
            ? ` ±${formatNumber(d.multiple_band_pct, 0)}${NBSP}%` : "")]);
      rows.push(["Qualité du multiple",
        `R²${NBSP}${formatNumber(d.multiple_adj_r2, 2)} sur `
        + `${formatNumber(d.multiple_n_peers, 0)} pairs`]);
    } else if (d.multiple_reason) {
      rows.push(["Second avis", `indisponible — ${d.multiple_reason}`]);
    }
    if (d.residual_income_divergence_pct != null) {
      rows.push(["Seconde lecture (revenu résiduel)",
        `${formatPercent(d.residual_income_divergence_pct, 1)} `
        + `(${d.residual_income_metric || "—"})`]);
    }
    rows.push(["Probabilité de défaut à 1 an", pct(d.prob_default, 2)]);
    rows.push(["Couverture des intérêts",
      d.interest_coverage === null || d.interest_coverage === undefined
        ? "non applicable" : `${formatNumber(d.interest_coverage, 1)}×`]);
  } else if (pillar.key === "momentum") {
    rows.push(["Rendement cumulé 12-1", formatPercent(d.raw * 100)]);
    rows.push(["Volatilité annualisée", pct(d.volatility, 0)]);
    rows.push(["Momentum ajusté du risque", formatNumber(d.sharpe, 2)]);
    rows.push(["Même mesure pour le marché", formatNumber(d.market_sharpe, 2)]);
    rows.push(["Écart au marché", formatNumber(d.excess_sharpe, 2)]);
    rows.push(["Régime de krach détecté", d.crash_regime ? "oui" : "non"]);
    rows.push(["Fenêtre", d.window || "n/d"]);
  }
  return rows;
}

function renderSensitivity(grid, basePrice, currency, baseRate, baseGrowth) {
  if (!Array.isArray(grid) || grid.length === 0) return "";

  const rates = [...new Set(grid.map((c) => c.discount_rate))].sort((a, b) => a - b);
  const growths = [...new Set(grid.map((c) => c.growth_rate))].sort((a, b) => a - b);
  const lookup = new Map(grid.map((c) => [`${c.discount_rate}|${c.growth_rate}`, c]));

  let html = '<div class="sensitivity"><p class="sensitivity-title">'
    + 'Juste valeur par action selon le taux d\'actualisation et la croissance de départ '
    + '<span class="sensitivity-hint">(encadré : scénario retenu)</span></p>'
    + '<table><thead><tr>'
    + `<th>r_U \\ g₁</th>`;
  for (const g of growths) {
    html += `<th>${formatNumber(g * 100, 1)}${NBSP}%</th>`;
  }
  html += "</tr></thead><tbody>";

  for (const r of rates) {
    html += `<tr><th>${formatNumber(r * 100, 1)}${NBSP}%</th>`;
    for (const g of growths) {
      const cell = lookup.get(`${r}|${g}`);
      if (!cell || cell.price_per_share === null) { html += "<td>n/d</td>"; continue; }
      const classes = [];
      if (basePrice && cell.price_per_share > basePrice) classes.push("cell-under");
      else if (basePrice) classes.push("cell-over");
      /* Encadre le scénario effectivement retenu pour le verdict. */
      const isBase = Math.abs(r - (baseRate ?? NaN)) < 1e-6
                  && Math.abs(g - (baseGrowth ?? NaN)) < 1e-6;
      if (isBase) classes.push("cell-base");
      html += `<td class="${classes.join(" ")}">${formatPrice(cell.price_per_share, currency)}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table></div>";
  return html;
}

function renderPillars(data) {
  const container = el("pillars");
  container.innerHTML = "";

  for (const pillar of data.pillars) {
    const key = verdictKey(pillar.verdict);
    const article = document.createElement("article");
    article.className = "pillar" + (pillar.available ? "" : " unavailable");
    article.dataset.verdict = key;

    /* Barre de score centrée sur zéro, bornée à ±2. */
    const score = Math.max(-2, Math.min(2, pillar.score ?? 0));
    const half = Math.abs(score) / 2 * 50;
    const left = score >= 0 ? 50 : 50 - half;

    const rows = detailRows(pillar, data.currency);
    const tableRows = rows
      .map(([label, value]) => `<tr><th>${label}</th><td>${value}</td></tr>`)
      .join("");

    const sensitivity = false
      ? renderSensitivity(
          pillar.details?.sensitivity_grid, data.price, data.currency,
          pillar.details?.discount_rate, pillar.details?.growth_rate,
        )
      : "";

    article.innerHTML = `
      <div class="pillar-head">
        <h3 class="pillar-name">${pillar.name}</h3>
        <span class="pillar-weight">poids ${Math.round((pillar.weight ?? 0) * 100)}${NBSP}%</span>
      </div>
      <p class="pillar-headline">${pillar.headline}</p>
      <p class="pillar-score">score ${score >= 0 ? "+" : ""}${formatNumber(score, 2)} — ${pillar.verdict.toLowerCase()}</p>
      <div class="score-bar"><span class="score-fill" style="left:${left}%;width:${half}%"></span></div>
      <p class="pillar-explanation">${pillar.explanation}</p>
      ${rows.length ? `<details><summary>Détail du calcul</summary>
        <table class="detail-table"><tbody>${tableRows}</tbody></table>
        ${sensitivity}</details>` : ""}
    `;
    container.appendChild(article);
  }
}

function renderWarnings(data) {
  const panel = el("warnings");
  const list = el("warnings-list");
  list.innerHTML = "";
  if (!data.warnings || data.warnings.length === 0) { hide(panel); return; }
  for (const warning of data.warnings) {
    const item = document.createElement("li");
    item.textContent = warning;
    list.appendChild(item);
  }
  show(panel);
}

function renderProvenance(data) {
  const parts = Object.entries(data.data_sources || {})
    .map(([label, source]) => `${label} : ${source}`);
  el("sources").textContent =
    `Sources — ${parts.join(" · ")}. Calculé le ${data.computed_at} `
    + `en ${formatNumber(data.elapsed_seconds, 1)}${NBSP}s.`;
}

/* Le secteur vient de la nomenclature GICS, en anglais chez les fournisseurs. */
function translateSector(sector) {
  const map = {
    "Information Technology": "Technologies de l'information",
    "Communication Services": "Services de communication",
    "Health Care": "Santé",
    "Consumer Discretionary": "Consommation discrétionnaire",
    "Consumer Staples": "Consommation de base",
    "Industrials": "Industrie",
    "Materials": "Matériaux",
    "Energy": "Énergie",
    "Financials": "Finance",
    "Real Estate": "Immobilier",
    "Utilities": "Services aux collectivités",
    "Unknown": "Secteur indéterminé",
  };
  return map[sector] || sector;
}

/* ── Appel de l'API ────────────────────────────────────────────────────── */

async function runAnalysis(ticker, refresh = false) {
  const symbol = (ticker || "").trim().toUpperCase();
  if (!symbol) return;

  lastTicker = symbol;
  setBusy(true, symbol);

  try {
    const url = `/api/analyze/${encodeURIComponent(symbol)}${refresh ? "?refresh=true" : ""}`;
    const response = await fetch(url);
    const payload = await response.json();

    if (!response.ok) {
      showError(payload.error || payload.detail || `Erreur ${response.status}.`);
      return;
    }

    renderVerdict(payload);
    renderPillars(payload);
    renderWarnings(payload);
    renderProvenance(payload);
    show(dom.result);

    /* L'URL devient partageable et rejouable. */
    history.replaceState(null, "", `?ticker=${encodeURIComponent(symbol)}`);
    document.title = `${symbol} — ${payload.verdict_label} · Taurus Dashboard`;
  } catch (err) {
    showError(
      "Le serveur n'a pas répondu. Vérifiez qu'il est démarré "
      + "(./run.sh) puis réessayez."
    );
  } finally {
    setBusy(false);
  }
}

/* ── Diagnostic des sources ────────────────────────────────────────────── */

function renderDiagnostics(report) {
  const rows = report.checks.map((check) => {
    /* Trois états, pas deux : une source facultative non configurée n'est pas
       en panne, et l'afficher en rouge enverrait chercher un problème qui
       n'existe pas. */
    const skipped = !check.ok && check.status === null && !check.error;
    const cls = check.ok ? "state-ok" : skipped ? "state-skip" : "state-ko";
    const label = check.ok ? "OK" : skipped ? "non configurée" : "indisponible";
    const detail = [
      check.status !== null ? `HTTP ${check.status}` : check.error,
      check.latency_ms !== null ? `${check.latency_ms}${NBSP}ms` : null,
      check.attempts > 1 ? `${check.attempts} tentatives` : null,
    ].filter(Boolean).join(" · ");

    return `
      <tr>
        <td>
          <span class="source-name">${check.name}</span><br>
          <span class="source-role">${check.role}</span>
        </td>
        <td class="state ${cls}">${label}${detail ? `<br><span class="source-role">${detail}</span>` : ""}</td>
        <td class="advice">${check.interpretation}</td>
      </tr>`;
  }).join("");

  const summary = report.summary;
  const headline = summary.essential_ok
    ? `${summary.price_sources_ok} source(s) de cours sur ${summary.price_sources_total} disponible(s). `
      + `Les sources indispensables — comptes SEC et facteurs Fama-French — répondent.`
    : `Une source indispensable ne répond pas : l'analyse sera dégradée ou impossible.`;

  dom.diagBody.innerHTML = `
    <p class="diagnostics-intro">${headline}</p>
    <table>
      <thead><tr><th>Source</th><th>État</th><th>Lecture</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

async function runDiagnostics() {
  dom.diagButton.disabled = true;
  dom.diagButton.textContent = "Diagnostic…";
  dom.diagBody.innerHTML = '<p class="diagnostics-intro">Interrogation des sources…</p>';
  show(dom.diagPanel);

  try {
    const ticker = lastTicker || dom.input.value.trim() || "AAPL";
    const response = await fetch(`/api/diagnostics?ticker=${encodeURIComponent(ticker)}`);
    const payload = await response.json();
    if (!response.ok) {
      dom.diagBody.innerHTML = `<p class="diagnostics-intro">${payload.error || "Diagnostic impossible."}</p>`;
      return;
    }
    renderDiagnostics(payload);
  } catch (err) {
    dom.diagBody.innerHTML =
      '<p class="diagnostics-intro">Le serveur n\'a pas répondu.</p>';
  } finally {
    dom.diagButton.disabled = false;
    dom.diagButton.textContent = "Diagnostic des sources";
  }
}

/* ── Volet méthode ─────────────────────────────────────────────────────── */

async function loadEngineConfig() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) return;
    const cfg = await response.json();
    dom.methodWeights.textContent =
      `Pondération du score composite — alpha ${Math.round(cfg.weights.alpha * 100)}${NBSP}%, `
      + `valorisation ${Math.round((cfg.weights.valuation ?? 0) * 100)}${NBSP}% (informatif), `
      + `momentum ${Math.round(cfg.weights.momentum * 100)}${NBSP}%. `
      + `Verdict au-delà de ±${formatNumber(cfg.verdict_threshold, 2)}, `
      + `«${NBSP}fortement${NBSP}» au-delà de ±${formatNumber(cfg.verdict_strong_threshold, 2)}. `
      + `Régression sur ${cfg.lookback_months} mois · momentum `
      + `${cfg.momentum_months}-${cfg.momentum_skip} · calibration `
      + `${cfg.calibration_file ?? "n/d"} · taux sans risque mesuré sur le facteur RF `
      + `(repli ${formatNumber(cfg.risk_free_rate_annual * 100, 1)}${NBSP}%) · prime de risque actions `
      + `${formatNumber(cfg.equity_risk_premium * 100, 1)}${NBSP}%.`;
  } catch (err) {
    /* Le volet méthode reste lisible sans ces chiffres. */
  }
}

/* ── Câblage ───────────────────────────────────────────────────────────── */

dom.form.addEventListener("submit", (event) => {
  event.preventDefault();
  runAnalysis(dom.input.value);
});

dom.refresh.addEventListener("click", () => runAnalysis(lastTicker, true));

dom.diagButton.addEventListener("click", () => {
  /* Un second clic referme le volet. */
  if (!dom.diagPanel.hidden) { hide(dom.diagPanel); return; }
  runDiagnostics();
});

dom.methodToggle.addEventListener("click", () => {
  const open = !dom.methodPanel.hidden;
  dom.methodPanel.hidden = open;
  dom.methodToggle.setAttribute("aria-expanded", String(!open));
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    dom.input.value = chip.dataset.ticker;
    runAnalysis(chip.dataset.ticker);
  });
}

/* Un ticker passé dans l'URL lance l'analyse au chargement. */
const initialTicker = new URLSearchParams(location.search).get("ticker");
if (initialTicker) {
  dom.input.value = initialTicker.toUpperCase();
  runAnalysis(initialTicker);
}

loadEngineConfig();
dom.input.focus();
