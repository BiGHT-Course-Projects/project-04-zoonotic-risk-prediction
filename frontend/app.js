"use strict";

// UI helpers
const ICONS = {
  calendar:
    '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 11h18M8 15h2M14 15h2"/>',
  "chevron-down": '<path d="m6 9 6 6 6-6"/>',
  crosshair: '<circle cx="12" cy="12" r="6.5"/><path d="M12 2v5M12 17v5M2 12h5M17 12h5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
};
const $ = (selector) => document.querySelector(selector);
const icon = (name) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ""}</svg>`;
function renderIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    el.innerHTML = icon(el.dataset.icon);
  });
}
renderIcons();
const escapeHTML = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char],
  );
// Application state
const formatNumber = new Intl.NumberFormat("en-GB");
// Default focus: central and southern Europe, matching the review view.
const INITIAL_VIEW = { x: -150, y: -790, w: 610, h: 390 };
const state = {
  year: null,
  month: null,
  periods: [],
  historical: {},
  output: {},
  mode: "prediction",
  model: "XGBoost",
  shapScope: "local",
};
const periodKey = (period) =>
  period.month == null
    ? String(period.year)
    : `${period.year}-${String(period.month).padStart(2, "0")}`;
const activePeriodKey = () => periodKey(state);
const monthFormatter = new Intl.DateTimeFormat("en-GB", { month: "long", timeZone: "UTC" });
const fullPeriodFormatter = new Intl.DateTimeFormat("en-GB", {
  month: "long",
  year: "numeric",
  timeZone: "UTC",
});
const periodLabel = (period = state) =>
  period.month == null
    ? String(period.year)
    : fullPeriodFormatter.format(new Date(Date.UTC(period.year, period.month - 1)));
const isPrediction = () => state.mode === "prediction";
const metricValue = (region) => (isPrediction() ? region.output?.predicted_cases : region.count);
const mapSvg = $("#raw-boundary-map");
let mapPointer = null;
const mapState = { regions: [], selected: null, manualSelection: false, view: { ...INITIAL_VIEW } };

// Prediction values come only from the selected training run.
// Map values and labels
function makeSVG(tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, String(value)));
  return element;
}
function valueLabel(region) {
  const value = metricValue(region);
  if (value == null) return "No data";
  if (!isPrediction()) return `${formatNumber.format(value)} reported human cases`;
  const partition = region.output?.partition;
  const suffix = partition ? ` · ${partition} partition` : "";
  return `${formatNumber.format(value)} expected cases${suffix}`;
}
function updateStatus() {
  const selected = mapState.selected;
  $("#raw-map-status").textContent = selected
    ? `${selected.name} (${selected.id}) · ${periodLabel()} · ${valueLabel(selected)}`
    : `${periodLabel()} · ${formatNumber.format(mapState.regions.length)} NUTS3 regions`;
}
// Update colors, mode, automatic selection, and region details
function refreshMap() {
  const prediction = isPrediction();
  document.body.classList.toggle("prediction-mode", prediction);
  $("#mode-label").textContent = prediction ? "PREDICTION MODE" : "DATA MODE";
  const currentPeriod = state.periods.find((period) => periodKey(period) === activePeriodKey());
  $("#mode-chip").disabled = !(currentPeriod?.has_target && currentPeriod?.has_prediction);
  $("#mode-chip").setAttribute("aria-pressed", String(prediction));
  $("#mode-chip").setAttribute(
    "aria-label",
    prediction ? "Show observed cases" : "Show predictions",
  );

  $("#mode-description").textContent = prediction
    ? "XGBoost predictions for the selected period. Training, validation and test partitions are identified in region details."
    : "Observed cases for the selected period.";
  $("#data-caption").textContent =
    `${state.model} · ${prediction ? "Model predictions" : "Observed targets"} · ${periodPartitionLabel(activePeriodKey())}`;
  const bins = MapScale.caseBins;
  $("#map-legend").innerHTML =
    `<span class="legend-caption">${prediction ? "EXPECTED CASES" : "HUMAN CASES"}</span>` +
    bins
      .map(
        ([level, label]) =>
          `<span class="legend-filter ${level}" data-case-level="${level}"><span></span>${label}</span>`,
      )
      .join("");
  mapState.regions.forEach((region) => {
    region.count = state.historical[activePeriodKey()]?.[region.id] ?? null;
    region.output = state.output[activePeriodKey()]?.[region.id] ?? null;
    region.level = MapScale.caseLevel(metricValue(region));
    region.element.dataset.caseLevel = MapScale.caseLevel(metricValue(region));

    region.element.setAttribute(
      "aria-label",
      `${region.name}, ${region.id}, ${periodLabel()}, ${valueLabel(region)}`,
    );
  });
  // Follow the period's highest value until the user explicitly chooses a region.
  if (!mapState.manualSelection) {
    const metric = (region) => metricValue(region) ?? -Infinity;
    mapState.selected = mapState.regions.reduce(
      (best, region) => (!best || metric(region) > metric(best) ? region : best),
      null,
    );
  }
  mapState.regions.forEach((region) => {
    region.element.setAttribute(
      "class",
      `raw-boundary ${region.level}${region.id === mapState.selected?.id ? " selected" : ""}`,
    );
  });
  $("#raw-map-tooltip").hidden = true;
  updateStatus();
  renderRegionPanel();
}
async function selectPeriod(year, month) {
  const previous = { year: state.year, month: state.month };
  $("#year-select").disabled = true;
  $("#month-select").disabled = true;
  $("#mode-chip").disabled = true;
  try {
    const key = periodKey({ year, month });
    if (!state.output[key]) {
      Object.assign(state, await loadTrainingRun(state.runId, { year, month }));
    }
    state.year = year;
    state.month = month;
    updateYearOptions();
    refreshMap();
  } catch (error) {
    Object.assign(state, previous);
    updateYearOptions();
    refreshMap();
    $("#raw-map-status").textContent = error.message;
  }
}
$("#year-select").addEventListener("change", (event) => {
  const year = Number(event.target.value);
  const periods = state.periods.filter((period) => period.year === year);
  const selected = periods.find((period) => period.month === state.month) || periods.at(-1);
  if (selected) selectPeriod(year, selected.month ?? null);
});
$("#month-select").addEventListener("change", (event) => {
  selectPeriod(state.year, Number(event.target.value));
});
$("#mode-chip").addEventListener("click", () => {
  state.mode = isPrediction() ? "data" : "prediction";
  refreshMap();
});

function partitionLabel(partition) {
  return (
    { train: "Training", test: "Test", validation: "Validation" }[partition] ||
    partition ||
    "Unspecified"
  );
}
function periodPartitionLabel(key) {
  const period = state.periods.find((item) => periodKey(item) === key);
  return partitionLabel(period?.partition);
}
function updateYearOptions() {
  const periods = [...state.periods].sort(
    (a, b) => a.year - b.year || (a.month || 0) - (b.month || 0),
  );
  const selected =
    periods.find((period) => periodKey(period) === activePeriodKey()) || periods.at(-1);
  if (selected) {
    state.year = selected.year;
    state.month = selected.month ?? null;
    if (state.mode === "prediction" && !selected.has_prediction) state.mode = "data";
    if (state.mode === "data" && !selected.has_target) state.mode = "prediction";
  }
  const years = [...new Set(periods.map((period) => period.year))];
  $("#year-select").innerHTML = years.length
    ? years.map((year) => `<option value="${year}">${year}</option>`).join("")
    : "<option>No available years</option>";
  $("#year-select").value = selected ? String(selected.year) : "";
  $("#year-select").disabled = !selected;
  const months = periods.filter((period) => period.year === state.year && period.month != null);
  $("#month-control").hidden = !months.length;
  $("#month-select").innerHTML = months
    .map(
      ({ month }) =>
        `<option value="${month}">${monthFormatter.format(new Date(Date.UTC(2000, month - 1)))}</option>`,
    )
    .join("");
  $("#month-select").value = state.month == null ? "" : String(state.month);
  $("#month-select").disabled = !months.length;
}

async function selectTrainingRun(id) {
  Object.assign(state, await loadTrainingRun(id));
  $("#model-label").textContent = "XGBoost";
  state.model = "XGBoost";
  updateYearOptions();
}

// Map navigation
function applyMapView() {
  const { x, y, w, h } = mapState.view;
  mapSvg.setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
}

function mapPoint(event, inverse = mapSvg.getScreenCTM()?.inverse()) {
  return inverse
    ? new DOMPoint(event.clientX, event.clientY).matrixTransform(inverse)
    : { x: 0, y: 0 };
}

function zoomMap(factor, point) {
  stopCenterAnimation();
  const old = mapState.view;
  const w = Math.max(60, Math.min(1500, old.w * factor));
  const ratio = w / old.w;
  const center = point || { x: old.x + old.w / 2, y: old.y + old.h / 2 };
  mapState.view = {
    x: center.x - (center.x - old.x) * ratio,
    y: center.y - (center.y - old.y) * ratio,
    w,
    h: old.h * ratio,
  };
  applyMapView();
}

// Right-hand region details
function predictionIntervalDetails(output) {
  const interval = state.predictionInterval;
  const lower = output?.prediction_lower;
  const upper = output?.prediction_upper;
  const available =
    interval &&
    output?.interval_status === "available" &&
    Number.isFinite(lower) &&
    Number.isFinite(upper) &&
    lower <= upper;
  const heading = interval
    ? `${Math.round(interval.level * 100)}% prediction interval`
    : "Prediction interval";
  let detail = "No matching quantile predictions for this region and period.";
  if (output?.interval_status === "crossed")
    detail = "Unavailable: the model's lower quantile exceeds its upper quantile.";
  if (available) detail = "5th–95th percentiles · separate unweighted quantile model.";
  if (available && state.weighted) detail += " These are not bounds around the weighted estimate.";
  return {
    heading,
    range: available
      ? `${formatNumber.format(lower)}–${formatNumber.format(upper)} cases`
      : "Not available",
    detail: `${detail}${available && output.interval_clipped ? " Bounds floored at zero for display." : ""}`,
  };
}

function renderPredictionInterval(output) {
  const { heading, range, detail } = predictionIntervalDetails(output);
  return `<section class="region-interval" aria-label="Prediction interval">
    <span>${heading}</span>
    <strong>${range}</strong>
    <small class="interval-source">Separate quantile model</small>
    <details class="interval-info">
      <summary aria-label="About the prediction interval" title="About the prediction interval"><span aria-hidden="true">i</span></summary>
      <div class="interval-explanation">
        <p><b>What does the range mean?</b> The lower and upper bounds are the quantile model's estimated 5th and 95th percentiles for the case count in this region and month. Together they form a nominal 90% prediction interval.</p>
        <p><b>How should it be interpreted?</b> For a well-calibrated model, about 90% of observed counts would fall inside their intervals across comparable forecasts. An individual count can fall outside. The 90% label is a target coverage level, not a guarantee.</p>
        <p><b>Is this a confidence interval?</b> A prediction interval describes uncertainty in a case count. A confidence interval for the mean describes uncertainty in an estimated average; these are different quantities.</p>
        <p><b>Current limitation.</b> The case estimate above and this range come from separate models: ${state.weighted ? "a weighted XGBoost point model and an unweighted quantile model" : "an XGBoost point model and an unweighted quantile model"}. Their region, dates and dataset split match, but their training objectives differ${state.weighted ? " and their training weights differ" : ""}. This range is not validated uncertainty for the point estimate above, which may lie outside it.</p>
        <p><b>Display rules.</b> Negative bounds are displayed as zero. Missing, non-finite, mismatched or crossed bounds are shown as unavailable; they are never reordered to manufacture an interval.</p>
        <p class="interval-current-status">${detail}</p>
      </div>
    </details>
  </section>`;
}

function renderTooltipInterval(output) {
  if (!isPrediction()) return "";
  const { heading, range, detail } = predictionIntervalDetails(output);
  return `<div class="tooltip-interval"><span>${heading}</span><strong>${range}</strong><small>${detail}</small></div>`;
}

const SHAP_LABELS = {
  current_human_count: "Current human cases",
  human_count_lag_12: "Cases in forecast month last year",
  t2m: "Temperature",
  d2m: "Dew-point temperature",
  tp: "Precipitation",
  swvl1: "Soil moisture · layer 1",
  swvl2: "Soil moisture · layer 2",
  si10: "Wind speed",
  e: "Evaporation",
  ro: "Runoff",
  tcc: "Cloud cover",
  sp: "Surface pressure",
  population_density: "Population density",
  gdp_per_capita: "GDP per capita",
  population_less_15y: "Population under 15",
  population_15_64y: "Population aged 15–64",
  population_over_65y: "Population over 65",
  urban_rural_classification: "Urban/rural classification",
};
const formatShap = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 4 });
const shapValueLabel = (value) =>
  value === 0 ? "0" : Math.abs(value) < 0.001 ? value.toExponential(2) : formatShap.format(value);
function shapFeatureLabel(name) {
  if (SHAP_LABELS[name]) return SHAP_LABELS[name];
  return name
    .replace(/_observed_present_lag1$/, " · observed presence")
    .replace(/_observation_record_count_lag1$/, " · observation records")
    .replaceAll("_", " ");
}
function renderShap(output) {
  const global = state.shapScope === "test";
  const values = global ? state.shapGlobal : output?.shap_top5;
  const available =
    (global || output?.shap_status === "available") && Array.isArray(values) && values.length;
  const top = available
    ? values
        .filter(
          (row) =>
            Number.isFinite(row.absolute_value) &&
            row.absolute_value >= 0 &&
            (global || Number.isFinite(row.value)),
        )
        .sort((a, b) => b.absolute_value - a.absolute_value)
        .slice(0, 5)
    : [];
  const maximum = top[0]?.absolute_value || 1;
  return `<section class="region-shap" aria-labelledby="region-shap-title">
    <h3 id="region-shap-title">Top 5 SHAP features</h3>
    <label class="shap-scope-label" for="shap-scope">Explain</label>
    <select id="shap-scope"><option value="local"${!global ? " selected" : ""}>This prediction</option><option value="test"${global ? " selected" : ""}>Overall test set</option></select>
    <p class="shap-caption">${global ? "Mean absolute SHAP across test predictions" : "Signed SHAP · ranked by absolute magnitude"} · ${state.weighted ? "weighted XGBoost" : "XGBoost"}</p>
    ${!global && top.length ? `<div class="shap-direction-key"><span class="shap-positive">+ Raises estimate</span><span class="shap-negative">− Lowers estimate</span></div>` : ""}
    ${
      top.length
        ? `<ol class="shap-list">${top
            .map(
              (
                row,
              ) => `<li class="${global ? "" : row.value < 0 ? "shap-negative" : row.value > 0 ? "shap-positive" : "shap-neutral"}">
      <div class="shap-row"><span title="${escapeHTML(row.feature)}">${escapeHTML(shapFeatureLabel(row.feature))}</span><strong>${!global && row.value > 0 ? "+" : ""}${shapValueLabel(global ? row.absolute_value : row.value)}</strong></div>
      <span class="shap-track" aria-hidden="true"><span style="width:${(100 * row.absolute_value) / maximum}%"></span></span>
    </li>`,
            )
            .join("")}</ol>`
        : `<p class="shap-empty">No matching saved SHAP values are available for ${global ? "the test set" : "this prediction"}.</p>`
    }
    <small>SHAP (Shapley Additive Explanations) estimates how much each feature contributes to the model's predictions. ${global ? "This view averages absolute contributions across test predictions, so its values have no direction." : "Positive values add to the model's baseline; negative values subtract from it. The five strongest contributions are shown, so a region may have only positive or only negative values in its top five."} Bar lengths are relative to the largest magnitude in this chart. These values explain model behavior; they do not establish cause and effect.<br><br>The model can be wrong and may miss important factors. Response measures should consider broader evidence, local conditions and expert judgment, and should not target only the five features shown here.</small>
  </section>`;
}

$("#region-panel-content").addEventListener("change", (event) => {
  if (event.target.id !== "shap-scope") return;
  state.shapScope = event.target.value === "test" ? "test" : "local";
  renderRegionPanel();
  $("#shap-scope").focus();
});

function renderRegionPanel() {
  const region = mapState.selected;
  const panel = $("#region-panel");
  panel.hidden = !region;
  if (!region) return;
  const prediction = isPrediction();
  // Rank only regions with a value; equal values share the same rank.
  const rankingValue = metricValue;
  const rankedRegions = mapState.regions.filter((item) => rankingValue(item) != null);
  const selectedValue = rankingValue(region);
  const rank =
    selectedValue == null
      ? null
      : 1 + rankedRegions.filter((item) => rankingValue(item) > selectedValue).length;
  const ranking =
    rank == null
      ? '<div class="region-rank missing"><span>Unranked · No data</span></div>'
      : `<div class="region-rank ${region.level}"><strong>${formatNumber.format(rank)} <span>/ ${formatNumber.format(rankedRegions.length)}</span></strong><small>${prediction ? "Highest expected cases" : "Highest reported cases"} · ${periodLabel()}</small></div>`;
  const count = prediction ? (region.output?.predicted_cases ?? null) : region.count;
  const caseCount = count == null ? "No data" : formatNumber.format(count);
  const features = REGION_FEATURES.map((feature) => {
    const value = feature.value(region, state.year);
    const display = value == null ? "No data" : `${value}${feature.unit ? ` ${feature.unit}` : ""}`;
    return `<div class="region-feature"><dt>${escapeHTML(feature.label)}${feature.mock ? '<span class="mock-tag">MOCK</span>' : ""}</dt><dd>${escapeHTML(display)}</dd></div>`;
  }).join("");
  $("#region-panel-content").innerHTML = `
    <h2 id="region-panel-title">${escapeHTML(region.name)}</h2>
    <p class="region-panel-meta">${escapeHTML(region.id)} · ${escapeHTML(region.countryName)} · ${periodLabel()} · ${escapeHTML(partitionLabel(region.output?.partition))}</p>
    ${ranking}
    <div class="region-case-count"><span>${prediction ? "Predicted human cases" : "Reported human cases"}</span><strong>${caseCount}</strong><small>${prediction ? (count == null ? "No predicted count for this region and period" : `${state.weighted ? "Weighted XGBoost" : "XGBoost"} · ${escapeHTML(region.output?.partition || "prediction")} partition`) : region.count == null ? "No reported count for this region and period" : state.month == null ? "Observed target · annual count" : "Observed target · monthly count"}</small>
      ${prediction ? renderPredictionInterval(region.output) : ""}
    </div>
    ${prediction ? renderShap(region.output) : ""}
    ${features ? `<div class="region-features-heading">REGION FEATURES</div><dl class="region-features">${features}</dl>` : ""}`;
}
function resetRegionSelection() {
  mapState.manualSelection = false;
  mapState.selected = null;
  refreshMap();
}
function zoomToSelectedRegion() {
  stopCenterAnimation();
  const region = mapState.selected;
  if (!region) return;
  const bounds = region.element.getBBox();
  const viewport = mapSvg.getBoundingClientRect();
  if (!bounds.width || !bounds.height || !viewport.width || !viewport.height) return;
  const aspect = viewport.width / viewport.height;
  // Fit the entire region with breathing room, including multipart geometry.
  const width = Math.max(bounds.width * 3, bounds.height * 3 * aspect, 45);
  const height = width / aspect;
  mapState.view = {
    x: bounds.x + bounds.width / 2 - width / 2,
    y: bounds.y + bounds.height / 2 - height / 2,
    w: width,
    h: height,
  };
  $("#raw-map-tooltip").hidden = true;
  applyMapView();
}
$("#focus-region").addEventListener("click", zoomToSelectedRegion);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && mapState.selected) resetRegionSelection();
});

// Smooth centering without changing zoom
let centerAnimation = null;
function stopCenterAnimation() {
  if (centerAnimation !== null) cancelAnimationFrame(centerAnimation);
  centerAnimation = null;
}
function centerRegion(region) {
  stopCenterAnimation();
  const bounds = region.element.getBBox();
  const start = { ...mapState.view };
  const target = {
    x: bounds.x + bounds.width / 2 - start.w / 2,
    y: bounds.y + bounds.height / 2 - start.h / 2,
  };
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    Object.assign(mapState.view, target);
    applyMapView();
    return;
  }
  const began = performance.now();
  function animate(now) {
    const progress = Math.min(1, (now - began) / 550);
    const eased = 1 - Math.pow(1 - progress, 3);
    mapState.view.x = start.x + (target.x - start.x) * eased;
    mapState.view.y = start.y + (target.y - start.y) * eased;
    applyMapView();
    centerAnimation = progress < 1 ? requestAnimationFrame(animate) : null;
  }
  centerAnimation = requestAnimationFrame(animate);
}

function selectRegion(id) {
  const region = mapState.regions.find((item) => item.id === id);
  if (!region) return;
  mapState.manualSelection = true;
  mapState.selected = region;
  refreshMap();
  centerRegion(region);
}

// Search by NUTS code, region name, or country, ignoring accents.
const normalizeRegionSearch = (value) =>
  value
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
let regionSearchMatches = [];
function searchRegions() {
  const query = normalizeRegionSearch($("#region-search-input").value);
  const results = $("#region-search-results");
  results.hidden = !query;
  regionSearchMatches = query
    ? mapState.regions
        .filter((region) =>
          normalizeRegionSearch(`${region.id} ${region.name} ${region.countryName}`).includes(
            query,
          ),
        )
        .sort(
          (a, b) =>
            Number(normalizeRegionSearch(b.id) === query) -
              Number(normalizeRegionSearch(a.id) === query) || a.name.localeCompare(b.name),
        )
        .slice(0, 10)
    : [];
  results.innerHTML = regionSearchMatches.length
    ? regionSearchMatches
        .map(
          (region) =>
            `<button type="button" data-search-region="${escapeHTML(region.id)}"><strong>${escapeHTML(region.name)}</strong><small>${escapeHTML(region.id)} · ${escapeHTML(region.countryName)}</small></button>`,
        )
        .join("")
    : "<p>No matching regions</p>";
}
function chooseSearchRegion(id) {
  selectRegion(id);
  $("#region-search-input").value = "";
  $("#region-search-results").hidden = true;
}
$("#region-search-input").addEventListener("input", searchRegions);
$("#region-search-input").addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    event.currentTarget.value = "";
    searchRegions();
  }
});
$("#region-search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (regionSearchMatches.length && $("#region-search-input").value.trim())
    chooseSearchRegion(regionSearchMatches[0].id);
});
$("#region-search-results").addEventListener("click", (event) => {
  const button = event.target.closest("[data-search-region]");
  if (button) chooseSearchRegion(button.dataset.searchRegion);
});

// Pointer controls: click to select, drag to pan, scroll to zoom
mapSvg.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  stopCenterAnimation();
  const inverse = mapSvg.getScreenCTM().inverse();
  mapPointer = {
    start: mapPoint(event, inverse),
    view: { ...mapState.view },
    inverse,
    moved: false,
    region: event.target.closest("[data-raw-region]")?.dataset.rawRegion,
  };
  mapSvg.setPointerCapture(event.pointerId);
});
mapSvg.addEventListener("pointermove", (event) => {
  if (mapPointer) {
    const current = mapPoint(event, mapPointer.inverse);
    const dx = current.x - mapPointer.start.x;
    const dy = current.y - mapPointer.start.y;
    if (Math.abs(dx) + Math.abs(dy) > (3 * mapState.view.w) / INITIAL_VIEW.w)
      mapPointer.moved = true;
    if (mapPointer.moved) {
      mapState.view.x = mapPointer.view.x - dx;
      mapState.view.y = mapPointer.view.y - dy;
      mapSvg.classList.add("dragging");
      applyMapView();
    }
    $("#raw-map-tooltip").hidden = true;
    return;
  }
  const id = event.target.closest("[data-raw-region]")?.dataset.rawRegion;
  const region = mapState.regions.find((item) => item.id === id);
  const tooltip = $("#raw-map-tooltip");
  if (!region) {
    tooltip.hidden = true;
    return;
  }
  tooltip.innerHTML = `<strong>${escapeHTML(region.name)}</strong><small>${escapeHTML(region.id)} · ${escapeHTML(region.countryName)} · ${periodLabel()}</small><div class="tooltip-level">${escapeHTML(valueLabel(region))}</div>${renderTooltipInterval(region.output)}`;
  tooltip.hidden = false;
  const bounds = $(".raw-map-viewport").getBoundingClientRect();
  const x = event.clientX - bounds.left;
  const y = event.clientY - bounds.top;
  const width = tooltip.offsetWidth;
  const height = tooltip.offsetHeight;
  const left = x + 14 + width <= bounds.width - 8 ? x + 14 : x - width - 14;
  const top = y - height - 14 >= 8 ? y - height - 14 : y + 14;
  tooltip.style.left = `${Math.max(8, Math.min(bounds.width - width - 8, left))}px`;
  tooltip.style.top = `${Math.max(8, Math.min(bounds.height - height - 8, top))}px`;
});
mapSvg.addEventListener("pointerup", (event) => {
  if (mapPointer && !mapPointer.moved && mapPointer.region) selectRegion(mapPointer.region);
  mapPointer = null;
  mapSvg.classList.remove("dragging");
  if (mapSvg.hasPointerCapture(event.pointerId)) mapSvg.releasePointerCapture(event.pointerId);
});
mapSvg.addEventListener("pointercancel", () => {
  mapPointer = null;
  mapSvg.classList.remove("dragging");
});
mapSvg.addEventListener("pointerleave", () => {
  $("#raw-map-tooltip").hidden = true;
});
mapSvg.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    zoomMap(event.deltaY > 0 ? 1.13 : 0.885, mapPoint(event));
    $("#raw-map-tooltip").hidden = true;
  },
  { passive: false },
);
$("#raw-zoom-in").onclick = () => zoomMap(0.75);
$("#raw-zoom-out").onclick = () => zoomMap(1.33);
$("#raw-reset-view").onclick = () => {
  stopCenterAnimation();
  mapState.view = { ...INITIAL_VIEW };
  applyMapView();
};

// Yield between geometry batches so progress can paint and the page stays responsive.
const paintLoading = () =>
  new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
async function showLoading(value, message) {
  $("#startup-progress").value = value;
  $("#startup-message").textContent = message;
  await paintLoading();
}

// Load training data and boundaries, then reveal the interface.
async function loadMap() {
  const loading = $("#raw-map-loading");
  const status = $("#raw-map-status");
  try {
    await showLoading(5, "Loading XGBoost predictions…");
    const { runs } = await fetchTrainingJSON("/api/runs");
    if (!runs.length) throw new Error("The XGBoost prediction output is not available.");
    await showLoading(15, "Reading monthly predictions…");
    await selectTrainingRun(runs[0]);
    await showLoading(30, "Loading region names…");
    const regionData = await loadMapMetadata();
    const metadata = new Map(regionData.regions.map((region) => [region.id, region]));
    await showLoading(40, "Downloading detailed map boundaries…");
    const data = await loadMapBoundaries();
    const fragment = document.createDocumentFragment();
    let completed = 0;
    await showLoading(55, "Drawing region boundaries…");
    for (const feature of data.features) {
      if (completed++ % 20 === 0)
        await showLoading(
          55 + Math.round((35 * completed) / data.features.length),
          `Drawing regions · ${completed} / ${data.features.length}`,
        );
      const d = MapGeometry.path(feature.geometry);
      if (!d) continue;
      const id = feature.properties.NUTS_ID;
      const element = makeSVG("path", {
        d,
        class: "raw-boundary",
        "data-raw-region": id,
        role: "button",
        tabindex: -1,
      });
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          selectRegion(id);
        }
      });
      fragment.append(element);
      const region = metadata.get(id);
      mapState.regions.push({
        id,
        element,
        name: region?.name || feature.properties.NUTS_NAME || id,
        countryName: region?.countryName || feature.properties.CNTR_CODE || "",
        level: null,
      });
    }
    await showLoading(92, "Applying model values to the map…");
    $("#raw-boundary-map").append(fragment);
    refreshMap();
    $("#region-search-input").disabled = false;
    loading.hidden = true;
    updateYearOptions();
    await showLoading(100, "Your map is ready");
    $("#map-content").inert = false;
    $("#map-content").setAttribute("aria-busy", "false");
    $("#startup-screen").hidden = true;
  } catch (error) {
    console.error("Could not load boundaries:", error);
    loading.innerHTML = `<strong>The map could not be loaded.</strong><span>${escapeHTML(error.message)}</span>`;
    status.textContent = "Map unavailable";
    $("#startup-title").textContent = "The map could not load";
    $("#startup-message").textContent =
      error.name === "TimeoutError"
        ? "The request took too long. Check that the Python server is running, then try again."
        : error.message;
    $("#startup-progress").hidden = true;
    $("#startup-hint").textContent = "Start the map with: uv run python scripts/serve_ui.py";
    $("#startup-retry").hidden = false;
  }
}

loadMap();
