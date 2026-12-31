const ICONS = {
  calendar:
    '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 11h18M8 15h2M14 15h2"/>',
  "chevron-down": '<path d="m6 9 6 6 6-6"/>',
  crosshair: '<circle cx="12" cy="12" r="6.5"/><path d="M12 2v5M12 17v5M2 12h5M17 12h5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
};
export const $ = (selector) => document.querySelector(selector);
const icon = (name) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ""}</svg>`;
export function renderIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    el.innerHTML = icon(el.dataset.icon);
  });
}
export const escapeHTML = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char],
  );
export function makeSVG(tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, String(value)));
  return element;
}

export function renderPredictionInterval(element, interval) {
  const available =
    Number.isFinite(interval?.lower) &&
    Number.isFinite(interval?.upper) &&
    interval.lower >= 0 &&
    interval.lower <= interval.upper;
  const format = new Intl.NumberFormat("en-GB");
  element.hidden = false;
  element.innerHTML = `<section class="region-interval" aria-label="Prediction interval">
    <span>90% prediction interval</span>
    <strong>${available ? `${format.format(interval.lower)}–${format.format(interval.upper)} cases` : "Not available"}</strong>
    <small class="interval-source">Separate quantile model</small>
    <details class="interval-info"><summary aria-label="About the prediction interval" title="About the prediction interval"><span aria-hidden="true">i</span></summary>
      <div class="interval-explanation">
        <p>The bounds are the estimated 5th and 95th percentiles for this region and month. The 90% level is a target, not a guarantee.</p>
        <p><b>Is this a confidence interval?</b> No. This is a prediction interval for a future case count.</p>
        <p>The bounds and point estimate come from separate models; the point estimate may fall outside the interval. Crossed bounds are reordered and negative bounds are clipped to zero.</p>
        ${available ? "" : "<p>Matching quantile predictions are unavailable.</p>"}
      </div>
    </details>
  </section>`;
}

const SHAP_LABELS = {
  month: "Forecast month",
  origin_year: "Observation year",
  origin_month: "Observation month",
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
export function renderShapFeature(row, maximum, global) {
  let direction = "";
  if (!global) {
    direction = "shap-neutral";
    if (row.value > 0) direction = "shap-positive";
    if (row.value < 0) direction = "shap-negative";
  }
  const value = shapValueLabel(global ? row.absolute_value : row.value);
  const sign = !global && row.value > 0 ? "+" : "";
  return `<li class="${direction}">
 <div class="shap-row">
   <span title="${escapeHTML(row.feature)}">${escapeHTML(shapFeatureLabel(row.feature))}</span>
   <strong>${sign}${value}</strong>
 </div>
 <span class="shap-track" aria-hidden="true">
   <span style="width:${(100 * row.absolute_value) / maximum}%"></span>
 </span>
 </li>`;
}

export function renderPredictionShap(element, rows) {
  const top = Array.isArray(rows)
    ? rows
        .filter((row) => row && typeof row.feature === "string" && Number.isFinite(row.value))
        .map((row) => ({ ...row, absolute_value: Math.abs(row.value) }))
        .sort((a, b) => b.absolute_value - a.absolute_value)
        .slice(0, 5)
    : [];
  const maximum = top[0]?.absolute_value || 1;
  element.classList.add("region-shap");
  element.hidden = false;
  element.innerHTML = `<h3>Top 5 SHAP features</h3>
    <p class="shap-caption">Signed SHAP · ranked by absolute magnitude · this prediction</p>
    ${
      top.length
        ? `<div class="shap-direction-key">
      <span class="shap-positive">+ Raises estimate</span>
      <span class="shap-negative">− Lowers estimate</span>
    </div>
    <ol class="shap-list">${top.map((row) => renderShapFeature(row, maximum, false)).join("")}</ol>`
        : `<p class="shap-empty">Feature explanations are unavailable for this prediction.</p>`
    }
    <small>SHAP (Shapley Additive Explanations) estimates how much each feature contributes to the raw model prediction relative to its baseline, before any display floor at zero. Bar lengths are relative to the largest contribution. These values explain model behavior; they do not establish cause and effect.</small>`;
}
