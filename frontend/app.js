"use strict";

// UI helpers
const ICONS = {
  calendar: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 11h18M8 15h2M14 15h2"/>',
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
    (char) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        char
      ],
  );
// Application state
const formatNumber = new Intl.NumberFormat("en-GB");
// Default focus: central and southern Europe, matching the review view.
const INITIAL_VIEW = { x: -150, y: -790, w: 610, h: 390 };
const state = { year: 2025, historical: {}, output: {}, mode: "data", metric: "cases", model: "" };
const isPrediction = () => state.mode === "prediction";
const metricValue = (region) => isPrediction() ? state.metric === "risk" ? region.score : region.output?.predicted_cases : region.count;
const mapSvg = $("#raw-boundary-map");
let mapPointer = null;
const mapState = { regions: [], selected: null, manualSelection: false, view: { ...INITIAL_VIEW } };

// Prediction values come only from the selected training run.
// Map values and labels
function classify(score) {
  return score < 0.35 ? "low" : score < 0.64 ? "moderate" : "high";
}
function levelName(level) {
  return level.charAt(0).toUpperCase() + level.slice(1);
}
function makeSVG(tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) =>
    element.setAttribute(name, String(value)),
  );
  return element;
}
function project(lon, lat) {
  return [
    (650 * lon * Math.PI) / 180,
    -650 * Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)),
  ];
}
function geometryPath(geometry) {
  const polygons =
    geometry.type === "Polygon"
      ? [geometry.coordinates]
      : geometry.type === "MultiPolygon"
        ? geometry.coordinates
        : [];
  return polygons
    .flatMap((polygon) => polygon)
    .map((ring) => {
      const points = ring.map(([lon, lat]) => project(lon, lat));
      return points.length > 3
        ? `M${points.map(([x, y]) => `${x},${y}`).join("L")}Z`
        : "";
    })
    .join("");
}

function caseLevel(count) {
  return count == null ? "missing" : count <= 0.5 ? "zero" : count <= 5 ? "few" : count <= 20 ? "some" : count <= 50 ? "many" : "most";
}
function valueLabel(region) {
  const value = metricValue(region);
  if (value == null) return "No data";
  if (!isPrediction()) return `${formatNumber.format(value)} reported human cases`;
  const partition = region.output?.partition;
  const suffix = partition ? ` · ${partition} partition` : "";
  return state.metric === "risk" ? `${levelName(region.level)} risk · ${value.toFixed(2)}${suffix}` : `${formatNumber.format(value)} expected cases${suffix}`;
}
function updateStatus() {
  const selected = mapState.selected;
  $("#raw-map-status").textContent = selected
    ? `${selected.name} (${selected.id}) · ${state.year} · ${valueLabel(selected)}`
    : `${state.year} · ${formatNumber.format(mapState.regions.length)} NUTS3 regions`;
}
// Update colors, mode, automatic selection, and region details
function refreshMap() {
  const prediction = isPrediction();
  document.body.classList.toggle("prediction-mode", prediction);
  $("#mode-label").textContent = prediction ? "PREDICTION MODE" : "DATA MODE";
  $("#mode-description").textContent = prediction ? "Model predictions from the selected training run. Train and test partitions are identified in region details." : "Observed targets used in the selected training run.";
  $("#data-caption").textContent = `${state.model} · ${prediction ? "Model predictions" : "Observed targets"} · ${yearPartitionLabel(state.year)}`;
  $("#prediction-metrics").hidden = !prediction;
  const yearRows = Object.values(state.output[state.year] || {});
  for (const [metric, column] of [["risk", "risk_score"], ["cases", "predicted_cases"]]) {
    const button = $(`#metric-${metric}`);
    button.disabled = !yearRows.some(row => row[column] != null);
    button.title = button.disabled ? "Not available in this training run for this year" : "";
    button.setAttribute("aria-pressed", String(state.metric === metric));
  }
  if ($(`#metric-${state.metric}`).disabled) state.metric = !$("#metric-cases").disabled ? "cases" : "risk";
  for (const metric of ["risk", "cases"]) $(`#metric-${metric}`).setAttribute("aria-pressed", String(state.metric === metric));
  const risk = prediction && state.metric === "risk";
  const bins = risk ? [["low", "Low <0.35"], ["moderate", "Moderate 0.35–<0.64"], ["high", "High ≥0.64"], ["missing", "No data"]] : [["zero", "0–0.5"], ["few", ">0.5–5"], ["some", ">5–20"], ["many", ">20–50"], ["most", ">50"], ["missing", "No data"]];
  $("#map-legend").innerHTML = `<span class="legend-caption">${risk ? "RISK SCORE" : prediction ? "EXPECTED CASES" : "HUMAN CASES"}</span>` + bins.map(([level, label]) => `<span class="legend-filter ${level}"><span></span>${label}</span>`).join("");
  mapState.regions.forEach((region) => {
    region.count = state.historical[state.year]?.[region.id] ?? null;
    region.output = state.output[state.year]?.[region.id] ?? null;
    region.score = prediction ? region.output?.risk_score ?? null : null;
    region.level = risk ? region.score == null ? "missing" : classify(region.score) : caseLevel(metricValue(region));

    region.element.setAttribute("aria-label", `${region.name}, ${region.id}, ${state.year}, ${valueLabel(region)}`);
  });
  // Follow the year's highest value until the user explicitly chooses a region.
  if (!mapState.manualSelection) {
    const metric = (region) => metricValue(region) ?? -Infinity;
    mapState.selected = mapState.regions.reduce((best, region) =>
      !best || metric(region) > metric(best) ? region : best, null);
  }
  mapState.regions.forEach((region) => {
    region.element.setAttribute("class", `raw-boundary ${region.level}${region.id === mapState.selected?.id ? " selected" : ""}`);
  });
  $("#raw-map-tooltip").hidden = true;
  updateStatus();
  renderRegionPanel();
}
$("#year-select").addEventListener("change", (event) => {
  const [year, mode] = event.target.value.split(":");
  state.year = Number(year);
  state.mode = mode;
  refreshMap();
});

function partitionLabel(partition) {
  return ({train: "Training", test: "Test", validation: "Validation"})[partition] || partition || "Unspecified";
}
function yearPartitionLabel(year) {
  const partitions = [...new Set(Object.values(state.output[year] || {}).map(row => row.partition).filter(Boolean))];
  return partitions.length ? partitions.map(partitionLabel).join(" / ") : "Unspecified partition";
}
function updateYearOptions() {
  const years = [...new Set([...Object.keys(state.historical), ...Object.keys(state.output)])].map(Number).sort((a, b) => a - b);
  const options = [];
  for (const year of years) {
    const partition = yearPartitionLabel(year);
    if (Object.keys(state.historical[year] || {}).length) options.push({value: `${year}:data`, year, mode: "data", label: `${year} – Data (${partition})`});
    if (Object.values(state.output[year] || {}).some(row => row.risk_score != null || row.predicted_cases != null)) options.push({value: `${year}:prediction`, year, mode: "prediction", label: `${year} – Prediction (${partition})`});
  }
  let selected = options.find(option => option.year === state.year && option.mode === state.mode);
  selected ??= options.filter(option => option.mode === "data").at(-1) || options.at(-1);
  if (selected) { state.year = selected.year; state.mode = selected.mode; }
  $("#year-select").innerHTML = options.length ? options.map(option => `<option value="${option.value}">${escapeHTML(option.label)}</option>`).join("") : '<option>No available years</option>';
  $("#year-select").value = selected?.value || "";
  $("#year-select").disabled = !options.length;
}
async function selectTrainingRun(id) {
  const data = await loadTrainingRun(id);
  Object.assign(state, data);
  $("#model-label").textContent = `Model: ${data.model}`;
  updateYearOptions();
}
$("#run-select").addEventListener("change", async (event) => {
  const select = event.target;
  const previous = select.dataset.loaded;
  select.disabled = true;
  try { await selectTrainingRun(select.value); select.dataset.loaded = select.value; refreshMap(); }
  catch (error) { if (previous) select.value = previous; $("#raw-map-status").textContent = error.message; }
  finally { select.disabled = false; }
});
for (const metric of ["risk", "cases"]) $(`#metric-${metric}`).addEventListener("click", () => { state.metric = metric; refreshMap(); });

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
  const rank = selectedValue == null ? null : 1 + rankedRegions.filter((item) => rankingValue(item) > selectedValue).length;
  const ranking = rank == null
    ? '<div class="region-rank missing"><span>Unranked · No data</span></div>'
    : `<div class="region-rank ${region.level}"><strong>${formatNumber.format(rank)} <span>/ ${formatNumber.format(rankedRegions.length)}</span></strong><small>${prediction ? state.metric === "risk" ? "Highest risk" : "Highest expected cases" : "Highest reported cases"} · ${state.year}</small></div>`;
  const count = prediction ? region.output?.predicted_cases ?? null : region.count;
  const caseCount = count == null ? "No data" : formatNumber.format(count);
  const features = REGION_FEATURES.map((feature) => {
    const value = feature.value(region, state.year);
    const display = value == null ? "No data" : `${value}${feature.unit ? ` ${feature.unit}` : ""}`;
    return `<div class="region-feature"><dt>${escapeHTML(feature.label)}${feature.mock ? '<span class="mock-tag">MOCK</span>' : ""}</dt><dd>${escapeHTML(display)}</dd></div>`;
  }).join("");
  $("#region-panel-content").innerHTML = `
    <h2 id="region-panel-title">${escapeHTML(region.name)}</h2>
    <p class="region-panel-meta">${escapeHTML(region.id)} · ${escapeHTML(region.countryName)} · ${state.year} · ${escapeHTML(partitionLabel(region.output?.partition))}</p>
    ${ranking}
    <div class="region-case-count"><span>${prediction ? "Predicted human cases" : "Reported human cases"}</span><strong>${caseCount}</strong><small>${prediction ? count == null ? "No predicted count for this region and year" : `Model estimate · ${escapeHTML(region.output?.partition || "prediction")} partition` : region.count == null ? "No reported count for this region and year" : "Observed training target · annual count"}</small></div>
    ${prediction && state.metric === "risk" ? `<div class="region-prediction"><span>Predicted risk</span><strong>${escapeHTML(valueLabel(region))}</strong></div>` : ""}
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
const normalizeRegionSearch = (value) => value.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().trim();
let regionSearchMatches = [];
function searchRegions() {
  const query = normalizeRegionSearch($("#region-search-input").value);
  const results = $("#region-search-results");
  results.hidden = !query;
  regionSearchMatches = query ? mapState.regions.filter((region) =>
    normalizeRegionSearch(`${region.id} ${region.name} ${region.countryName}`).includes(query)
  ).sort((a, b) => Number(normalizeRegionSearch(b.id) === query) - Number(normalizeRegionSearch(a.id) === query) || a.name.localeCompare(b.name)).slice(0, 10) : [];
  results.innerHTML = regionSearchMatches.length
    ? regionSearchMatches.map((region) => `<button type="button" data-search-region="${escapeHTML(region.id)}"><strong>${escapeHTML(region.name)}</strong><small>${escapeHTML(region.id)} · ${escapeHTML(region.countryName)}</small></button>`).join("")
    : '<p>No matching regions</p>';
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
  if (regionSearchMatches.length && $("#region-search-input").value.trim()) chooseSearchRegion(regionSearchMatches[0].id);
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
  tooltip.innerHTML = `<strong>${escapeHTML(region.name)}</strong><small>${escapeHTML(region.id)} · ${escapeHTML(region.countryName)} · ${state.year}</small><div class="tooltip-level">${escapeHTML(valueLabel(region))}</div>`;
  tooltip.hidden = false;
  const bounds = $(".raw-map-viewport").getBoundingClientRect();
  tooltip.style.left = `${Math.max(8, Math.min(bounds.width - 200, event.clientX - bounds.left + 14))}px`;
  tooltip.style.top = `${Math.max(8, Math.min(bounds.height - 110, event.clientY - bounds.top - 95))}px`;
});
mapSvg.addEventListener("pointerup", (event) => {
  if (mapPointer && !mapPointer.moved && mapPointer.region)
    selectRegion(mapPointer.region);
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
const paintLoading = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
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

    await showLoading(5, "Finding available training runs…");
    const { runs } = await fetchTrainingJSON("/api/runs");
    if (!runs.length) throw new Error("No training runs found in outputs/train.");
    $("#run-select").innerHTML = runs.map(id => `<option value="${escapeHTML(id)}">${escapeHTML(id)}</option>`).join("");
    await showLoading(15, "Reading model predictions…");
    await selectTrainingRun(runs[0]);
    $("#run-select").disabled = false;
    $("#run-select").dataset.loaded = runs[0];
    await showLoading(30, "Loading region names…");
    const metadataResponse = await fetch("assets/map-data.json.gz", { signal: AbortSignal.timeout(60000) });
    if (!metadataResponse.ok) throw new Error("Region data unavailable");
    const buffer = await metadataResponse.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    const regionData = bytes[0] === 0x1f && bytes[1] === 0x8b
      ? await new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"))).json()
      : JSON.parse(new TextDecoder().decode(buffer));
    const metadata = new Map(regionData.regions.map((region) => [region.id, region]));
    await showLoading(40, "Downloading detailed map boundaries…");
    const response = await fetch("assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson", { signal: AbortSignal.timeout(60000) });
    if (!response.ok) throw new Error(`Boundary data returned ${response.status}`);
    const data = await response.json();
    const fragment = document.createDocumentFragment();
    let completed = 0;
    await showLoading(55, "Drawing region boundaries…");
    for (const feature of data.features) {
      if (completed++ % 20 === 0) await showLoading(55 + Math.round(35 * completed / data.features.length), `Drawing regions · ${completed} / ${data.features.length}`);
      const d = geometryPath(feature.geometry);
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
        id, element, name: region?.name || feature.properties.NUTS_NAME || id,
        countryName: region?.countryName || feature.properties.CNTR_CODE || "",
        score: null, level: null,
      });
    }
    await showLoading(92, "Applying model values to the map…");
    $("#raw-boundary-map").append(fragment);
    refreshMap();
    $("#region-search-input").disabled = false;
    loading.hidden = true;
    updateYearOptions();
    await showLoading(100, "Your map is ready");
    $("#main").inert = false;
    $("#main").setAttribute("aria-busy", "false");
    $("#startup-screen").hidden = true;
  } catch (error) {
    console.error("Could not load boundaries:", error);
    loading.innerHTML =
      `<strong>The map could not be loaded.</strong><span>${escapeHTML(error.message)}</span>`;
    status.textContent = "Map unavailable";
    $("#startup-title").textContent = "The map could not load";
    $("#startup-message").textContent = error.name === "TimeoutError" ? "The request took too long. Check that the Python server is running, then try again." : error.message;
    $("#startup-progress").hidden = true;
    $("#startup-hint").textContent = "Start the map with: uv run python scripts/serve_ui.py";
    $("#startup-retry").hidden = false;
  }
}


loadMap();
