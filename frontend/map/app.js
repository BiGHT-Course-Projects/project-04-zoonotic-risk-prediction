import { $, escapeHTML, makeSVG, renderIcons } from "../shared/ui.js";
import { fetchTrainingJSON, loadTrainingRun } from "../shared/data.js?v=mobile-05";
import { MapScale } from "./map-scale.js";
import { INITIAL_VIEW } from "./map-config.js";
import { createRegionPanel } from "./region-panel.js";
import { createMapNavigation } from "./map-navigation.js?v=mobile-05";
import { setupRegionSearch } from "./region-search.js";
import { loadRegions } from "./map-loader.js?v=mobile-05";

renderIcons();
// Application state
const formatNumber = new Intl.NumberFormat("en-GB");
const state = {
  year: null,
  month: null,
  periods: [],
  observed: {},
  output: {},
  mode: "prediction",
  model: "XGBoost",
  shapScope: "local",
  horizon: 1,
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
const metricValue = (region) => (isPrediction() ? region.output?.predicted_cases : region.observed);
let horizonRuns = [];
const mapSvg = $("#raw-boundary-map");
const selectionOutline = makeSVG("path", { class: "selection-outline", "aria-hidden": "true" });
const hoverOutline = makeSVG("path", { class: "hover-outline", "aria-hidden": "true" });
mapSvg.addEventListener("pointerover", (event) => {
  if (event.pointerType === "touch") return;
  const region = event.target.closest("[data-raw-region]");
  if (!region) return;
  hoverOutline.setAttribute("d", region.getAttribute("d"));
  mapSvg.append(hoverOutline);
});
mapSvg.addEventListener("pointerout", (event) => {
  if (event.target.closest("[data-raw-region]")) hoverOutline.remove();
});
const mapState = { regions: [], selected: null, manualSelection: false, view: { ...INITIAL_VIEW } };

const { renderRegionPanel, renderTooltipInterval } = createRegionPanel({
  state,
  mapState,
  metricValue,
  periodLabel,
  partitionLabel,
});
const navigation = createMapNavigation({
  mapSvg,
  mapState,
  onSelect: selectRegion,
  tooltipContent(region) {
    const partition = isPrediction() ? region.output?.partition : null;
    return `<strong>${escapeHTML(region.name)}</strong>
     <small>${escapeHTML(region.id)} · ${escapeHTML(region.countryName)} · ${periodLabel()}</small>
     <div class="tooltip-level">
       <strong>${escapeHTML(valueLabel(region, false))}</strong>
       ${partition ? `<small>${escapeHTML(partitionLabel(partition))}</small>` : ""}
     </div>
     ${renderTooltipInterval(region.output)}`;
  },
});
setupRegionSearch({ getRegions: () => mapState.regions, onSelect: selectRegion });

function valueLabel(region, includePartition = true) {
  const value = metricValue(region);
  if (value == null) return "No data";
  if (!isPrediction()) return `${formatNumber.format(value)} reported human cases`;
  const partition = region.output?.partition;
  const suffix = includePartition && partition ? ` · ${partition} partition` : "";
  return `${formatNumber.format(value)} expected cases${suffix}`;
}
function updateStatus() {
  const selected = mapState.selected;
  $("#raw-map-status").textContent = selected
    ? `${selected.name} (${selected.id}) · ${periodLabel()} · ${valueLabel(selected)}`
    : `${periodLabel()} · ${formatNumber.format(mapState.regions.length)} NUTS3 regions`;
}
function renderModeControls() {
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
    ? "XGBoost predictions for the selected period. " +
      "Training, validation and test partitions are identified in region details."
    : "Observed cases for the selected period.";
  const sourceLabel = prediction ? "Model predictions" : "Observed targets";
  const partition = periodPartitionLabel(activePeriodKey());
  $("#data-caption").textContent = `${state.model} · ${sourceLabel} · ${partition}`;
}

function renderLegend() {
  const prediction = isPrediction();
  const bins = MapScale.caseBins;
  $("#map-legend").innerHTML =
    `<span class="legend-caption">${prediction ? "EXPECTED CASES" : "HUMAN CASES"}</span>` +
    bins
      .map(
        ([level, label]) =>
          `<span class="legend-filter ${level}" data-case-level="${level}"><span></span>${label}</span>`,
      )
      .join("");
}

function updateRegionValues() {
  mapState.regions.forEach((region) => {
    region.observed = state.observed[activePeriodKey()]?.[region.id] ?? null;
    region.output = state.output[activePeriodKey()]?.[region.id] ?? null;
    region.level = MapScale.caseLevel(metricValue(region));
    region.element.dataset.caseLevel = region.level;

    region.element.setAttribute(
      "aria-label",
      `${region.name}, ${region.id}, ${periodLabel()}, ${valueLabel(region)}`,
    );
  });
}

function updateRegionSelection() {
  // Follow the period's highest value until the user explicitly chooses a region.
  if (!mapState.manualSelection) {
    const rankValue = (region) => metricValue(region) ?? -Infinity;
    mapState.selected = mapState.regions.reduce(
      (best, region) => (!best || rankValue(region) > rankValue(best) ? region : best),
      null,
    );
  }
  mapState.regions.forEach((region) => {
    const selected = region.id === mapState.selected?.id;
    region.element.setAttribute(
      "class",
      `raw-boundary ${region.level}${selected ? " selected" : ""}`,
    );
    region.element.setAttribute("aria-pressed", String(selected));
    region.element.setAttribute("tabindex", selected ? "0" : "-1");
  });
  if (mapState.selected) {
    selectionOutline.setAttribute("d", mapState.selected.element.getAttribute("d"));
    mapSvg.append(selectionOutline);
    if (hoverOutline.isConnected) mapSvg.append(hoverOutline);
  } else {
    selectionOutline.remove();
  }
}

function refreshMap() {
  renderModeControls();
  renderLegend();
  updateRegionValues();
  updateRegionSelection();
  $("#raw-map-tooltip").hidden = true;
  updateStatus();
  renderRegionPanel();
}
async function selectPeriod(year, month) {
  const previous = { year: state.year, month: state.month };
  $("#year-select").disabled = true;
  $("#month-select").disabled = true;
  $("#mode-chip").disabled = true;
  $("#map-horizon").disabled = true;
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
  } finally {
    $("#map-horizon").disabled = false;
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
    { train: "Training", test: "Test", validation: "Validation", forecast: "Forecast" }[
      partition
    ] ||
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
  $("#year-select").replaceChildren(
    ...(years.length
      ? years.map((year) => new Option(String(year), String(year)))
      : [new Option("No available years", "")]),
  );
  $("#year-select").value = selected ? String(selected.year) : "";
  $("#year-select").disabled = !selected;
  const months = periods.filter((period) => period.year === state.year && period.month != null);
  $("#month-control").hidden = !months.length;
  $("#month-select").replaceChildren(
    ...months.map(
      ({ month }) =>
        new Option(monthFormatter.format(new Date(Date.UTC(2000, month - 1))), String(month)),
    ),
  );
  $("#month-select").value = state.month == null ? "" : String(state.month);
  $("#month-select").disabled = !months.length;
}

$("#map-horizon").addEventListener("change", async (event) => {
  const selected = horizonRuns.find((row) => row.horizon === Number(event.target.value));
  if (!selected?.run) return;
  event.target.disabled = true;
  $("#year-select").disabled = true;
  $("#month-select").disabled = true;
  $("#mode-chip").disabled = true;
  try {
    await selectTrainingRun(selected.run);
    refreshMap();
  } catch (error) {
    $("#raw-map-status").textContent = error.message;
    event.target.value = String(state.horizon);
  } finally {
    updateYearOptions();
    renderModeControls();
    event.target.disabled = false;
  }
});

async function selectTrainingRun(id) {
  let run = await loadTrainingRun(id);
  // Compare horizons for the same target month when it exists in both runs.
  if (
    state.runId &&
    run.periods.some((period) => periodKey(period) === activePeriodKey()) &&
    periodKey(run) !== activePeriodKey()
  ) {
    run = await loadTrainingRun(id, { year: state.year, month: state.month });
  }
  Object.assign(state, run);
  $("#model-label").textContent = "XGBoost";
  state.model = "XGBoost";
  updateYearOptions();
  $("#map-horizon").value = String(state.horizon);
}

function resetRegionSelection() {
  mapState.manualSelection = false;
  mapState.selected = null;
  refreshMap();
}
$("#focus-region").addEventListener("click", navigation.zoomToSelected);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("#map-view").hidden && mapState.selected) resetRegionSelection();
});

function selectRegion(id) {
  const region = mapState.regions.find((item) => item.id === id);
  if (!region) return;
  mapState.manualSelection = true;
  mapState.selected = region;
  refreshMap();
  navigation.centerRegion(region);
}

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
    const { runs, horizons } = await fetchTrainingJSON("/api/runs");
    horizonRuns = horizons || runs.map((run) => ({ horizon: 1, run }));
    $("#map-horizon").replaceChildren(
      ...horizonRuns.map(({ horizon, run }) => {
        const option = new Option(
          `${horizon} ${horizon === 1 ? "month" : "months"} ahead${run ? "" : " · feature data needed"}`,
          String(horizon),
        );
        option.disabled = !run;
        return option;
      }),
    );
    $("#map-horizon").disabled = false;
    if (!runs.length) throw new Error("The XGBoost prediction output is not available.");
    await showLoading(15, "Reading monthly predictions…");
    await selectTrainingRun(runs[0]);
    const { fragment, regions } = await loadRegions({ onProgress: showLoading });
    mapState.regions = regions;
    await showLoading(92, "Applying model values to the map…");
    $("#raw-boundary-map").append(fragment);
    refreshMap();
    $("#region-search-input").disabled = false;
    loading.hidden = true;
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
    $("#startup-hint").textContent =
      error.name === "NotSupportedError"
        ? "Use an up-to-date browser to view the map."
        : "Start the map with: uv run python scripts/serve_ui.py";
    $("#startup-retry").hidden = false;
  }
}

loadMap();
