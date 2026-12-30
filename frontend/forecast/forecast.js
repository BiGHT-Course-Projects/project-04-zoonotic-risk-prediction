import { makeSVG, renderPredictionInterval, renderPredictionShap } from "../shared/ui.js";
import {
  fetchTrainingJSON,
  readApiJSON,
  loadMapMetadata,
  loadMapBoundaries,
  loadCountryBoundaries,
} from "../shared/data.js?v=mobile-04";
import { MapGeometry, svgPoint, zoomView } from "../map/map-geometry.js";
import { setupMapKeyboard } from "../map/map-navigation.js";
import { MapScale } from "../map/map-scale.js";
import { ForecastPeriods } from "./forecast-periods.js";
import {
  caseCount,
  countryDraftCsv,
  csvDocument,
  hasValidCountryRegions,
  isRegionComplete as hasCompleteHistory,
  summarizeCountry,
} from "./forecast-drafts.js";
import {
  INITIAL_VIEW,
  MAX_VIEW_WIDTH,
  FORECAST_MIN_VIEW_WIDTH,
  FORECAST_DRAG_THRESHOLD_PX,
  WHEEL_ZOOM_STEP,
  ZOOM_STEP,
  REQUEST_TIMEOUT_MS,
} from "../map/map-config.js";
// Drafts stay in this tab. Forecast requests send case counts to the local server,
// which combines them with the selected region's saved public features.
(() => {
  const byId = (id) => document.getElementById(id);
  const map = byId("forecast-map");
  const picker = byId("forecast-area-select");
  const monthPicker = byId("forecast-month");
  const horizonPicker = byId("forecast-horizon");
  const form = byId("forecast-form");
  const submit = byId("forecast-submit");
  const countryForm = byId("forecast-country-form");
  const countrySubmit = byId("forecast-country-submit");
  const csvInput = byId("forecast-csv-file");
  const templateButton = byId("forecast-template-download");
  const formatCases = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 3 });

  const drafts = new Map();
  const selections = { country: "", region: "" };
  const regionCountries = new Map();
  const regionNames = new Map();
  let metadata;
  let options;
  let pendingRequest;
  let pendingTemplate;
  let requestVersion = 0;
  let loading = false;
  let loadingHorizon = false;
  let scope = "region";
  let activeMonth = "";
  let areas = [];
  let selected;
  let view = { ...INITIAL_VIEW };
  let pointer;
  let legendKey;

  const draftKey = (id) => `${scope}:${activeMonth}:${id}`;
  const areaType = () => (scope === "country" ? "country" : "NUTS3 region");
  const caseBins = () => (scope === "country" ? MapScale.countryCaseBins : MapScale.caseBins);
  const monthLabel = () => ForecastPeriods.from(activeMonth, 1)?.origin;
  const regionalDraft = (id) => drafts.get(`region:${activeMonth}:${id}`);
  const isRegionComplete = (draft) => hasCompleteHistory(draft, horizonPicker.value);
  const countryState = (id) =>
    summarizeCountry({
      ids: options?.country_regions?.[id] ?? [],
      countryDraft: drafts.get(`country:${activeMonth}:${id}`),
      getRegionDraft: regionalDraft,
      regionNames,
      horizon: horizonPicker.value,
    });

  const predictionFor = (id) =>
    scope === "country"
      ? countryState(id).prediction
      : regionalDraft(id)?.predictions?.[horizonPicker.value];

  function markRegionalEdit(id) {
    const country = regionCountries.get(id);
    if (!country) return;
    const key = `country:${activeMonth}:${country}`;
    const previous = drafts.get(key);
    drafts.set(key, {
      ...previous,
      pendingCsv: false,
      regionalEdits: true,
      csvFile: previous?.pendingCsv ? undefined : previous?.csvFile,
      predictions: {},
    });
  }

  function renderReportedTotal() {
    const country = scope === "country" ? selected?.id : regionCountries.get(selected?.id);
    const box = byId("forecast-reported-total");
    box.hidden = !country || !activeMonth;
    if (box.hidden) return;
    const state = countryState(country);
    const name = metadata?.countries.find((area) => area.id === country)?.name || country;
    byId("forecast-reported-country").textContent = `${name} · reported total`;
    byId("forecast-reported-cases").textContent =
      state.total == null ? "No data" : formatCases.format(state.total);
    byId("forecast-reported-coverage").textContent =
      `${state.known} / ${state.count} NUTS3 counts entered${state.countsComplete ? " · complete total" : " · partial total"}`;
  }

  function cancelPrediction() {
    requestVersion++;
    pendingRequest?.abort();
    pendingRequest = undefined;
    byId("forecast-error").hidden = true;
  }

  function unavailableReason() {
    if (loadingHorizon) return "Loading available forecast periods…";
    if (!(options?.horizons || [1]).includes(Number(horizonPicker.value)))
      return "Saved model features are unavailable for this horizon.";
    if (!activeMonth) return "Select an observation month above to enter data.";
    if (!options?.observation_months.includes(activeMonth))
      return "Saved public features are unavailable for this observation month. Choose a month in the available range.";
    if (!selected) return `Select a ${areaType()} to forecast.`;
    if (scope === "country") {
      const regions = options.country_regions?.[selected.id];
      if (!regions?.length) return "No NUTS3 reference regions are available for this country.";
      const missing = regions.filter((id) => !options.region_ids.includes(id));
      if (missing.length)
        return `Saved public features are missing for ${missing.length} NUTS3 regions. A complete country forecast is unavailable.`;
      return "";
    }
    if (!options.region_ids.includes(selected.id))
      return "Saved public features are unavailable for this region. Select another NUTS3 region.";
    return "";
  }

  function updateHistoryPeriod() {
    const periods = ForecastPeriods.from(activeMonth, horizonPicker.value);
    byId("forecast-history-period").textContent = periods
      ? `Comparison month: ${periods.history}, one year before ${periods.target}.`
      : "Use the forecast month’s count one year earlier.";
  }

  function renderResult() {
    const prediction = selected && activeMonth ? predictionFor(selected.id) : undefined;
    const unavailable = unavailableReason();
    const country = scope === "country" && selected ? countryState(selected.id) : undefined;
    const countryDraft = drafts.get(draftKey(selected?.id));
    submit.disabled = Boolean(unavailable || pendingRequest);
    countrySubmit.disabled = Boolean(
      unavailable ||
      pendingRequest ||
      !(countryDraft?.pendingCsv ? countryDraft.csvFile : country?.inputsComplete),
    );
    countrySubmit.setAttribute("aria-busy", String(Boolean(pendingRequest)));
    byId("forecast-country-submit-label").textContent = pendingRequest
      ? "Predicting…"
      : "Predict whole country";
    templateButton.disabled = Boolean(unavailable || pendingTemplate);
    templateButton.textContent = pendingTemplate ? "Preparing CSV…" : "Download blank CSV";
    submit.setAttribute("aria-busy", String(Boolean(pendingRequest)));
    byId("forecast-submit-label").textContent = pendingRequest ? "Predicting…" : "Predict cases";
    byId("forecast-result").hidden = !prediction;
    if (!prediction) delete byId("forecast-result-cases").dataset.caseLevel;
    byId("forecast-country-results").hidden = !prediction?.regions;
    byId("forecast-form-hint").textContent =
      unavailable ||
      `Changes apply only to ${selected.name} for ${monthLabel()}. Use completed monthly totals.`;
    if (scope === "country" && !unavailable) {
      const draft = drafts.get(draftKey(selected.id));
      const periods = ForecastPeriods.from(activeMonth, horizonPicker.value);
      byId("forecast-form-hint").textContent = country.inputsComplete
        ? `All ${country.count} regional case histories are complete. Predict whole country to recalculate using the current NUTS3 entries.`
        : `Fill all ${options.country_regions[selected.id].length} regional rows: current cases for ${periods.origin}, historical cases for ${periods.history}. Upload a completed CSV or finish the individual NUTS3 entries.`;
      byId("forecast-csv-file-note").textContent = draft?.regionalEdits
        ? "Using current NUTS3 entries · regional edits replace the imported counts"
        : draft?.csvFile
          ? `Selected: ${draft.csvFile.name}`
          : "No file selected · maximum 1 MB";
      csvInput.required = !draft?.csvFile && !country.inputsComplete;
    }
    if (prediction) {
      byId("forecast-result-label").textContent = prediction.regions
        ? "Total predicted human cases"
        : "Predicted human cases";
      byId("forecast-result-cases").textContent = formatCases.format(prediction.cases);
      byId("forecast-result-cases").dataset.caseLevel = MapScale.caseLevel(
        prediction.cases,
        caseBins(),
      );
      byId("forecast-result-period").textContent = `${selected.name} · ${prediction.target}`;
      const model = prediction.weighted ? "Weighted XGBoost" : "XGBoost";
      const details = [`${model} · saved public features for ${monthLabel()}.`];
      if (prediction.regions)
        details.push(`Sum of ${prediction.regions.length} regional estimates.`);
      if (prediction.clipped) {
        details.push(
          prediction.regions
            ? "Negative regional estimates displayed as zero before summing."
            : "Negative estimate displayed as zero.",
        );
      }
      byId("forecast-result-note").textContent = details.join(" ");
      byId("forecast-form-hint").textContent =
        "Prediction calculated for this area and period. Editing its inputs clears the result.";
      byId("forecast-shap").hidden = Boolean(prediction.regions);
      byId("forecast-interval").hidden = Boolean(prediction.regions);
      if (!prediction.regions)
        renderPredictionInterval(byId("forecast-interval"), prediction.interval);
      if (!prediction.regions) renderPredictionShap(byId("forecast-shap"), prediction.shap);
      if (prediction.regions) {
        byId("forecast-country-results-title").textContent =
          `${prediction.regions.length} regional predictions`;
        const body = byId("forecast-country-results-body");
        body.replaceChildren();
        for (const row of prediction.regions) {
          const tr = document.createElement("tr");
          for (const value of [
            row.nuts_id,
            row.nuts_name,
            formatCases.format(row.predicted_cases),
          ]) {
            const td = document.createElement("td");
            td.textContent = value;
            tr.append(td);
          }
          body.append(tr);
        }
      }
    }
    renderReportedTotal();
  }

  function updateAreaStyles() {
    renderLegend();
    const period = monthLabel();
    // Aggregate each country only once per redraw; each aggregate scans its regions.
    const countryStates = new Map();
    const areaState = (id) => {
      if (scope === "region") {
        const draft = regionalDraft(id);
        return {
          prediction: draft?.predictions?.[horizonPicker.value],
          complete: isRegionComplete(draft),
        };
      }
      if (!countryStates.has(id)) countryStates.set(id, countryState(id));
      const state = countryStates.get(id);
      return { prediction: state.prediction, complete: state.inputsComplete };
    };
    let completed = 0;
    for (const area of areas) {
      const active = area.id === selected?.id;
      const { prediction, complete } = areaState(area.id);
      if (complete) completed++;
      const tabStop = active || (!selected && area === areas[0]);
      const previous = area.rendered;
      if (
        previous &&
        previous.active === active &&
        previous.tabStop === tabStop &&
        previous.prediction === prediction &&
        previous.period === period
      )
        continue;
      area.rendered = { active, tabStop, prediction, period };
      area.element.classList.toggle("is-selected", active);
      area.element.dataset.forecastStatus = prediction ? "predicted" : "not-predicted";
      area.element.dataset.caseLevel = MapScale.caseLevel(prediction?.cases ?? null, caseBins());
      const valueLabel = prediction
        ? `${prediction.target}: ${formatCases.format(prediction.cases)} predicted cases`
        : "No prediction";
      area.element.querySelector("title").textContent =
        `${area.name}${period ? ` · ${period}` : ""} · ${valueLabel}`;
      area.element.setAttribute("aria-description", valueLabel);
      area.element.setAttribute("aria-pressed", String(active));
      area.element.setAttribute("tabindex", tabStop ? "0" : "-1");
    }
    const selectedState = selected && areaState(selected.id);
    const selectedStatus = selectedState?.prediction
      ? "Prediction calculated"
      : selectedState?.complete
        ? "Case data complete"
        : "Case data required";
    byId("forecast-map-status").textContent = !activeMonth
      ? "Select an observation month to view or add data."
      : selected
        ? `${selected.name} · ${period} · ${selectedStatus}`
        : `${areas.length} ${scope === "country" ? "countries" : "NUTS3 regions"} available · Select an area`;
    byId("forecast-entry-count").textContent =
      `${completed} ${completed === 1 ? "area" : "areas"} completed${activeMonth ? ` · ${monthLabel()}` : ""}`;
  }

  function setFormValues(values = {}) {
    form.elements.current_human_count.value = values.current_human_count ?? "";
    form.elements.human_count_lag_12.value = values.histories?.[horizonPicker.value] ?? "";
    updateHistoryPeriod();
    renderResult();
  }

  function selectArea(id) {
    cancelPrediction();
    pendingTemplate?.abort();
    pendingTemplate = undefined;
    selected = areas.find((area) => area.id === id);
    selections[scope] = selected?.id ?? "";
    picker.value = selected?.id ?? "";
    const countryMode = scope === "country";
    form.hidden = countryMode;
    countryForm.hidden = !countryMode;
    byId("forecast-fields").disabled = countryMode || !selected || !activeMonth;
    byId("forecast-country-fields").disabled = !countryMode || !selected || !activeMonth;
    csvInput.value = "";
    byId("forecast-area-title").textContent = selected?.name ?? `Select a ${areaType()}`;
    byId("forecast-area-description").textContent = selected
      ? scope === "country"
        ? `${options?.country_regions?.[selected.id]?.length ?? 0} NUTS3 regions · upload regional case counts`
        : `${selected.id} · ${selected.countryName}`
      : "Click on the map or choose an area from the list above.";
    setFormValues(selected ? drafts.get(draftKey(selected.id)) : undefined);
    byId("forecast-edit-period").textContent = activeMonth
      ? `Editing ${monthLabel()} only`
      : "Select an observation month above to enter data.";
    updateAreaStyles();
  }

  function saveDraft() {
    if (!selected || !activeMonth) return;
    cancelPrediction();
    const previous = drafts.get(draftKey(selected.id));
    const current = form.elements.current_human_count.value;
    const history = form.elements.human_count_lag_12.value;
    const predictions =
      current === previous?.current_human_count ? { ...previous?.predictions } : {};
    if (history !== previous?.histories?.[horizonPicker.value])
      delete predictions[horizonPicker.value];
    const values = {
      current_human_count: current,
      histories: {
        ...previous?.histories,
        [horizonPicker.value]: history,
      },
      predictions,
    };
    drafts.set(draftKey(selected.id), values);
    if (
      current !== previous?.current_human_count ||
      history !== previous?.histories?.[horizonPicker.value]
    )
      markRegionalEdit(selected.id);
    updateHistoryPeriod();
    renderResult();
    updateAreaStyles();
  }

  function availableAreas() {
    return (scope === "region" ? metadata.regions : metadata.countries).map((area) => ({
      ...area,
    }));
  }

  function renderMap() {
    areas = availableAreas().sort((a, b) => a.name.localeCompare(b.name));
    if (!areas.length) throw new Error("No area boundaries are available.");
    const fragment = document.createDocumentFragment();
    const contextPaths = (metadata.countries ?? []).filter((country) => country.path);
    for (const country of contextPaths) {
      fragment.append(makeSVG("path", { d: country.path, class: "forecast-context" }));
    }
    for (const area of areas) {
      const path = makeSVG("path", {
        d: area.path,
        class: `forecast-area ${scope === "country" ? "country-area" : "region-area"}`,
        "data-forecast-area": area.id,
        role: "button",
        tabindex: "-1",
        "aria-label": `Select ${area.name}${scope === "region" ? ` (${area.id})` : ""}`,
      });
      const title = makeSVG("title", {});
      title.textContent = scope === "country" ? area.name : `${area.name} · ${area.id}`;
      path.append(title);
      area.element = path;
      fragment.append(path);
    }
    if (scope === "country") {
      for (const country of contextPaths) {
        fragment.append(makeSVG("path", { d: country.path, class: "forecast-country-outline" }));
      }
    }
    map.replaceChildren(fragment);
    map.setAttribute("aria-label", `Select a ${areaType()} for your forecast`);
    picker.replaceChildren(new Option(`Select a ${areaType()}`, ""));
    for (const area of areas) {
      picker.add(
        new Option(
          scope === "country" ? area.name : `${area.name} · ${area.id} · ${area.countryName}`,
          area.id,
        ),
      );
    }
    picker.disabled = false;
    selectArea(selections[scope]);
  }

  function updateAvailablePeriods() {
    for (const option of horizonPicker.options) {
      const supported = (options.horizons || [1]).includes(Number(option.value));
      option.disabled = !supported;
      option.textContent = `${option.value} ${option.value === "1" ? "month" : "months"} ahead${supported ? "" : " · feature data needed"}`;
    }
    const months = options.observation_months;
    if (!months.length) throw new Error("No saved forecast features are available.");
    const placeholder = new Option("Select a month", "");
    monthPicker.replaceChildren(placeholder);
    let group;
    for (const month of [...months].reverse()) {
      const year = month.slice(0, 4);
      if (group?.label !== year) {
        group = document.createElement("optgroup");
        group.label = year;
        monthPicker.append(group);
      }
      group.append(new Option(ForecastPeriods.from(month, 1).origin, month));
    }
    if (!months.includes(activeMonth)) activeMonth = "";
    monthPicker.value = activeMonth;
    monthPicker.disabled = false;
    byId("forecast-data-note").textContent =
      `Uses saved public features for the selected month. Available observations: ${ForecastPeriods.from(months[0], 1).origin}–${ForecastPeriods.from(months.at(-1), 1).origin}. Monthly API refresh is not connected.`;
  }

  async function loadMap() {
    if (metadata || loading) return;
    loading = true;
    byId("forecast-map-message").hidden = false;
    byId("forecast-map-message-text").textContent = "Loading available areas…";
    byId("forecast-map-retry").hidden = true;
    try {
      const [names, boundaries, countries, forecastOptions] = await Promise.all([
        loadMapMetadata(),
        loadMapBoundaries(),
        loadCountryBoundaries(),
        fetchTrainingJSON("/api/forecast-options"),
      ]);
      options = forecastOptions;
      regionCountries.clear();
      for (const [country, ids] of Object.entries(options.country_regions ?? {}))
        for (const id of ids) regionCountries.set(id, country);
      updateAvailablePeriods();
      const metadataNames = new Map(names.regions.map((region) => [region.id, region]));
      const regions = [];
      for (const [index, feature] of boundaries.features.entries()) {
        if (index % 50 === 0) {
          byId("forecast-map-message-text").textContent =
            `Drawing detailed boundaries · ${index} / ${boundaries.features.length}`;
          await new Promise((resolve) => requestAnimationFrame(resolve));
        }
        const properties = feature.properties;
        const id = properties.NUTS_ID;
        const path = MapGeometry.path(feature.geometry);
        if (!id || !path) continue;
        const name = metadataNames.get(id);
        regions.push({
          id,
          name: name?.name || properties.NAME_LATN || properties.NUTS_NAME || id,
          countryName: name?.countryName || properties.NAME_ENGL || properties.CNTR_CODE,
          path,
        });
      }
      metadata = {
        regions,
        countries: countries.features.map((feature) => ({
          id: feature.properties.CNTR_CODE,
          name: feature.properties.NAME_ENGL || feature.properties.CNTR_CODE,
          path: MapGeometry.path(feature.geometry),
        })),
      };
      regionNames.clear();
      for (const region of regions) regionNames.set(region.id, region.name);
      renderMap();
      byId("forecast-map-message").hidden = true;
    } catch (error) {
      metadata = undefined;
      picker.disabled = true;
      monthPicker.disabled = true;
      byId("forecast-map-message-text").textContent = `The map could not load. ${error.message}`;
      byId("forecast-map-retry").hidden = false;
    } finally {
      loading = false;
    }
  }

  function applyView() {
    map.setAttribute("viewBox", `${view.x} ${view.y} ${view.w} ${view.h}`);
  }

  function zoom(factor, center = { x: view.x + view.w / 2, y: view.y + view.h / 2 }) {
    view = zoomView(view, factor, FORECAST_MIN_VIEW_WIDTH, MAX_VIEW_WIDTH, center);
    applyView();
  }

  const mapPoint = (event, inverse = map.getScreenCTM().inverse()) => svgPoint(event, inverse);
  map.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    const inverse = map.getScreenCTM().inverse();
    pointer = {
      inverse,
      point: mapPoint(event, inverse),
      clientX: event.clientX,
      clientY: event.clientY,
      view: { ...view },
      area: event.target.closest("[data-forecast-area]")?.dataset.forecastArea,
      moved: false,
    };
    map.setPointerCapture(event.pointerId);
  });
  map.addEventListener("pointermove", (event) => {
    if (!pointer) return;
    if (
      Math.hypot(event.clientX - pointer.clientX, event.clientY - pointer.clientY) >
      FORECAST_DRAG_THRESHOLD_PX
    )
      pointer.moved = true;
    if (!pointer.moved) return;
    const point = mapPoint(event, pointer.inverse);
    view.x = pointer.view.x - (point.x - pointer.point.x);
    view.y = pointer.view.y - (point.y - pointer.point.y);
    applyView();
  });
  map.addEventListener("pointerup", (event) => {
    if (pointer && !pointer.moved && pointer.area) selectArea(pointer.area);
    pointer = undefined;
    if (map.hasPointerCapture(event.pointerId)) map.releasePointerCapture(event.pointerId);
  });
  map.addEventListener("pointercancel", () => {
    pointer = undefined;
  });
  map.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      zoom(event.deltaY > 0 ? WHEEL_ZOOM_STEP : 1 / WHEEL_ZOOM_STEP, mapPoint(event));
    },
    { passive: false },
  );
  setupMapKeyboard({
    map,
    getAreas: () => areas,
    getSelectedId: () => selected?.id,
    selector: "[data-forecast-area]",
    attribute: "data-forecast-area",
    onSelect: selectArea,
  });

  byId("forecast-map-zoom-in").addEventListener("click", () => zoom(ZOOM_STEP));
  byId("forecast-map-zoom-out").addEventListener("click", () => zoom(1 / ZOOM_STEP));
  byId("forecast-map-reset").addEventListener("click", () => {
    view = { ...INITIAL_VIEW };
    applyView();
  });
  applyView();
  byId("forecast-map-retry").addEventListener("click", loadMap);
  byId("forecast-view-button").addEventListener("click", loadMap);
  picker.addEventListener("change", () => selectArea(picker.value));
  byId("forecast-show-regions").addEventListener("click", () => {
    const radio = document.querySelector('input[name="forecast-scope"][value="region"]');
    radio.checked = true;
    radio.dispatchEvent(new Event("change", { bubbles: true }));
  });
  monthPicker.addEventListener("change", () => {
    activeMonth = options?.observation_months.includes(monthPicker.value) ? monthPicker.value : "";
    selectArea(selected?.id);
  });
  for (const radio of document.querySelectorAll('[name="forecast-scope"]')) {
    radio.addEventListener("change", () => {
      const country = scope === "country" ? selected?.id : regionCountries.get(selected?.id);
      scope = radio.value;
      if (country) {
        if (scope === "country") selections.country = country;
        else {
          const regions = options?.country_regions?.[country] ?? [];
          if (!regions.includes(selections.region))
            selections.region =
              regions.find((id) => isRegionComplete(regionalDraft(id))) ?? regions[0] ?? "";
        }
      }
      selected = undefined;
      byId("forecast-area-label").textContent =
        scope === "country" ? "Find a country" : "Find a NUTS3 region";
      if (metadata) renderMap();
      else selectArea("");
    });
  }
  form.addEventListener("input", saveDraft);
  form.addEventListener("change", saveDraft);
  horizonPicker.addEventListener("change", async () => {
    cancelPrediction();
    pendingTemplate?.abort();
    pendingTemplate = undefined;
    const previousHorizon = options.horizon ?? 1;
    let failure;
    loadingHorizon = true;
    horizonPicker.disabled = true;
    monthPicker.disabled = true;
    selectArea(selected?.id);
    try {
      const query = new URLSearchParams({ horizon: horizonPicker.value });
      options = await fetchTrainingJSON(`/api/forecast-options?${query}`);
      updateAvailablePeriods();
      for (const [key, draft] of drafts) {
        if (key.startsWith("country:")) {
          draft.pendingCsv = false;
          draft.csvFile = undefined;
        }
      }
    } catch (error) {
      horizonPicker.value = String(previousHorizon);
      failure = error.message;
    } finally {
      loadingHorizon = false;
      horizonPicker.disabled = false;
      monthPicker.disabled = false;
      selectArea(selected?.id);
      if (failure) {
        byId("forecast-error").textContent = failure;
        byId("forecast-error").hidden = false;
      }
    }
  });
  form.addEventListener("reset", (event) => {
    event.preventDefault();
    cancelPrediction();
    if (selected && activeMonth) {
      drafts.delete(draftKey(selected.id));
      markRegionalEdit(selected.id);
    }
    setFormValues();
    updateAreaStyles();
  });
  async function submitForecast(event) {
    event.preventDefault();
    if (unavailableReason()) return;
    const countryMode = scope === "country";
    if (!countryMode) saveDraft();
    if (!countryMode && !isRegionComplete(regionalDraft(selected.id))) return;
    const draft = drafts.get(draftKey(selected.id));
    const file = countryMode && draft?.pendingCsv ? draft.csvFile : null;
    if (countryMode && !file && !countryState(selected.id).inputsComplete) return;
    if (countryMode) cancelPrediction();
    const periods = ForecastPeriods.from(activeMonth, horizonPicker.value);
    const key = draftKey(selected.id);
    const horizon = horizonPicker.value;
    const version = ++requestVersion;
    const controller = new AbortController();
    pendingRequest = controller;
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    renderResult();
    try {
      const payload = countryMode
        ? {
            country_code: selected.id,
            observation_month: activeMonth,
            horizon: Number(horizon),
          }
        : {
            scope,
            nuts_id: selected.id,
            observation_month: activeMonth,
            horizon: Number(horizon),
            current_human_count: Number(form.elements.current_human_count.value),
            human_count_lag_12: Number(form.elements.human_count_lag_12.value),
          };
      if (countryMode) {
        payload.csv = file
          ? await file.text()
          : countryDraftCsv({
              country: selected.id,
              ids: options.country_regions[selected.id],
              month: activeMonth,
              periods,
              getRegionDraft: regionalDraft,
              regionNames,
              horizon,
            });
      }
      if (version !== requestVersion) return;
      const response = await fetch(countryMode ? "/api/predict-country" : "/api/predict-forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify(payload),
      });
      const result = await readApiJSON(response, "Prediction failed. Please try again.");
      if (version !== requestVersion) return;
      if (!Number.isFinite(result.predicted_cases) || result.predicted_cases < 0)
        throw new Error("The server returned an invalid case prediction.");
      if (
        countryMode &&
        !hasValidCountryRegions(result.regions, options.country_regions[selected.id])
      )
        throw new Error("The server returned invalid or incomplete regional predictions.");
      drafts.get(key).predictions[horizon] = {
        cases: result.predicted_cases,
        target: periods.target,
        weighted: result.weighted,
        clipped: result.clipped_to_zero,
        regions: result.regions,
        forecastMonth: result.forecast_month,
        shap: result.shap_top5,
        interval: result.prediction_interval,
      };
      if (countryMode) {
        const draft = drafts.get(key);
        draft.pendingCsv = false;
        // Make each uploaded regional forecast available in the NUTS3 map/editor.
        for (const row of result.regions) {
          const previous = regionalDraft(row.nuts_id);
          const sameCount = caseCount(previous?.current_human_count) === row.current_human_count;
          drafts.set(`region:${activeMonth}:${row.nuts_id}`, {
            current_human_count: String(row.current_human_count),
            histories: { ...previous?.histories, [horizon]: String(row.human_count_lag_12) },
            predictions: {
              ...(sameCount ? previous?.predictions : {}),
              [horizon]: {
                cases: row.predicted_cases,
                target: periods.target,
                weighted: result.weighted,
                clipped: row.clipped_to_zero,
                forecastMonth: result.forecast_month,
                shap: row.shap_top5,
                interval: row.prediction_interval,
              },
            },
          });
        }
      }
    } catch (error) {
      if (version !== requestVersion) return;
      byId("forecast-error").textContent =
        error.name === "AbortError" ? "Prediction timed out. Please try again." : error.message;
      byId("forecast-error").hidden = false;
    } finally {
      clearTimeout(timeout);
      if (version === requestVersion) {
        pendingRequest = undefined;
        renderResult();
        updateAreaStyles();
      }
    }
  }
  form.addEventListener("submit", submitForecast);
  countryForm.addEventListener("submit", submitForecast);

  csvInput.addEventListener("change", () => {
    cancelPrediction();
    const file = csvInput.files[0];
    if (file && file.size > 1024 * 1024) {
      csvInput.value = "";
      if (selected && activeMonth)
        drafts.set(draftKey(selected.id), { pendingCsv: true, predictions: {} });
      byId("forecast-error").textContent = "Upload a CSV file no larger than 1 MB.";
      byId("forecast-error").hidden = false;
    } else if (selected && activeMonth) {
      drafts.set(draftKey(selected.id), {
        csvFile: file,
        pendingCsv: Boolean(file),
        predictions: {},
      });
    }
    renderResult();
    updateAreaStyles();
  });
  countryForm.addEventListener("reset", (event) => {
    event.preventDefault();
    cancelPrediction();
    if (selected && activeMonth) {
      drafts.delete(draftKey(selected.id));
      for (const id of options.country_regions[selected.id] ?? [])
        drafts.delete(`region:${activeMonth}:${id}`);
    }
    csvInput.value = "";
    renderResult();
    updateAreaStyles();
  });

  function downloadFile(blob, filename) {
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  templateButton.addEventListener("click", async () => {
    if (unavailableReason()) return;
    const country = selected.id;
    const month = activeMonth;
    const controller = new AbortController();
    pendingTemplate = controller;
    byId("forecast-error").hidden = true;
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    renderResult();
    try {
      const query = new URLSearchParams({
        country,
        observation_month: month,
        horizon: horizonPicker.value,
      });
      const response = await fetch(`/api/forecast-template?${query}`, {
        signal: controller.signal,
      });
      if (!response.ok) await readApiJSON(response, "The CSV template could not be prepared.");
      const blob = await response.blob();
      if (pendingTemplate === controller) downloadFile(blob, `forecast_${country}_${month}.csv`);
    } catch (error) {
      if (pendingTemplate !== controller) return;
      byId("forecast-error").textContent =
        error.name === "AbortError"
          ? "Template download timed out. Please try again."
          : error.message;
      byId("forecast-error").hidden = false;
    } finally {
      clearTimeout(timeout);
      if (pendingTemplate === controller) {
        pendingTemplate = undefined;
        renderResult();
      }
    }
  });
  byId("forecast-results-download").addEventListener("click", () => {
    const prediction = selected && predictionFor(selected.id);
    if (!prediction?.regions) return;
    const rows = [
      ["nuts_id", "nuts_name", "observation_month", "forecast_month", "predicted_cases"],
      ...prediction.regions.map((row) => [
        row.nuts_id,
        row.nuts_name,
        activeMonth,
        prediction.forecastMonth,
        row.predicted_cases,
      ]),
    ];
    downloadFile(
      new Blob([csvDocument(rows)], {
        type: "text/csv;charset=utf-8",
      }),
      `predictions_${selected.id}_${activeMonth}.csv`,
    );
  });

  function renderLegend() {
    const key = `${scope}:${activeMonth}:${horizonPicker.value}`;
    if (key === legendKey) return;
    legendKey = key;
    const legend = byId("forecast-map-key");
    const metric = "Predicted cases";
    const periods = ForecastPeriods.from(activeMonth, horizonPicker.value);
    const period = periods ? periods.target : "";
    legend.setAttribute("aria-label", `${metric} scale`);
    legend
      .querySelectorAll(".forecast-legend-caption, .forecast-legend-bin, .forecast-scale-note")
      .forEach((element) => element.remove());
    const caption = document.createElement("span");
    caption.className = "forecast-legend-caption";
    caption.textContent = [
      metric,
      period,
      scope === "country" ? "country scale (×10)" : "NUTS3 scale",
    ]
      .filter(Boolean)
      .join(" · ");
    legend.append(caption);
    for (const [level, label] of caseBins()) {
      const bin = document.createElement("span");
      bin.className = "forecast-legend-bin";
      bin.dataset.caseLevel = level;
      const swatch = document.createElement("i");
      swatch.setAttribute("aria-hidden", "true");
      bin.append(swatch, level === "missing" ? "No prediction" : label);
      legend.append(bin);
    }
    if (scope === "country") {
      const note = document.createElement("small");
      note.className = "forecast-scale-note";
      note.textContent =
        "Country cutoffs are 10× the NUTS3 cutoffs. Colors show the sum of all current regional predictions. Countries without a complete forecast are gray.";
      legend.append(note);
    }
  }
  renderLegend();
})();
