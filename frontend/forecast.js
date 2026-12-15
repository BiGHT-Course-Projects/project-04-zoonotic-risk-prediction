import {
  fetchTrainingJSON,
  loadMapMetadata,
  loadMapBoundaries,
  loadCountryBoundaries,
} from "./data.js";
import { MapGeometry } from "./map-geometry.js";
import { MapScale } from "./map-scale.js";
import { ForecastPeriods } from "./forecast-periods.js";
import {
  INITIAL_VIEW,
  MAX_VIEW_WIDTH,
  FORECAST_MIN_VIEW_WIDTH,
  FORECAST_DRAG_THRESHOLD_PX,
  WHEEL_ZOOM_STEP,
  ZOOM_STEP,
  REQUEST_TIMEOUT_MS,
} from "./map-config.js";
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

  function svgElement(tag, attributes) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    return element;
  }

  const draftKey = (id) => `${scope}:${activeMonth}:${id}`;
  const areaType = () => (scope === "country" ? "country" : "NUTS3 region");
  const monthLabel = () => ForecastPeriods.from(activeMonth, 1)?.origin;
  const caseCount = (value) => {
    const count = Number(value);
    return value != null && value !== "" && Number.isSafeInteger(count) && count >= 0
      ? count
      : null;
  };
  const regionalDraft = (id) => drafts.get(`region:${activeMonth}:${id}`);
  const isRegionComplete = (draft) =>
    caseCount(draft?.current_human_count) != null &&
    caseCount(draft?.histories?.[horizonPicker.value]) != null;

  function countryState(id) {
    const ids = options?.country_regions?.[id] ?? [];
    const country = drafts.get(`country:${activeMonth}:${id}`);
    let known = 0;
    let total = 0;
    const regions = [];
    let inputsComplete = ids.length > 0;
    for (const nutsId of ids) {
      const draft = regionalDraft(nutsId);
      const count = caseCount(draft?.current_human_count);
      if (count != null) {
        known++;
        total += count;
      }
      inputsComplete &&= isRegionComplete(draft);
      const prediction = draft?.predictions?.[horizonPicker.value];
      if (prediction && isRegionComplete(draft))
        regions.push({
          nuts_id: nutsId,
          nuts_name: regionNames.get(nutsId) || nutsId,
          current_human_count: count,
          human_count_lag_12: caseCount(draft.histories[horizonPicker.value]),
          predicted_cases: prediction.cases,
          clipped_to_zero: prediction.clipped,
        });
    }
    const pending = Boolean(country?.pendingCsv);
    const first = regionalDraft(ids[0])?.predictions?.[horizonPicker.value];
    return {
      known: pending ? 0 : known,
      count: ids.length,
      total: pending || known === 0 ? null : total,
      countsComplete: !pending && ids.length > 0 && known === ids.length,
      inputsComplete: !pending && inputsComplete,
      prediction:
        !pending && inputsComplete && regions.length === ids.length
          ? {
              cases: regions.reduce((sum, row) => sum + row.predicted_cases, 0),
              regions,
              target: first.target,
              forecastMonth: first.forecastMonth,
              weighted: first.weighted,
              clipped: regions.some((row) => row.clipped_to_zero),
            }
          : undefined,
    };
  }

  const reportedCount = (id) =>
    scope === "country"
      ? countryState(id).total
      : caseCount(regionalDraft(id)?.current_human_count);
  const isComplete = (id) =>
    scope === "country" ? countryState(id).inputsComplete : isRegionComplete(regionalDraft(id));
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
      `${state.known} / ${state.count} NUTS3 counts entered${state.countsComplete ? " · complete total" : " · partial total; country color unavailable"}`;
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
      byId("forecast-result-period").textContent = `${selected.name} · ${prediction.target}`;
      byId("forecast-result-note").textContent =
        `${prediction.weighted ? "Weighted XGBoost" : "XGBoost"} · saved public features for ${monthLabel()}.${prediction.regions ? ` Sum of ${prediction.regions.length} regional estimates.` : ""}${prediction.clipped ? (prediction.regions ? " Negative regional estimates displayed as zero before summing." : " Negative estimate displayed as zero.") : ""}`;
      byId("forecast-form-hint").textContent =
        "Prediction calculated for this area and period. Editing its inputs clears the result.";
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
    const period = monthLabel();
    for (const area of areas) {
      const active = area.id === selected?.id;
      const count = reportedCount(area.id);
      const country = scope === "country" ? countryState(area.id) : null;
      const prediction = predictionFor(area.id);
      area.element.classList.toggle("is-selected", active);
      area.element.classList.toggle("is-predicted", Boolean(prediction));
      area.element.dataset.forecastStatus = prediction ? "predicted" : "not-predicted";
      area.element.dataset.caseLevel = MapScale.caseLevel(
        country && !country.countsComplete ? null : count,
        scope === "country" ? MapScale.countryCaseBins : MapScale.caseBins,
      );
      const valueLabel =
        (count == null
          ? "No data"
          : `${count} reported cases${country && !country.countsComplete ? ` · partial total (${country.known}/${country.count} NUTS3)` : ""}`) +
        (prediction
          ? ` · Prediction calculated · ${formatCases.format(prediction.cases)} predicted cases`
          : "");
      area.element.querySelector("title").textContent =
        `${area.name}${period ? ` · ${period}` : ""} · ${valueLabel}`;
      area.element.setAttribute("aria-description", valueLabel);
      area.element.setAttribute("aria-pressed", String(active));
      area.element.setAttribute(
        "tabindex",
        active || (!selected && area === areas[0]) ? "0" : "-1",
      );
    }
    const completed = areas.filter((area) => isComplete(area.id)).length;
    byId("forecast-map-status").textContent = !activeMonth
      ? "Select an observation month to view or add data."
      : selected
        ? `${selected.name} · ${monthLabel()} · ${predictionFor(selected.id) ? "Prediction calculated" : isComplete(selected.id) ? "Case data complete" : "Case data required"}`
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
    renderLegend();
    areas = availableAreas().sort((a, b) => a.name.localeCompare(b.name));
    if (!areas.length) throw new Error("No area boundaries are available.");
    const fragment = document.createDocumentFragment();
    const contextPaths = (metadata.countries ?? []).filter((country) => country.path);
    for (const country of contextPaths) {
      fragment.append(svgElement("path", { d: country.path, class: "forecast-context" }));
    }
    for (const area of areas) {
      const path = svgElement("path", {
        d: area.path,
        class: `forecast-area ${scope === "country" ? "country-area" : "region-area"}`,
        "data-forecast-area": area.id,
        role: "button",
        tabindex: "-1",
        "aria-label": `Select ${area.name}${scope === "region" ? ` (${area.id})` : ""}`,
      });
      const title = svgElement("title", {});
      title.textContent = scope === "country" ? area.name : `${area.name} · ${area.id}`;
      path.append(title);
      area.element = path;
      fragment.append(path);
    }
    for (const country of contextPaths) {
      fragment.append(svgElement("path", { d: country.path, class: "forecast-country-outline" }));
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
    monthPicker.min = months[0];
    monthPicker.max = months.at(-1);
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
    const width = Math.max(FORECAST_MIN_VIEW_WIDTH, Math.min(MAX_VIEW_WIDTH, view.w * factor));
    const ratio = width / view.w;
    view = {
      x: center.x - (center.x - view.x) * ratio,
      y: center.y - (center.y - view.y) * ratio,
      w: width,
      h: view.h * ratio,
    };
    applyView();
  }

  const mapPoint = (event, inverse = map.getScreenCTM().inverse()) =>
    new DOMPoint(event.clientX, event.clientY).matrixTransform(inverse);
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
  map.addEventListener("keydown", (event) => {
    const id = event.target.closest("[data-forecast-area]")?.dataset.forecastArea;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (areas.length) selectArea(id ?? selected?.id ?? areas[0].id);
    } else if (
      ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key) &&
      areas.length
    ) {
      event.preventDefault();
      const direction = ["ArrowLeft", "ArrowUp"].includes(event.key) ? -1 : 1;
      const index = areas.findIndex((area) => area.id === id);
      const next =
        index < 0
          ? direction > 0
            ? 0
            : areas.length - 1
          : (index + direction + areas.length) % areas.length;
      areas[next].element.focus();
    }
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
  monthPicker.addEventListener("change", () => {
    activeMonth =
      monthPicker.validity.valid && ForecastPeriods.from(monthPicker.value, 1)
        ? monthPicker.value
        : "";
    selectArea(selected?.id);
  });
  for (const radio of document.querySelectorAll('[name="forecast-scope"]')) {
    radio.addEventListener("change", () => {
      scope = radio.value;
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
    if (!countryMode && !isComplete(selected.id)) return;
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
      if (countryMode) payload.csv = file ? await file.text() : countryCsvFromDrafts(selected.id);
      if (version !== requestVersion) return;
      const response = await fetch(countryMode ? "/api/predict-country" : "/api/predict-forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify(payload),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Prediction failed. Please try again.");
      if (!Number.isFinite(result.predicted_cases) || result.predicted_cases < 0)
        throw new Error("The server returned an invalid case prediction.");
      if (version !== requestVersion) return;
      drafts.get(key).predictions[horizon] = {
        cases: result.predicted_cases,
        target: periods.target,
        weighted: result.weighted,
        clipped: result.clipped_to_zero,
        regions: result.regions,
        forecastMonth: result.forecast_month,
      };
      if (countryMode) {
        const draft = drafts.get(key);
        draft.pendingCsv = false;
        // Make each uploaded regional forecast available in the NUTS3 map/editor.
        for (const row of result.regions) {
          drafts.set(`region:${activeMonth}:${row.nuts_id}`, {
            current_human_count: String(row.current_human_count),
            histories: { [horizon]: String(row.human_count_lag_12) },
            predictions: {
              [horizon]: {
                cases: row.predicted_cases,
                target: periods.target,
                weighted: result.weighted,
                clipped: row.clipped_to_zero,
                forecastMonth: result.forecast_month,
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

  function csvDocument(rows) {
    const quote = (value) => `"${String(value).replaceAll('"', '""')}"`;
    return "\ufeff" + rows.map((row) => row.map(quote).join(",")).join("\r\n");
  }

  function countryCsvFromDrafts(country) {
    const periods = ForecastPeriods.from(activeMonth, horizonPicker.value);
    const rows = [
      [
        "country_code",
        "nuts_id",
        "nuts_name",
        "observation_month",
        "forecast_month",
        "history_month",
        "current_human_count",
        "human_count_lag_12",
      ],
    ];
    for (const id of options.country_regions[country]) {
      const draft = regionalDraft(id);
      rows.push([
        country,
        id,
        regionNames.get(id) || id,
        activeMonth,
        periods.targetMonth,
        periods.historyMonth,
        caseCount(draft.current_human_count),
        caseCount(draft.histories[horizonPicker.value]),
      ]);
    }
    return csvDocument(rows);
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
      if (!response.ok) {
        const result = await response.json();
        throw new Error(result.error || "The CSV template could not be prepared.");
      }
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
    const legend = byId("forecast-map-key");
    legend
      .querySelectorAll(".forecast-legend-caption, .forecast-legend-bin, .forecast-scale-note")
      .forEach((element) => element.remove());
    const caption = document.createElement("span");
    caption.className = "forecast-legend-caption";
    caption.textContent =
      scope === "country" ? "Reported cases · country scale (×10)" : "Reported cases · NUTS3 scale";
    legend.append(caption);
    for (const [level, label] of scope === "country"
      ? MapScale.countryCaseBins
      : MapScale.caseBins) {
      const bin = document.createElement("span");
      bin.className = "forecast-legend-bin";
      bin.dataset.caseLevel = level;
      const swatch = document.createElement("i");
      swatch.setAttribute("aria-hidden", "true");
      bin.append(swatch, label);
      legend.append(bin);
    }
    if (scope === "country") {
      const note = document.createElement("small");
      note.className = "forecast-scale-note";
      note.textContent =
        "Country cutoffs are 10× the NUTS3 cutoffs. Colors require all regional counts; partial totals are shown in details. This is a case-count scale.";
      legend.append(note);
    }
  }
  renderLegend();
})();
