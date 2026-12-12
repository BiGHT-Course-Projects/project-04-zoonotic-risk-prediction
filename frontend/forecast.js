"use strict";

// Case entries are tab-local drafts. This prototype never submits surveillance
// data or runs inference; the monthly public-data feed is a future integration.
(() => {
  const byId = (id) => document.getElementById(id);
  const map = byId("forecast-map");
  const picker = byId("forecast-area-select");
  const monthPicker = byId("forecast-month");
  const horizonPicker = byId("forecast-horizon");
  const form = byId("forecast-form");
  const initialView = { x: -150, y: -790, w: 610, h: 390 };
  const drafts = new Map();
  const selections = { country: "", region: "" };
  let metadata;
  let loading = false;
  let scope = "country";
  let activeMonth = "";
  let areas = [];
  let selected;
  let view = { ...initialView };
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
  const reportedCount = (draft) => caseCount(draft?.current_human_count);
  const isComplete = (draft) =>
    reportedCount(draft) != null && caseCount(draft?.histories?.[horizonPicker.value]) != null;
  const predictionFor = (id) => drafts.get(draftKey(id))?.predictions?.[horizonPicker.value];

  function updateHistoryPeriod() {
    const periods = ForecastPeriods.from(activeMonth, horizonPicker.value);
    byId("forecast-history-period").textContent = periods
      ? `Comparison month: ${periods.history}, one year before ${periods.target}.`
      : "Use the forecast month’s count one year earlier.";
  }

  function renderResult() {
    const prediction = selected && activeMonth ? predictionFor(selected.id) : undefined;
    byId("forecast-result").hidden = !prediction;
    byId("forecast-form-hint").textContent = !activeMonth
      ? "Select an observation month above to enter data."
      : selected
        ? `Changes apply only to ${selected.name} for ${monthLabel()}. Use completed monthly totals.`
        : "Select an area, then complete all case-data fields for this month.";
    if (prediction) {
      byId("forecast-result-cases").textContent = prediction.cases;
      byId("forecast-result-period").textContent = `${selected.name} · ${prediction.target}`;
      byId("forecast-form-hint").textContent =
        "Forecast preview saved for this area and period. Editing its inputs clears the preview.";
    }
  }

  function updateAreaStyles() {
    const period = monthLabel();
    for (const area of areas) {
      const active = area.id === selected?.id;
      const count = reportedCount(drafts.get(draftKey(area.id)));
      const prediction = predictionFor(area.id);
      area.element.classList.toggle("is-selected", active);
      area.element.classList.toggle("is-predicted", Boolean(prediction));
      area.element.dataset.forecastStatus = prediction ? "predicted" : "not-predicted";
      area.element.dataset.caseLevel = MapScale.caseLevel(count);
      const valueLabel =
        (count == null ? "No data" : `${count} reported cases`) +
        (prediction
          ? ` · Forecast preview saved · ${prediction.cases} predicted cases (demo)`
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
    const completed = areas.filter((area) => isComplete(drafts.get(draftKey(area.id)))).length;
    byId("forecast-map-status").textContent = !activeMonth
      ? "Select an observation month to view or add data."
      : selected
        ? `${selected.name} · ${monthLabel()} · ${predictionFor(selected.id) ? "Forecast preview saved" : isComplete(drafts.get(draftKey(selected.id))) ? "Case data complete" : "Case data required"}`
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
    selected = areas.find((area) => area.id === id);
    selections[scope] = selected?.id ?? "";
    picker.value = selected?.id ?? "";
    byId("forecast-fields").disabled = !selected || !activeMonth;
    byId("forecast-area-title").textContent = selected?.name ?? `Select a ${areaType()}`;
    byId("forecast-area-description").textContent = selected
      ? scope === "country"
        ? "Whole-country case totals"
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

  async function loadMap() {
    if (metadata || loading) return;
    loading = true;
    byId("forecast-map-message").hidden = false;
    byId("forecast-map-message-text").textContent = "Loading available areas…";
    byId("forecast-map-retry").hidden = true;
    try {
      const [names, boundaries, countries] = await Promise.all([
        loadMapMetadata(),
        loadMapBoundaries(),
        loadCountryBoundaries(),
      ]);
      const regionNames = new Map(names.regions.map((region) => [region.id, region]));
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
        const name = regionNames.get(id);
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
    const width = Math.max(35, Math.min(1500, view.w * factor));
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
    if (Math.hypot(event.clientX - pointer.clientX, event.clientY - pointer.clientY) > 4)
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
      zoom(event.deltaY > 0 ? 1.13 : 0.885, mapPoint(event));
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

  byId("forecast-map-zoom-in").addEventListener("click", () => zoom(0.75));
  byId("forecast-map-zoom-out").addEventListener("click", () => zoom(1.33));
  byId("forecast-map-reset").addEventListener("click", () => {
    view = { ...initialView };
    applyView();
  });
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
  horizonPicker.addEventListener("change", () => selectArea(selected?.id));
  form.addEventListener("reset", (event) => {
    event.preventDefault();
    if (selected && activeMonth) drafts.delete(draftKey(selected.id));
    setFormValues();
    updateAreaStyles();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!selected || !activeMonth) return;
    saveDraft();
    const periods = ForecastPeriods.from(activeMonth, horizonPicker.value);
    // Placeholder output only; cache each area's result independently by period.
    drafts.get(draftKey(selected.id)).predictions[horizonPicker.value] = {
      cases: 12,
      target: periods.target,
    };
    renderResult();
    updateAreaStyles();
  });

  const legend = byId("forecast-map-key");
  const caption = document.createElement("span");
  caption.className = "forecast-legend-caption";
  caption.textContent = "Reported cases";
  legend.append(caption);
  for (const [level, label] of MapScale.caseBins) {
    const bin = document.createElement("span");
    bin.className = "forecast-legend-bin";
    bin.dataset.caseLevel = level;
    const swatch = document.createElement("i");
    swatch.setAttribute("aria-hidden", "true");
    bin.append(swatch, label);
    legend.append(bin);
  }
})();
