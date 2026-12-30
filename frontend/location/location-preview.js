import { renderPredictionInterval, renderPredictionShap } from "../shared/ui.js";
import { readApiJSON } from "../shared/data.js?v=mobile-05";
import { ForecastPeriods } from "../forecast/forecast-periods.js";
import { MapScale } from "../map/map-scale.js";
// Predict with the saved model through the local Python endpoint.
(() => {
  const form = document.querySelector("#location-form");
  const result = document.querySelector(".preview-result");
  const byId = (id) => document.getElementById(id);
  const submit = form.querySelector('button[type="submit"]');
  let requestVersion = 0;
  let pendingRequest = null;

  const yearInput = byId("location-year");
  const monthSelect = byId("location-month-select");
  function observationMonth() {
    const year = Number(yearInput.value);
    return Number.isInteger(year) && year >= 1 && year <= 9998 && monthSelect.value
      ? `${String(year).padStart(4, "0")}-${monthSelect.value}`
      : "";
  }
  function clearCaseHistory() {
    form.elements.current_human_count.value = "";
    form.elements.human_count_lag_12.value = "";
  }
  yearInput.addEventListener("input", clearCaseHistory);
  monthSelect.addEventListener("change", clearCaseHistory);

  // The Python endpoint converts friendly units to the saved model's units.
  const caseHistory = [
    {
      name: "current_human_count",
      label: "Cases in observation month",
      placeholder: "e.g. 12",
      min: 0,
      step: 1,
    },
    {
      name: "human_count_lag_12",
      label: "Cases in forecast month last year",
      placeholder: "e.g. 8",
      min: 0,
      step: 1,
    },
  ];
  const climate = [
    {
      name: "t2m",
      label: "Air temperature",
      unit: "°C",
      placeholder: "e.g. 25",
      min: -90,
      max: 65,
    },
    { name: "d2m", label: "Dew point", unit: "°C", placeholder: "e.g. 18", min: -100, max: 65 },
    { name: "tp", label: "Daily rainfall", unit: "mm/day", placeholder: "e.g. 3.5", min: 0 },
    { name: "si10", label: "Wind speed at 10 m", unit: "m/s", placeholder: "e.g. 2.5", min: 0 },
  ];
  const environment = [
    {
      name: "swvl1",
      label: "Soil moisture · 0–7 cm",
      unit: "m³/m³",
      placeholder: "e.g. 0.25",
      min: 0,
      max: 1,
    },
    {
      name: "swvl2",
      label: "Soil moisture · 7–28 cm",
      unit: "m³/m³",
      placeholder: "e.g. 0.30",
      min: 0,
      max: 1,
    },
    { name: "e", label: "Daily evaporation", unit: "mm/day · signed", placeholder: "e.g. −2.5" },
    { name: "ro", label: "Daily runoff", unit: "mm/day", placeholder: "e.g. 0.5", min: 0 },
    { name: "tcc", label: "Cloud cover", unit: "%", placeholder: "e.g. 40", min: 0, max: 100 },
    { name: "sp", label: "Surface pressure", unit: "hPa", placeholder: "e.g. 1013", min: 0 },
  ];
  const population = [
    {
      name: "population_density",
      label: "Population density",
      unit: "people/km²",
      placeholder: "e.g. 250",
      min: 0,
    },
    {
      name: "gdp_per_capita",
      label: "GDP per person",
      unit: "EUR/person",
      placeholder: "e.g. 2500",
      min: 0,
    },
    {
      name: "population_less_15y",
      label: "Population under 15",
      unit: "people",
      placeholder: "e.g. 45000",
      min: 0,
      step: 1,
    },
    {
      name: "population_15_64y",
      label: "Population aged 15–64",
      unit: "people",
      placeholder: "e.g. 120000",
      min: 0,
      step: 1,
    },
    {
      name: "population_over_65y",
      label: "Population aged 65+",
      unit: "people",
      placeholder: "e.g. 15000",
      min: 0,
      step: 1,
    },
    {
      name: "urban_rural_classification",
      label: "Area type",
      options: [
        ["1", "Predominantly urban"],
        ["2", "Intermediate"],
        ["3", "Predominantly rural"],
      ],
    },
  ];
  const animals = [
    ["corvus_cornix", "Hooded crow", "Corvus cornix"],
    ["pica_pica", "Common magpie", "Pica pica"],
    ["turdus_merula", "Common blackbird", "Turdus merula"],
    ["culex_pipiens", "Culex pipiens", "Mosquito"],
    ["culex_modestus", "Culex modestus", "Mosquito"],
  ];

  function fieldElement(field) {
    const label = document.createElement("label");
    label.className = "feature-field";
    label.htmlFor = `feature-${field.name}`;
    const title = document.createElement("span");
    title.className = "feature-label";
    title.textContent = field.label;
    if (field.unit) {
      const unit = document.createElement("small");
      unit.textContent = field.unit;
      title.append(unit);
    }
    const input = document.createElement(field.options ? "select" : "input");
    input.id = label.htmlFor;
    input.name = field.name;
    input.dataset.feature = field.name;
    input.required = true;
    if (field.options) {
      const placeholder = new Option(field.placeholder ?? "Select an option", "", true, true);
      placeholder.disabled = true;
      input.add(placeholder);
      for (const [value, text] of field.options) {
        input.add(new Option(text, value));
      }
    } else {
      input.type = "number";
      input.step = field.step ?? "any";
      input.placeholder = field.placeholder;
      if (field.min != null) input.min = field.min;
      if (field.max != null) input.max = field.max;
    }
    label.append(title, input);
    return label;
  }

  for (const [id, fields] of [
    ["case-history-fields", caseHistory],
    ["climate-fields", [...climate, ...environment]],
    ["population-fields", population],
  ]) {
    byId(id).append(...fields.map(fieldElement));
  }
  byId("feature-human_count_lag_12").setAttribute("aria-describedby", "location-history-period");

  function updateAnimalCount(name) {
    const observed = form.elements[`${name}_observed_present_lag1`].value;
    const count = form.elements[`${name}_observation_record_count_lag1`];
    count.readOnly = observed !== "1";
    count.min = observed === "0" ? "0" : "1";
    if (observed === "0") count.value = "0";
    else if (observed === "" || count.value === "0") count.value = "";
    count.title =
      observed === "0"
        ? "Automatically set to 0 when not observed."
        : observed === "1"
          ? "Enter at least one observation record."
          : "Select an observation status first.";
  }

  for (const [name, label, subtitle] of animals) {
    const row = document.createElement("div");
    row.className = "animal-row";
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", `${label} observations`);
    const heading = document.createElement("div");
    heading.className = "animal-name";
    const title = document.createElement("strong");
    title.textContent = label;
    const hint = document.createElement("small");
    hint.textContent = subtitle;
    heading.append(title, hint);
    row.append(
      heading,
      fieldElement({
        name: `${name}_observed_present_lag1`,
        label: "Observed?",
        options: [
          ["1", "Observed"],
          ["0", "Not observed"],
        ],
      }),
      fieldElement({
        name: `${name}_observation_record_count_lag1`,
        label: "Observation records",
        placeholder: "e.g. 5",
        min: 1,
        step: 1,
      }),
    );
    byId("animal-fields").append(row);
    form.elements[`${name}_observed_present_lag1`].addEventListener("change", () =>
      updateAnimalCount(name),
    );
    updateAnimalCount(name);
  }

  function updateContext() {
    byId("preview-location").textContent =
      [form.elements.region.value.trim(), form.elements.country.value.trim()]
        .filter(Boolean)
        .join(", ") || "Your location";
    const horizon = Number(form.elements.horizon.value);
    let period = `${horizon} ${horizon === 1 ? "month" : "months"} ahead`;
    const periods = ForecastPeriods.from(observationMonth(), horizon);
    if (periods) period = `${periods.target} · ${period}`;
    byId("location-history-period").textContent = periods
      ? `Observation cases: ${periods.origin}. Historical cases: ${periods.history}, one year before the forecast month.`
      : "Enter the observation month’s case count and the forecast month’s count one year earlier.";
    byId("preview-period").textContent = period;
  }

  function clearPreview() {
    requestVersion++;
    pendingRequest?.abort();
    pendingRequest = null;
    submit.disabled = false;
    submit.setAttribute("aria-busy", "false");
    result.classList.remove("has-preview");
    byId("preview-shap").hidden = true;
    byId("preview-interval").hidden = true;
    byId("preview-cases").textContent = "—";
    delete byId("preview-cases").dataset.caseLevel;
    byId("preview-cases-note").textContent = "Your model estimate will appear here.";
    byId("preview-status").textContent =
      "Complete every field, then predict cases for the selected period.";
    updateContext();
  }

  form.addEventListener("input", clearPreview);
  form.addEventListener("change", clearPreview);
  form.elements.horizon.addEventListener("change", () => {
    form.elements.human_count_lag_12.value = "";
  });
  // Read values after the browser has applied the native form reset.
  form.addEventListener("reset", () =>
    setTimeout(() => {
      for (const [name] of animals) updateAnimalCount(name);
      clearPreview();
    }, 0),
  );
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearPreview();
    const version = requestVersion;
    const controller = new AbortController();
    pendingRequest = controller;
    const timeout = setTimeout(() => controller.abort(), 30000);
    submit.disabled = true;
    submit.setAttribute("aria-busy", "true");
    byId("preview-status").textContent = "Calculating your prediction…";
    const features = Object.fromEntries(
      [...form.querySelectorAll("[data-feature]")].map((input) => [
        input.name,
        Number(input.value),
      ]),
    );
    try {
      const response = await fetch("/api/predict-location", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          observation_month: observationMonth(),
          horizon: Number(form.elements.horizon.value),
          features,
        }),
        signal: controller.signal,
      });
      const data = await readApiJSON(response, "The prediction could not be calculated.");
      if (version !== requestVersion) return;
      if (!Number.isFinite(data.predicted_cases))
        throw new Error("The server returned an invalid prediction.");
      result.classList.add("has-preview");
      byId("preview-cases").textContent = new Intl.NumberFormat("en-GB", {
        maximumFractionDigits: 3,
      }).format(data.predicted_cases);
      byId("preview-cases").dataset.caseLevel = MapScale.caseLevel(data.predicted_cases);
      byId("preview-cases-note").textContent =
        `${data.weighted ? "Weighted XGBoost" : "XGBoost"} · saved model${data.clipped_to_zero ? " · negative estimate shown as zero" : ""}`;
      renderPredictionInterval(byId("preview-interval"), data.prediction_interval);
      renderPredictionShap(byId("preview-shap"), data.shap_top5);
      byId("preview-status").textContent =
        `Prediction calculated: ${byId("preview-cases").textContent} cases.`;
      if (window.matchMedia("(max-width: 850px)").matches) {
        result.scrollIntoView({
          behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
            ? "instant"
            : "smooth",
          block: "start",
        });
      }
    } catch (error) {
      if (version !== requestVersion) return;
      byId("preview-status").textContent =
        error.name === "AbortError"
          ? "The prediction timed out. Please try again."
          : error.message === "Failed to fetch"
            ? "Cannot reach the prediction server. Start scripts/serve_ui.py and try again."
            : error.message;
    } finally {
      clearTimeout(timeout);
      if (version === requestVersion) {
        pendingRequest = null;
        submit.disabled = false;
        submit.setAttribute("aria-busy", "false");
      }
    }
  });
  clearPreview();
})();
