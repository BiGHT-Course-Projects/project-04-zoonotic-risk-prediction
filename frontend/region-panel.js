import { $, escapeHTML } from "./ui.js";

export function createRegionPanel({ state, mapState, metricValue, periodLabel, partitionLabel }) {
  const formatNumber = new Intl.NumberFormat("en-GB");
  const formatPopulation = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
  const formatRate = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 4 });
  const isPrediction = () => state.mode === "prediction";
  function renderPopulation(region, count) {
    const population = region.output?.population_total;
    const hasPopulation = Number.isFinite(population) && population >= 0;
    const hasRate = hasPopulation && population > 0 && Number.isFinite(count) && count >= 0;
    const rate = hasRate ? (count / population) * 100000 : null;
    const rateLabel = isPrediction() ? "Predicted" : "Reported";
    return `<section class="region-population" aria-label="Cases relative to population">
      <span>${rateLabel} cases per 100,000 residents</span>
      <strong class="population-rate">${Number.isFinite(rate) ? formatRate.format(rate) : "Not available"}</strong>
      <details class="population-info">
        <summary aria-label="About the population comparison" title="About the population comparison">
          <span aria-hidden="true">i</span>
        </summary>
        <div class="population-explanation">
          <p>Estimated population: <strong class="population-total">${hasPopulation ? formatPopulation.format(population) : "Not available"}</strong>.</p>
          <p>Population sums the under-15, 15–64 and 65+ age groups.
            Rate = cases ÷ population × 100,000.</p>
          <p>High or low depends on the region's usual rate for the same month.
            This tool has no validated high/low cutoff.</p>
        </div>
      </details>
    </section>`;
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
    const quantileLabel = interval?.weighted ? "weighted" : "unweighted";
    if (available) detail = `5th–95th percentiles · separate ${quantileLabel} quantile model.`;
    if (available && state.weighted)
      detail += " These are not bounds around the weighted estimate.";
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
    const pointLabel = state.weighted ? "a weighted XGBoost point model" : "an XGBoost point model";
    const quantileLabel = state.predictionInterval?.weighted
      ? "a weighted quantile model"
      : "an unweighted quantile model";
    const modelDescription = `${pointLabel} and ${quantileLabel}`;
    const weightsDiffer = Boolean(state.weighted) !== Boolean(state.predictionInterval?.weighted);
    return `<section class="region-interval" aria-label="Prediction interval">
    <span>${heading}</span>
    <strong>${range}</strong>
    <small class="interval-source">Separate quantile model</small>
    <details class="interval-info">
      <summary aria-label="About the prediction interval" title="About the prediction interval">
        <span aria-hidden="true">i</span>
      </summary>
      <div class="interval-explanation">
        <p><b>What does the range mean?</b> The lower and upper bounds are the quantile model's estimated 5th
        and 95th percentiles for the case count in this region and month. Together they form a nominal 90%
        prediction interval.</p>
        <p><b>How should it be interpreted?</b> For a well-calibrated model, about 90% of observed counts
        would fall inside their intervals across comparable forecasts. An individual count can fall outside.
        The 90% label is a target coverage level, not a guarantee.</p>
        <p><b>Is this a confidence interval?</b> A prediction interval describes uncertainty in a case count.
        A confidence interval for the mean describes uncertainty in an estimated average; these are different
        quantities.</p>
        <p><b>Current limitation.</b> The case estimate above and this range come from separate models:
          ${modelDescription}. Their region, dates and dataset split match, but their training objectives
          differ${weightsDiffer ? " and their training weights differ" : ""}.
          This range is not validated uncertainty for the point estimate above, which may lie outside it.
        </p>
        <p><b>Display rules.</b> Negative bounds are displayed as zero. Missing, non-finite, mismatched or
        crossed bounds are shown as unavailable; they are never reordered to manufacture an interval.</p>
        <p class="interval-current-status">${detail}</p>
      </div>
    </details>
  </section>`;
  }

  function renderTooltipInterval(output) {
    if (!isPrediction()) return "";
    const { heading, range, detail } = predictionIntervalDetails(output);
    return `<div class="tooltip-interval">
      <span>${heading}</span><strong>${range}</strong><small>${detail}</small>
    </div>`;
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
  function renderShapFeature(row, maximum, global) {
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
    const directionDescription = global
      ? "This view averages absolute contributions across test predictions, so its values have no direction."
      : "Positive values add to the model's baseline; negative values subtract from it. " +
        "The five strongest contributions are shown, so a region may have only positive or only negative values " +
        "in its top five.";
    const scopeCaption = global
      ? "Mean absolute SHAP across test predictions"
      : "Signed SHAP · ranked by absolute magnitude";
    const modelCaption = state.weighted ? "weighted XGBoost" : "XGBoost";
    return `<section class="region-shap" aria-labelledby="region-shap-title">
    <h3 id="region-shap-title">Top 5 SHAP features</h3>
    <label class="shap-scope-label" for="shap-scope">Explain</label>
    <select id="shap-scope">
      <option value="local"${!global ? " selected" : ""}>This prediction</option>
      <option value="test"${global ? " selected" : ""}>Overall test set</option>
    </select>
    <p class="shap-caption">${scopeCaption} · ${modelCaption}</p>
    ${
      !global && top.length
        ? `<div class="shap-direction-key">
            <span class="shap-positive">+ Raises estimate</span>
            <span class="shap-negative">− Lowers estimate</span>
          </div>`
        : ""
    }
    ${
      top.length
        ? `<ol class="shap-list">${top.map((row) => renderShapFeature(row, maximum, global)).join("")}</ol>`
        : `<p class="shap-empty">
            No matching saved SHAP values are available for ${global ? "the test set" : "this prediction"}.
          </p>`
    }
    <small>
      SHAP (Shapley Additive Explanations) estimates how much each feature contributes to the model's predictions.
      ${directionDescription} Bar lengths are relative to the largest magnitude in this chart.
      These values explain model behavior; they do not establish cause and effect.<br><br>
      The model can be wrong and may miss important factors. Response measures should consider broader evidence,
      local conditions and expert judgment, and should not target only the five features shown here.
    </small>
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
    const rankedRegions = mapState.regions.filter((item) => metricValue(item) != null);
    const selectedValue = metricValue(region);
    const rank =
      selectedValue == null
        ? null
        : 1 + rankedRegions.filter((item) => metricValue(item) > selectedValue).length;
    const rankCaption = prediction ? "Highest expected cases" : "Highest reported cases";
    const ranking =
      rank == null
        ? '<div class="region-rank missing"><span>Unranked · No data</span></div>'
        : `<div class="region-rank ${region.level}" data-case-level="${region.level}">
          <strong>${formatNumber.format(rank)} <span>/ ${formatNumber.format(rankedRegions.length)}</span></strong>
          <small>${rankCaption} · ${periodLabel()}</small>
        </div>`;
    const count = prediction ? (region.output?.predicted_cases ?? null) : region.observed;
    const caseCount = count == null ? "No data" : formatNumber.format(count);
    const modelCaption = state.weighted ? "Weighted XGBoost" : "XGBoost";
    const partition = escapeHTML(region.output?.partition || "prediction");
    const origin = region.output?.origin_month
      ? periodLabel({ year: region.output.origin_year, month: region.output.origin_month })
      : null;
    let countCaption;
    if (prediction) {
      countCaption =
        count == null
          ? "No predicted count for this region and period"
          : partition === "forecast" && origin
            ? `${modelCaption} · forecast from ${origin}`
            : `${modelCaption} · ${partition} partition`;
    } else if (region.observed == null) {
      countCaption = "No reported count for this region and period";
    } else {
      countCaption =
        state.month == null ? "Observed target · annual count" : "Observed target · monthly count";
    }
    $("#region-panel-content").innerHTML = `
    <h2 id="region-panel-title">${escapeHTML(region.name)}</h2>
    <p class="region-panel-meta">
      ${escapeHTML(region.id)} · ${escapeHTML(region.countryName)} · ${periodLabel()} ·
      ${escapeHTML(partitionLabel(region.output?.partition))}
    </p>
    ${ranking}
    <div class="region-case-count">
      <span>${prediction ? "Predicted human cases" : "Reported human cases"}</span>
      <strong>${caseCount}</strong><small>${countCaption}</small>
      ${renderPopulation(region, count)}
      ${prediction ? renderPredictionInterval(region.output) : ""}
    </div>
    ${prediction ? renderShap(region.output) : ""}
`;
  }

  return { renderRegionPanel, renderTooltipInterval };
}
