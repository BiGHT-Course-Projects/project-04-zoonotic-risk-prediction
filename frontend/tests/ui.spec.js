const { test, expect, species, completeLocation } = require("./fixtures");
const modelFeatures = require("./model-features.json");

test("Europe map shows XGBoost directly and switches monthly predictions", async ({ page }) => {
  const periods = [
    ...[10, 11, 12].map((month) => ({
      year: 2025,
      month,
      partition: "validation",
      has_target: true,
      has_prediction: true,
    })),
    ...[10, 11].map((month) => ({
      year: 2026,
      month,
      partition: "test",
      has_target: true,
      has_prediction: true,
    })),
  ];
  await page.route("**/api/run?*", (route) => {
    const query = new URL(route.request().url()).searchParams;
    const year = Number(query.get("year") || 2026);
    const month = Number(query.get("month") || 11);
    return route.fulfill({
      json: {
        model: "XGBoost",
        weighted: true,
        shap_summary: {
          partition: "test",
          features: [
            { feature: "current_human_count", absolute_value: 0.21 },
            { feature: "t2m", absolute_value: 0.18 },
            { feature: "tcc", absolute_value: 0.14 },
            { feature: "population_over_65y", absolute_value: 0.06 },
            { feature: "e", absolute_value: 0.05 },
          ],
        },
        prediction_interval: { level: 0.9, weighted: false, source_run: "quantile-test" },
        periods,
        period: { year, month },
        rows: [
          {
            nuts_id: "ITI44",
            year,
            month,
            target: month === 11 ? 7 : 3,
            predicted_cases: month === 11 ? 8 : month === 12 ? 0.5 : 2,
            population_total: month === 11 ? 100000 : month === 10 ? 50000 : 0,
            prediction_lower: month === 11 ? 1 : 0,
            prediction_upper: month === 11 ? 12 : month === 12 ? 2 : 4,
            interval_status: "available",
            partition: "test",
            shap_status: month === 12 ? "missing" : "available",
            shap_top5:
              month === 12
                ? []
                : [
                    { feature: "human_count_lag_12", value: 6, absolute_value: 6 },
                    { feature: "e", value: -2.1, absolute_value: 2.1 },
                    {
                      feature: "t2m",
                      value: month === 11 ? 3.25 : -0.00002,
                      absolute_value: month === 11 ? 3.25 : 0.00002,
                    },
                    { feature: "current_human_count", value: -1.5, absolute_value: 1.5 },
                    { feature: "tcc", value: 0.5, absolute_value: 0.5 },
                  ],
          },
          {
            nuts_id: "FR101",
            year,
            month,
            target: 0,
            predicted_cases: 0,
            prediction_lower: 0,
            prediction_upper: 10,
            interval_status: "available",
            partition: "test",
          },
        ],
      },
    });
  });
  await page.reload();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await expect(page.locator("#run-select")).toHaveCount(0);
  await expect(page.locator("#model-label")).toHaveText("XGBoost");
  await expect(page.locator("#year-select")).toHaveValue("2026");
  await expect(page.locator("#month-select")).toHaveValue("11");
  await expect(page.locator("#map-legend .legend-filter")).toHaveText([
    "0",
    "1–4",
    "5–9",
    "10+",
    "No data",
  ]);
  await expect(page.locator(".region-case-count > strong")).toHaveText("8");
  await expect(page.locator(".population-total")).toHaveText("100,000");
  await expect(page.locator(".population-total")).toBeHidden();
  await expect(page.locator(".population-rate")).toHaveText("8");
  await expect(page.locator(".region-population")).toContainText("Predicted cases per 100,000");
  const populationInfo = page.getByLabel("About the population comparison", { exact: true });
  const populationExplanation = page.locator(".population-explanation");
  await expect(populationExplanation).toBeHidden();
  await populationInfo.click();
  await expect(populationExplanation).toBeVisible();
  await expect(page.locator(".population-total")).toBeVisible();
  await expect(populationExplanation).toContainText("Estimated population: 100,000");
  await expect(populationExplanation).toContainText("under-15, 15–64 and 65+");
  await expect(populationExplanation).toContainText("Rate = cases ÷ population × 100,000.");
  await expect(populationExplanation).toContainText("usual rate for the same month");
  await expect(populationExplanation).toContainText("no validated high/low cutoff");
  await populationInfo.press("Enter");
  await expect(populationExplanation).toBeHidden();
  await expect(page.locator(".region-case-count > small")).toContainText("Weighted XGBoost");
  await expect(page.locator(".shap-list li")).toHaveCount(5);
  await expect(page.locator(".shap-row > span")).toHaveText([
    "Cases in forecast month last year",
    "Temperature",
    "Evaporation",
    "Current human cases",
    "Cloud cover",
  ]);
  await expect(page.locator(".shap-row strong")).toHaveText([
    "+6",
    "+3.25",
    "-2.1",
    "-1.5",
    "+0.5",
  ]);
  await expect(page.locator(".shap-list .shap-negative")).toHaveCount(2);
  await expect(page.locator(".shap-direction-key")).toContainText("Lowers estimate");
  await expect(page.locator(".shap-list .shap-negative .shap-track > span").first()).toHaveCSS(
    "background-color",
    "rgb(233, 170, 136)",
  );
  await page.locator("#shap-scope").selectOption("test");
  await expect(page.locator(".shap-row > span")).toHaveText([
    "Current human cases",
    "Temperature",
    "Cloud cover",
    "Population over 65",
    "Evaporation",
  ]);
  await expect(page.locator(".shap-caption")).toContainText("Mean absolute SHAP");
  await expect(page.locator(".shap-direction-key")).toHaveCount(0);
  await page.locator("#shap-scope").selectOption("local");
  await expect(page.locator(".region-interval > span")).toHaveText("90% prediction interval");
  await expect(page.locator(".region-interval strong")).toHaveText("1–12 cases");
  await expect(page.locator(".region-case-count > .region-interval")).toHaveCount(1);
  await expect(page.locator("#region-panel-content > .region-interval")).toHaveCount(0);
  const intervalInfo = page.getByLabel("About the prediction interval", { exact: true });
  const explanation = page.locator(".interval-explanation");
  await expect(explanation).toBeHidden();
  await intervalInfo.click();
  await expect(explanation).toBeVisible();
  await expect(explanation).toContainText("nominal 90% prediction interval");
  await expect(explanation).toContainText("not validated uncertainty for the point estimate above");
  await expect(explanation).toContainText(
    "weighted XGBoost point model and an unweighted quantile model",
  );
  await intervalInfo.focus();
  await page.keyboard.press("Enter");
  await expect(explanation).toBeHidden();
  await page.keyboard.press("Space");
  await expect(explanation).toBeVisible();
  await intervalInfo.click();
  await expect(explanation).toBeHidden();
  const hoverRegion = async (id = "ITI44") => {
    const viewport = await page.locator(".raw-map-viewport").boundingBox();
    await page.locator(`[data-raw-region="${id}"]`).dispatchEvent("pointermove", {
      clientX: viewport.x + viewport.width - 2,
      clientY: viewport.y + viewport.height - 2,
    });
  };
  await hoverRegion();
  await expect(page.locator(".tooltip-interval > span")).toHaveText("90% prediction interval");
  await expect(page.locator(".tooltip-interval strong")).toHaveText("1–12 cases");
  await expect(page.locator(".tooltip-interval small")).toContainText(
    "These are not bounds around the weighted estimate",
  );
  const tooltip = await page.locator("#raw-map-tooltip").boundingBox();
  const viewport = await page.locator(".raw-map-viewport").boundingBox();
  expect(tooltip.x).toBeGreaterThanOrEqual(viewport.x);
  expect(tooltip.y).toBeGreaterThanOrEqual(viewport.y);
  expect(tooltip.x + tooltip.width).toBeLessThanOrEqual(viewport.x + viewport.width);
  expect(tooltip.y + tooltip.height).toBeLessThanOrEqual(viewport.y + viewport.height);
  await hoverRegion("FR101");
  await expect(page.locator(".tooltip-interval strong")).toHaveText("0–10 cases");
  await page.locator("#month-select").selectOption("10");
  await expect(page.locator(".region-case-count > strong")).toHaveText("2");
  await expect(page.locator(".population-total")).toHaveText("50,000");
  await expect(page.locator(".population-rate")).toHaveText("4");
  await expect(page.locator(".region-interval strong")).toHaveText("0–4 cases");
  await expect(page.locator(".shap-row strong").last()).toHaveText("-2.00e-5");
  await hoverRegion();
  await expect(page.locator(".tooltip-interval strong")).toHaveText("0–4 cases");
  await expect(page.locator(".region-panel-meta")).toContainText("October 2026");
  await page.locator("#mode-chip").click();
  await expect(page.locator(".region-case-count > strong")).toHaveText("3");
  await expect(page.locator(".population-rate")).toHaveText("6");
  await expect(page.locator(".region-population")).toContainText("Reported cases per 100,000");
  await expect(page.locator(".region-interval")).toHaveCount(0);
  await expect(page.locator(".region-shap")).toHaveCount(0);
  await hoverRegion();
  await expect(page.locator("#raw-map-tooltip")).toBeVisible();
  await expect(page.locator(".tooltip-interval")).toHaveCount(0);
  await expect(page.locator(".region-case-count > small")).toHaveText(
    "Observed target · monthly count",
  );
  await page.locator("#year-select").selectOption("2025");
  await expect(page.locator("#month-select")).toHaveValue("10");
  await page.locator("#mode-chip").click();
  await page.locator("#month-select").selectOption("12");
  await expect(page.locator(".region-panel-meta")).toContainText("December 2025");
  await expect(page.locator(".region-case-count > strong")).toHaveText("0.5");
  await expect(page.locator(".population-total")).toHaveText("0");
  await expect(page.locator(".population-rate")).toHaveText("Not available");
  await expect(page.locator(".region-interval strong")).toHaveText("0–2 cases");
  await expect(page.locator(".shap-empty")).toContainText("No matching saved SHAP");
  await page.locator("#shap-scope").selectOption("test");
  await expect(page.locator(".shap-list li")).toHaveCount(5);
  await page.locator("#shap-scope").selectOption("local");
  await expect(page.locator('[data-raw-region="ITI44"]')).toHaveAttribute(
    "data-case-level",
    "zero",
  );
  await page.locator("#year-select").selectOption("2026");
  await expect(page.locator("#month-select")).toHaveValue("11");
  await expect(page.locator('#month-select option[value="12"]')).toHaveCount(0);
  await expect(page.locator(".region-panel-meta")).toContainText("November 2026");
  await page.locator("#year-select").focus();
  await page.keyboard.press("Tab");
  await expect(page.locator("#month-select")).toBeFocused();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    page.viewportSize().width,
  );
});

test("navigation stays above map controls and preserves location inputs", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  const nav = page.locator(".workspace-nav");
  const original = await nav.boundingBox();
  const controls = await page.locator("#map-options").boundingBox();
  expect(controls.y).toBeGreaterThan(original.y + original.height);
  for (const view of ["location", "forecast", "video", "map", "location"]) {
    await page.locator(`#${view}-view-button`).click();
    await expect(page.locator(`#${view}-view`)).not.toHaveAttribute("hidden");
    await expect(page.locator(`#${view}-view-button`)).toHaveAttribute("aria-pressed", "true");
    const position = await nav.boundingBox();
    expect(position.x).toBeCloseTo(original.x);
    expect(position.y).toBeCloseTo(original.y);
    if (view !== "map") await expect(page.locator("#map-options")).toBeHidden();
    if (view === "location") await page.locator("#location-country").fill("Tanzania");
  }
  await expect(page.locator("#location-country")).toHaveValue("Tanzania");
  await page.locator("#map-view-button").click();
  await expect(page.locator(".population-total")).toHaveText("Not available");
  await expect(page.locator(".population-rate")).toHaveText("Not available");
  await expect(page.locator("#location-view-button")).toHaveText("Other location");
  await expect(page.locator("#forecast-title")).toHaveText("Forecast with your data");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    page.viewportSize().width,
  );
});

test("location form sends original units and shows prediction-server errors", async ({ page }) => {
  await completeLocation(page);
  await expect(page.locator('#location-horizon option[value="2"]')).toBeEnabled();
  await expect(page.locator('#location-horizon option[value="3"]')).toBeEnabled();
  let received;
  await page.route("**/api/predict-location", (route) => {
    received = route.request().postDataJSON();
    return route.fulfill({ status: 400, json: { error: "Check your weather inputs." } });
  });
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#preview-status")).toHaveText("Check your weather inputs.");
  await expect(page.locator("#preview-cases")).toHaveText("—");
  expect(received.horizon).toBe(1);
  expect(received.observation_month).toBe("2026-12");
  expect(Object.keys(received.features)).toHaveLength(28);
  expect(received.features.t2m).toBe(25);
  expect(received.features.population_density).toBe(250);
  expect(received.features.current_human_count).toBe(12);
  await expect(page.getByRole("button", { name: "Predict cases", exact: true })).toBeEnabled();
});

test("every feature is required and placeholders do not count as values", async ({ page }) => {
  await page.locator("#location-view-button").click();
  const inputs = page.locator("#location-form [data-feature]");
  await expect(inputs).toHaveCount(28);
  expect(await inputs.evaluateAll((elements) => elements.map((el) => el.name).sort())).toEqual(
    [...modelFeatures].sort(),
  );
  await expect(
    page.locator("#location-form input:not([required]), #location-form select:not([required])"),
  ).toHaveCount(0);
  await expect(page.locator("#feature-t2m")).toHaveAttribute("placeholder", "e.g. 25");
  await expect(page.locator("#feature-t2m")).toHaveValue("");
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#location-country")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
});

test("one missing field blocks a preview and editing clears the result", async ({ page }) => {
  await completeLocation(page);
  await page.locator("#feature-sp").fill("");
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#feature-sp")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await page.locator("#feature-sp").fill("1013");
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#preview-cases")).toHaveText("6.5");
  await expect(page.locator("#preview-interval strong")).toHaveText("1–9 cases");
  await expect(page.locator("#preview-status")).toHaveText("Prediction calculated: 6.5 cases.");
  await expect(page.locator("#preview-cases")).toHaveAttribute("data-case-level", "some");
  await expect(page.locator("#preview-cases-note")).toContainText("Weighted XGBoost");
  await expect(page.locator("#preview-risk")).toHaveCount(0);
  await expect(page.locator("#preview-period")).toHaveText("January 2027 · 1 month ahead");
  await expect(page.locator("#location-history-period")).toContainText(
    "Historical cases: January 2026",
  );
  await page.locator("#feature-sp").fill("1012");
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await expect(page.locator("#preview-cases")).not.toHaveAttribute("data-case-level");
});

test("observation status controls all species counts and rejects zero when observed", async ({
  page,
}) => {
  await completeLocation(page);
  for (const name of species) {
    const status = page.locator(`#feature-${name}_observed_present_lag1`);
    const count = page.locator(`#feature-${name}_observation_record_count_lag1`);
    await expect(count).toHaveValue("0");
    await expect(count).not.toBeEditable();
    await status.selectOption("1");
    await expect(count).toHaveValue("");
    await expect(count).toBeEditable();
    await count.fill("0");
    await page.getByRole("button", { name: "Predict cases", exact: true }).click();
    await expect(count).toBeFocused();
    await expect(page.locator("#preview-cases")).toHaveText("—");
    await count.fill("1.5");
    await page.getByRole("button", { name: "Predict cases", exact: true }).click();
    await expect(page.locator("#preview-cases")).toHaveText("—");
    await count.fill("2");
    await page.getByRole("button", { name: "Predict cases", exact: true }).click();
    await expect(page.locator("#preview-cases")).toHaveText("6.5");
    await status.selectOption("0");
    await expect(count).toHaveValue("0");
    await expect(count).not.toBeEditable();
  }
});

test("whitespace and out-of-range values are rejected", async ({ page }) => {
  await completeLocation(page);
  await page.locator("#location-country").fill("   ");
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#location-country")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await page.locator("#location-country").fill("Tanzania");
  await page.locator("#feature-tcc").fill("101");
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#feature-tcc")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await page.locator("#feature-tcc").fill("40");
  await page.locator("#location-year").fill("10000");
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#location-year")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
});

test("reset clears the result, location summary, selections, and automatic counts", async ({
  page,
}) => {
  await completeLocation(page);
  await page.getByRole("button", { name: "Predict cases", exact: true }).click();
  await expect(page.locator("#preview-cases")).toHaveText("6.5");
  await page.getByRole("button", { name: "Clear inputs", exact: true }).click();
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await expect(page.locator("#preview-location")).toHaveText("Your location");
  await expect(page.locator("#preview-period")).toHaveText("1 month ahead");
  await expect(page.locator("#location-country")).toHaveValue("");
  await expect(page.locator("#feature-t2m")).toHaveValue("");
  for (const name of species) {
    await expect(page.locator(`#feature-${name}_observed_present_lag1`)).toHaveValue("");
    const count = page.locator(`#feature-${name}_observation_record_count_lag1`);
    await expect(count).toHaveValue("");
    await expect(count).not.toBeEditable();
  }
});

test("calendar and map controls have visible keyboard focus", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  await page.locator("#mode-chip").focus();
  await page.keyboard.press("Tab");
  await expect(page.locator("#map-horizon")).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.locator("#year-select")).toBeFocused();
  const calendarOutline = await page
    .locator("#year-select")
    .locator("..")
    .evaluate((el) => {
      const style = getComputedStyle(el);
      return { style: style.outlineStyle, width: style.outlineWidth };
    });
  expect(calendarOutline).toEqual({ style: "solid", width: "2px" });
  await page.locator("#raw-zoom-in").focus();
  await page.keyboard.press("Tab");
  await expect(page.locator("#raw-zoom-out")).toBeFocused();
  expect(
    await page.locator("#raw-zoom-out").evaluate((el) => getComputedStyle(el).outlineStyle),
  ).toBe("solid");
});

test.describe("without training data", () => {
  test.use({ mapAvailable: false });
  test("both manual pages remain usable", async ({ page }) => {
    await expect(page.locator("#startup-title")).toHaveText("The map could not load");
    await page.locator("#forecast-view-button").click();
    await expect(page.locator("#forecast-view")).not.toHaveAttribute("hidden");
    await expect(page.locator("#forecast-map-message")).toBeHidden();
    await page.locator("#forecast-area-select").selectOption("ITI44");
    await expect(page.locator("#forecast-area-title")).toHaveText("Latina");
    await page.locator("#forecast-month").selectOption("2026-06");
    await page.locator("#forecast-current-cases").fill("12");
    await page.locator("#forecast-history-cases").fill("8");
    await page.locator("#forecast-submit").click();
    await expect(page.locator("#forecast-result-cases")).toHaveText("6.75");
    await completeLocation(page);
    await page.getByRole("button", { name: "Predict cases", exact: true }).click();
    await expect(page.locator("#preview-cases")).toHaveText("6.5");
  });
});

test("zooming in then out restores the view on both maps", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  for (const [tab, map, zoomIn, zoomOut] of [
    ["map", "#raw-boundary-map", "#raw-zoom-in", "#raw-zoom-out"],
    ["forecast", "#forecast-map", "#forecast-map-zoom-in", "#forecast-map-zoom-out"],
  ]) {
    await page.locator(`#${tab}-view-button`).click();
    if (tab === "forecast") await expect(page.locator("#forecast-map-message")).toBeHidden();
    const initial = (await page.locator(map).getAttribute("viewBox")).split(" ").map(Number);
    await page.locator(zoomIn).click();
    const zoomed = (await page.locator(map).getAttribute("viewBox")).split(" ").map(Number);
    expect(zoomed[2]).toBeLessThan(initial[2]);
    await page.locator(zoomOut).click();
    const restored = (await page.locator(map).getAttribute("viewBox")).split(" ").map(Number);
    restored.forEach((value, index) => expect(value).toBeCloseTo(initial[index], 8));
  }
});

test("gzipped metadata preserves accents and supports accent-insensitive search", async ({
  page,
}) => {
  const { gzipSync } = require("node:zlib");
  await page.route("**/assets/map-data.json.gz", (route) =>
    route.fulfill({
      contentType: "application/gzip",
      body: gzipSync(
        JSON.stringify({
          regions: [{ id: "ITI44", name: "Látina", countryName: "Italy" }],
        }),
      ),
    }),
  );
  await page.reload();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await page.locator("#region-search-input").fill("latina");
  await expect(page.locator("#region-search-results strong")).toHaveText("Látina");
  await page.locator("#region-search-form").press("Enter");
  await expect(page.locator("#region-panel-title")).toHaveText("Látina");
});

test("fractional predictions match the legend at exclusive upper boundaries", async ({ page }) => {
  const cases = [
    [0, "zero"],
    [0.7, "zero"],
    [0.999, "zero"],
    [1, "few"],
    [4.5, "few"],
    [4.999, "few"],
    [5, "some"],
    [9.999, "some"],
    [10, "most"],
    [10.2, "most"],
  ];
  const periods = cases.map((_, index) => ({
    year: 2026,
    month: index + 1,
    partition: "test",
    has_prediction: true,
    has_target: false,
  }));
  await page.route("**/api/run?*", (route) => {
    const query = new URL(route.request().url()).searchParams;
    const month = Number(query.get("month") || 1);
    return route.fulfill({
      json: {
        model: "XGBoost",
        periods,
        period: { year: 2026, month },
        rows: [
          {
            nuts_id: "ITI44",
            year: 2026,
            month,
            predicted_cases: cases[month - 1][0],
            population_total: 100000,
          },
        ],
      },
    });
  });
  await page.reload();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await expect(page.locator("#map-legend .legend-filter")).toHaveText([
    "0",
    "1–4",
    "5–9",
    "10+",
    "No data",
  ]);
  for (const [index, [value, level]] of cases.entries()) {
    await page.locator("#month-select").selectOption(String(index + 1));
    await expect(page.locator('[data-raw-region="ITI44"]')).toHaveAttribute(
      "data-case-level",
      level,
    );
    await expect(page.locator(".region-case-count > strong")).toHaveText(String(value));
    await expect(page.locator(".population-rate")).toHaveText(String(value));
  }
});

test("location forecasts send the chosen two- or three-month horizon", async ({ page }) => {
  await completeLocation(page);
  for (const horizon of [2, 3]) {
    await page.locator("#location-horizon").selectOption(String(horizon));
    await page.locator("#feature-human_count_lag_12").fill("8");
    const request = page.waitForRequest("**/api/predict-location");
    await page.getByRole("button", { name: "Predict cases", exact: true }).click();
    expect((await request).postDataJSON().horizon).toBe(horizon);
    await expect(page.locator("#preview-cases")).toHaveText("6.5");
    await expect(page.locator("#preview-period")).toContainText(`${horizon} months ahead`);
  }
});

test("future map months show forecasts and their origin without observed counts", async ({
  page,
}) => {
  await page.route("**/api/runs", (route) =>
    route.fulfill({
      json: {
        runs: ["h3"],
        horizons: [{ horizon: 3, run: "h3" }],
      },
    }),
  );
  await page.route("**/api/run?*", (route) =>
    route.fulfill({
      json: {
        model: "XGBoost",
        weighted: true,
        horizon: 3,
        period: { year: 2027, month: 1 },
        periods: [
          { year: 2027, month: 1, partition: "forecast", has_target: false, has_prediction: true },
        ],
        rows: [
          {
            nuts_id: "ITI44",
            year: 2027,
            month: 1,
            origin_year: 2026,
            origin_month: 10,
            partition: "forecast",
            target: null,
            predicted_cases: 3.5,
          },
        ],
      },
    }),
  );
  await page.reload();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await expect(page.locator("#year-select")).toHaveValue("2027");
  await expect(page.locator("#month-select")).toHaveValue("1");
  await expect(page.locator("#map-horizon")).toHaveValue("3");
  await expect(page.locator("#mode-chip")).toBeDisabled();
  await expect(page.locator(".region-panel-meta")).toContainText("Forecast");
  await expect(page.locator(".region-case-count > small")).toHaveText(
    "Weighted XGBoost · forecast from October 2026",
  );
  await expect(page.locator(".region-case-count > strong")).toHaveText("3.5");
});

test("map horizons switch prediction and interval runs while preserving the selected month", async ({
  page,
}) => {
  await page.route("**/api/runs", (route) =>
    route.fulfill({
      json: {
        runs: ["h1", "h2", "h3"],
        horizons: [1, 2, 3].map((horizon) => ({ horizon, run: `h${horizon}` })),
      },
    }),
  );
  await page.route("**/api/run?*", (route) => {
    const query = new URL(route.request().url()).searchParams;
    const horizon = Number(query.get("id").slice(1));
    const month = Number(query.get("month") || 11);
    return route.fulfill({
      json: {
        model: "XGBoost",
        horizon,
        weighted: true,
        prediction_interval: { level: 0.9, weighted: true },
        period: { year: 2026, month },
        periods: [10, 11].map((month) => ({
          year: 2026,
          month,
          partition: "test",
          has_target: true,
          has_prediction: true,
        })),
        rows: [
          {
            nuts_id: "ITI44",
            year: 2026,
            month,
            partition: "test",
            target: 1,
            prediction_lower: horizon,
            prediction_upper: horizon + 5,
            interval_status: "available",
            predicted_cases: horizon * 10 + month,
          },
        ],
      },
    });
  });
  await page.reload();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await page.locator("#month-select").selectOption("10");
  await expect(page.locator(".region-case-count > strong")).toHaveText("20");
  for (const horizon of [2, 3, 1]) {
    await page.locator("#map-horizon").selectOption(String(horizon));
    await expect(page.locator("#map-horizon")).toBeEnabled();
    await expect(page.locator("#month-select")).toHaveValue("10");
    await expect(page.locator(".region-case-count > strong")).toHaveText(String(horizon * 10 + 10));
    await expect(page.locator(".region-interval > strong")).toHaveText(
      `${horizon}–${horizon + 5} cases`,
    );
  }
});

test("other location uses the main map SHAP chart", async ({ page }) => {
  await page.route("**/api/predict-location", (route) =>
    route.fulfill({
      json: {
        predicted_cases: 6.5,
        weighted: true,
        shap_top5: [
          { feature: "tcc", value: -0.5 },
          { feature: "current_human_count", value: 2 },
        ],
      },
    }),
  );
  await completeLocation(page);
  await page.locator('#location-form button[type="submit"]').click();
  const chart = page.locator("#preview-shap");
  await expect(chart.locator(".shap-row").first()).toContainText("Current human cases");
  await expect(chart.locator(".shap-row").nth(1)).toContainText("Cloud cover");
  await expect(chart.locator(".shap-track")).toHaveCount(2);
  await expect(chart.locator(".shap-row strong").first()).toHaveCSS("font-size", "12px");
});

test("map data loads without the newer AbortSignal timeout method", async ({ page }) => {
  await page.addInitScript(() => {
    AbortSignal.timeout = undefined;
  });
  await page.reload();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await expect(page.locator('[data-raw-region="ITI44"]')).toBeAttached();
  await page.locator("#forecast-view-button").click();
  await expect(page.locator("#forecast-area-select")).toBeEnabled();
});

test("mobile location form controls remain legible without Safari focus zoom", async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name !== "mobile");
  await page.locator("#location-view-button").click();
  await expect(page.locator("#location-year")).toHaveCSS("font-size", "16px");
  await expect(page.locator("#location-month-select")).toHaveCSS("font-size", "16px");
});

test("Europe map regions can be selected with the keyboard without disturbing search", async ({
  page,
}) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  const map = page.locator("#raw-boundary-map");
  const selected = map.locator('[aria-pressed="true"]');
  await expect(selected).toHaveCount(1);
  await expect(map.locator('[tabindex="0"]')).toHaveCount(1);
  await map.focus();
  await page.keyboard.press("ArrowRight");
  const focusedId = await page.evaluate(() => document.activeElement.dataset.rawRegion);
  expect(focusedId).toBeTruthy();
  const focusedRegion = map.locator(`[data-raw-region="${focusedId}"]`);
  await expect(focusedRegion).toHaveAttribute("tabindex", "0");
  await expect(map.locator('[tabindex="0"]')).toHaveCount(1);
  await page.keyboard.press("Tab");
  await page.keyboard.press("Shift+Tab");
  await expect(focusedRegion).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(map.locator(`[data-raw-region="${focusedId}"]`)).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.locator("#region-search-input").fill("Paris");
  await page.keyboard.press("Escape");
  await expect(map.locator(`[data-raw-region="${focusedId}"]`)).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.locator("#location-view-button").click();
  await page.keyboard.press("Escape");
  await page.locator("#map-view-button").click();
  await expect(map.locator(`[data-raw-region="${focusedId}"]`)).toHaveAttribute(
    "aria-pressed",
    "true",
  );
});

test("map download timeouts show a useful message and can be retried", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  let requests = 0;
  await page.route("**/assets/map-data.json.gz", async (route) => {
    if (requests++ > 0) return route.fallback();
    await new Promise((resolve) => setTimeout(resolve, 900));
    await route.fulfill({ json: { regions: [] } }).catch(() => {});
  });
  await page.addInitScript(() => {
    if (sessionStorage.getItem("timeout-test-ran")) return;
    sessionStorage.setItem("timeout-test-ran", "yes");
    const schedule = window.setTimeout;
    window.setTimeout = (callback, delay, ...args) =>
      schedule(callback, delay === 60000 ? 400 : delay, ...args);
  });
  await page.reload();
  await expect(page.locator("#startup-message")).toContainText("request took too long");
  await expect(page.locator("#startup-retry")).toBeVisible();
  await page.locator("#startup-retry").click();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await expect(page.locator('[data-raw-region="ITI44"]')).toBeAttached();
});

test("dragging either map pans it without changing its zoom", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  for (const [view, mapId, resetId] of [
    ["map", "#raw-boundary-map", "#raw-reset-view"],
    ["forecast", "#forecast-map", "#forecast-map-reset"],
  ]) {
    await page.locator(`#${view}-view-button`).click();
    if (view === "forecast") await expect(page.locator("#forecast-map-message")).toBeHidden();
    const map = page.locator(mapId);
    await map.scrollIntoViewIfNeeded();
    const initial = (await map.getAttribute("viewBox")).split(" ").map(Number);
    const box = await map.boundingBox();
    const x = box.x + box.width / 2;
    const y = box.y + box.height / 2;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + 60, y + 30, { steps: 4 });
    await page.mouse.up();
    const panned = (await map.getAttribute("viewBox")).split(" ").map(Number);
    expect(panned[0]).not.toBeCloseTo(initial[0]);
    expect(panned[1]).not.toBeCloseTo(initial[1]);
    expect(panned[2]).toBeCloseTo(initial[2]);
    expect(panned[3]).toBeCloseTo(initial[3]);
    await page.locator(resetId).click();
    const restored = (await map.getAttribute("viewBox")).split(" ").map(Number);
    restored.forEach((value, index) => expect(value).toBeCloseTo(initial[index]));
  }
});

test("two-finger pinch zooms the Europe map without selecting a region", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  const map = page.locator("#raw-boundary-map");
  await map.scrollIntoViewIfNeeded();
  const box = await map.boundingBox();
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  const point = (id, x, y) => ({ id, x, y });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: true });
  const before = (await map.getAttribute("viewBox")).split(" ").map(Number);
  const selected = await page.locator(".raw-boundary.selected").getAttribute("data-raw-region");
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: [point(1, x - 30, y)],
  });
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: [point(1, x - 30, y), point(2, x + 30, y)],
  });
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchMove",
    touchPoints: [point(1, x - 65, y), point(2, x + 65, y)],
  });
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchEnd",
    touchPoints: [point(1, x - 65, y)],
  });
  const zoomed = (await map.getAttribute("viewBox")).split(" ").map(Number);
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchMove",
    touchPoints: [point(2, x + 95, y)],
  });
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  const panned = (await map.getAttribute("viewBox")).split(" ").map(Number);
  expect(zoomed[2]).toBeLessThan(before[2]);
  expect(panned[0]).not.toBeCloseTo(zoomed[0]);
  expect(panned[2]).toBeCloseTo(zoomed[2]);
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: [point(3, x - 65, y)],
  });
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: [point(3, x - 65, y), point(4, x + 65, y)],
  });
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchMove",
    touchPoints: [point(3, x - 30, y), point(4, x + 30, y)],
  });
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  const zoomedOut = (await map.getAttribute("viewBox")).split(" ").map(Number);
  expect(zoomedOut[2]).toBeGreaterThan(panned[2]);
  await expect(page.locator(".raw-boundary.selected")).toHaveAttribute("data-raw-region", selected);
});

test("preprojected map paths load only with the matching projection", async ({ page }) => {
  let projectionScale = 650;
  const path = "M0,-500L10,-500L10,-510L0,-510L0,-500Z";
  await page.route("**/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson", (route) =>
    route.fulfill({
      json: {
        projection_scale: projectionScale,
        features: [
          { properties: { NUTS_ID: "ITI44", NUTS_NAME: "Latina", CNTR_CODE: "IT" }, path },
        ],
      },
    }),
  );
  await page.reload();
  await expect(page.locator("#startup-screen")).toBeHidden();
  await expect(page.locator('[data-raw-region="ITI44"]')).toHaveAttribute("d", path);
  projectionScale = 1;
  await page.reload();
  await expect(page.locator("#raw-map-loading")).toContainText("Map projection changed");
});

test("unsupported compressed map data produces a helpful message", async ({ page }) => {
  const { gzipSync } = require("zlib");
  await expect(page.locator("#startup-screen")).toBeHidden();
  await page.route("**/assets/map-data.json.gz", (route) =>
    route.fulfill({
      body: gzipSync(JSON.stringify({ regions: [] })),
      contentType: "application/gzip",
    }),
  );
  await page.addInitScript(() => {
    window.DecompressionStream = undefined;
  });
  await page.reload();
  await expect(page.locator("#startup-message")).toHaveText(
    "This browser cannot open compressed map data. Please update your browser.",
  );
});

test("editing a location input prevents an old prediction from returning", async ({ page }) => {
  let release, started, completed;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const requested = new Promise((resolve) => {
    started = resolve;
  });
  const finished = new Promise((resolve) => {
    completed = resolve;
  });
  await page.route("**/api/predict-location", async (route) => {
    started();
    await gate;
    await route
      .fulfill({ json: { predicted_cases: 999, shap_top5: [{ feature: "t2m", value: 50 }] } })
      .catch(() => {});
    completed();
  });
  await completeLocation(page);
  await page.locator('#location-form button[type="submit"]').click();
  await requested;
  await page.locator("#feature-t2m").fill("26");
  release();
  await finished;
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await expect(page.locator("#preview-shap")).toBeHidden();
  await expect(page.locator('#location-form button[type="submit"]')).toBeEnabled();
});

test("location prediction displays a helpful message for a non-JSON server error", async ({
  page,
}) => {
  await page.route("**/api/predict-location", (route) =>
    route.fulfill({ status: 503, contentType: "text/html", body: "Server unavailable" }),
  );
  await completeLocation(page);
  await page.locator('#location-form button[type="submit"]').click();
  await expect(page.locator("#preview-status")).toHaveText(
    "The prediction could not be calculated.",
  );
  await expect(page.locator("#preview-cases")).toHaveText("—");
});
