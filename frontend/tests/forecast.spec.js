const { test, expect } = require("./fixtures");

async function openForecast(page) {
  await page.locator("#forecast-view-button").click();
  await expect(page.locator("#forecast-map-message")).toBeHidden();
}

async function fillForecast(
  page,
  region = "ITI44",
  month = "2026-06",
  current = "12",
  previous = "8",
) {
  await page.locator("#forecast-area-select").selectOption(region);
  await page.locator("#forecast-month").selectOption(month);
  await page.locator("#forecast-current-cases").fill(current);
  await page.locator("#forecast-history-cases").fill(previous);
}

async function predict(page) {
  await page.locator("#forecast-submit").click();
  await expect(page.locator("#forecast-result")).toBeVisible();
}

test("forecast defaults to NUTS3 and exposes only supported dates and horizons", async ({
  page,
}) => {
  await openForecast(page);
  await expect(page.getByRole("radio", { name: "NUTS3 region", exact: true })).toBeChecked();
  await expect(page.locator("#forecast-map .region-area")).toHaveCount(2);
  await expect(
    page.getByRole("combobox", { name: "Observation month", exact: true }),
  ).toBeEnabled();
  await expect(page.locator("#forecast-month option")).toHaveText([
    "Select a month",
    "October 2026",
    "July 2026",
    "June 2026",
  ]);
  await expect(page.locator('#forecast-month option[value="2026-08"]')).toHaveCount(0);
  await expect(page.locator("#forecast-data-note")).toContainText("saved public features");
  await expect(page.locator('#forecast-horizon option[value="2"]')).toBeDisabled();
  await expect(page.locator('#forecast-horizon option[value="3"]')).toBeDisabled();
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await fillForecast(page);
  await expect(page.locator("#forecast-history-period")).toContainText("July 2025");
  await expect(page.locator("#forecast-submit")).toBeEnabled();
  await page.locator("#forecast-month").selectOption("");
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await expect(page.locator("#forecast-submit")).toBeDisabled();
  await expect(page.locator("#forecast-form-hint")).toContainText("Select an observation month");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("IT");
  await expect(page.locator("#forecast-submit")).toBeDisabled();
  await expect(page.locator("#forecast-form-hint")).toContainText("Select an observation month");
});

test("changing horizons clears unsupported months and restores the original month's draft", async ({
  page,
}) => {
  await page.route("**/api/forecast-options*", (route) => {
    const horizon = Number(new URL(route.request().url()).searchParams.get("horizon") || 1);
    return route.fulfill({
      json: {
        horizon,
        horizons: [1, 2],
        observation_months: horizon === 1 ? ["2026-06", "2026-07"] : ["2026-07"],
        region_ids: ["ITI44", "FR101"],
        country_regions: { IT: ["ITI44"], FR: ["FR101"] },
      },
    });
  });
  await openForecast(page);
  await fillForecast(page);
  await page.locator("#forecast-horizon").selectOption("2");
  await expect(page.locator("#forecast-month")).toBeEnabled();
  await expect(page.locator("#forecast-month")).toHaveValue("");
  await expect(page.locator('#forecast-month option[value="2026-06"]')).toHaveCount(0);
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await expect(page.locator("#forecast-submit")).toBeDisabled();
  await page.locator("#forecast-month").selectOption("2026-07");
  await expect(page.locator("#forecast-current-cases")).toBeEnabled();
  await expect(page.locator("#forecast-history-period")).toContainText("September 2025");
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-month")).toBeEnabled();
  await expect(page.locator("#forecast-month")).toHaveValue("2026-07");
  await page.locator("#forecast-month").selectOption("2026-06");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("8");
});

test("regional and country maps retain detailed geometry and keyboard selection", async ({
  page,
}) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  const detailedPath = await page.locator('[data-raw-region="ITI44"]').getAttribute("d");
  await openForecast(page);
  const latina = page.getByRole("button", { name: "Select Latina (ITI44)", exact: true });
  await expect(latina).toHaveAttribute("d", detailedPath);
  await latina.focus();
  await expect(latina).toHaveAttribute("tabindex", "0");
  await expect(page.locator('#forecast-map [tabindex="0"]')).toHaveCount(1);
  await page.keyboard.press("Enter");
  await expect(page.locator("#forecast-area-title")).toHaveText("Latina");
  await expect(latina).toHaveCSS("outline-style", "none");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute("d", detailedPath);
});

test("forecast submits the exact region, origin and case counts and displays the server prediction", async ({
  page,
}) => {
  await openForecast(page);
  await fillForecast(page, "ITI44", "2026-06", "0", "0");
  const request = page.waitForRequest("**/api/predict-forecast");
  await predict(page);
  expect((await request).postDataJSON()).toEqual({
    scope: "region",
    nuts_id: "ITI44",
    observation_month: "2026-06",
    horizon: 1,
    current_human_count: 0,
    human_count_lag_12: 0,
  });
  await expect(page.locator("#forecast-result-cases")).toHaveText("6.75");
  await expect(page.locator("#forecast-interval strong")).toHaveText("2–10 cases");
  await expect(page.locator("#forecast-result-period")).toHaveText("Latina · July 2026");
  await expect(page.locator("#forecast-result-note")).toContainText("Weighted XGBoost");
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute(
    "data-forecast-status",
    "predicted",
  );
  await expect(page.locator("#forecast-result")).not.toContainText("demo");
  await expect(page.locator(".forecast-risk")).toHaveCount(0);
});

test("forecast horizon changes update target dates and keep each historical count separate", async ({
  page,
}) => {
  await page.route("**/api/forecast-options*", (route) => {
    const horizon = Number(new URL(route.request().url()).searchParams.get("horizon") || 1);
    return route.fulfill({
      json: {
        horizon,
        horizons: [1, 2, 3],
        observation_months: ["2026-06"],
        region_ids: ["ITI44", "FR101"],
        country_regions: { IT: ["ITI44"], FR: ["FR101"] },
      },
    });
  });
  await page.route("**/api/predict-forecast", (route) => {
    const payload = route.request().postDataJSON();
    return route.fulfill({
      json: {
        predicted_cases: 6.75,
        weighted: true,
        horizon: payload.horizon,
        forecast_month: `2026-${6 + payload.horizon}`,
        nuts_id: payload.nuts_id,
      },
    });
  });
  await openForecast(page);
  await fillForecast(page);
  await predict(page);
  for (const [horizon, month] of [
    [2, "August"],
    [3, "September"],
  ]) {
    await page.locator("#forecast-horizon").selectOption(String(horizon));
    await expect(page.locator("#forecast-horizon")).toBeEnabled();
    await expect(page.locator("#forecast-result")).toBeHidden();
    await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
    await expect(page.locator("#forecast-history-cases")).toHaveValue("");
    await expect(page.locator("#forecast-history-period")).toContainText(`${month} 2025`);
    await page.locator("#forecast-history-cases").fill(String(horizon));
    const request = page.waitForRequest("**/api/predict-forecast");
    await predict(page);
    expect((await request).postDataJSON().horizon).toBe(horizon);
    await expect(page.locator("#forecast-result-period")).toHaveText(`Latina · ${month} 2026`);
  }
  await page.locator("#forecast-horizon").selectOption("2");
  await expect(page.locator("#forecast-horizon")).toBeEnabled();
  await expect(page.locator("#forecast-history-cases")).toHaveValue("2");
  await expect(page.locator("#forecast-result-period")).toHaveText("Latina · August 2026");
});

test("case history is required and invalid edits clear a previous prediction", async ({ page }) => {
  await openForecast(page);
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await page.locator("#forecast-month").selectOption("2026-06");
  await page.locator("#forecast-submit").click();
  await expect(page.locator("#forecast-current-cases")).toBeFocused();
  await page.locator("#forecast-current-cases").fill("0");
  await page.locator("#forecast-submit").click();
  await expect(page.locator("#forecast-history-cases")).toBeFocused();
  await page.locator("#forecast-history-cases").fill("0");
  await predict(page);
  await page.locator("#forecast-current-cases").fill("-1");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-submit").click();
  await expect(page.locator("#forecast-current-cases")).toBeFocused();
});

test("drafts and calculated results stay separate by region and observation month", async ({
  page,
}) => {
  let requests = 0;
  page.on("request", (request) => {
    if (request.url().endsWith("/api/predict-forecast")) requests++;
  });
  await openForecast(page);
  await fillForecast(page);
  await predict(page);
  await fillForecast(page, "FR101", "2026-06", "3", "2");
  await predict(page);
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-result")).toBeVisible();
  expect(requests).toBe(2);
  await page.locator("#forecast-month").selectOption("2026-07");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await expect(page.locator("#forecast-history-period")).toContainText("August 2025");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-current-cases").fill("9");
  await page.locator("#forecast-history-cases").fill("4");
  await predict(page);
  await page.locator("#forecast-month").selectOption("2026-06");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-result-period")).toHaveText("Latina · July 2026");
  await page.locator("#forecast-current-cases").fill("13");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute(
    "data-forecast-status",
    "not-predicted",
  );
  await page.locator("#forecast-area-select").selectOption("FR101");
  await expect(page.locator("#forecast-result")).toBeVisible();
  await page.getByRole("button", { name: "Clear this month’s data", exact: true }).click();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await page.locator("#forecast-month").selectOption("2026-07");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("9");
  await expect(page.locator("#forecast-result")).toBeVisible();
});

test("map colors show only predictions", async ({ page }) => {
  await openForecast(page);
  await fillForecast(page, "ITI44", "2026-06", "11", "0");
  const region = page.locator('[data-forecast-area="ITI44"]');
  await expect(region).toHaveAttribute("data-case-level", "missing");
  await expect(page.locator("#forecast-map-mode")).toHaveCount(0);
  await predict(page);
  await expect(page.locator(".forecast-legend-caption")).toHaveText(
    "Predicted cases · July 2026 · NUTS3 scale",
  );
  await expect(region).toHaveAttribute("data-case-level", "some");
  await page.locator("#forecast-month").selectOption("2026-07");
  await expect(region).toHaveAttribute("data-case-level", "missing");
});

test("four predicted cases use the 1–4 colour even when reported cases are red", async ({
  page,
}) => {
  let predicted = 4;
  await page.route("**/api/predict-forecast", (route) =>
    route.fulfill({
      json: { predicted_cases: predicted, weighted: true, forecast_month: "2026-07" },
    }),
  );
  await openForecast(page);
  await fillForecast(page, "ITI44", "2026-06", "100", "8");
  const region = page.locator('[data-forecast-area="ITI44"]');
  await expect(region).toHaveAttribute("data-case-level", "missing");
  for (const [cases, level] of [
    [0, "zero"],
    [4, "few"],
    [4.5, "few"],
    [5, "some"],
    [9, "some"],
    [10, "most"],
  ]) {
    predicted = cases;
    await predict(page);
    await expect(page.locator("#forecast-result-cases")).toHaveText(String(cases));
    await expect(page.locator("#forecast-result-cases")).toHaveAttribute("data-case-level", level);
    await expect(region).toHaveAttribute("data-case-level", level);
    const color = await page
      .locator(`#map-legend .${level} > span`)
      .evaluate((el) => getComputedStyle(el).backgroundColor);
    await expect(region).toHaveCSS("fill", color);
  }
  await page.locator("#forecast-current-cases").fill("101");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator("#forecast-result-cases")).not.toHaveAttribute("data-case-level");
  await expect(region).toHaveAttribute("data-case-level", "missing");
  await expect(page.locator(".forecast-legend-bin").last()).toHaveText("No prediction");
});

test("server errors are visible and can be retried without producing a fake forecast", async ({
  page,
}) => {
  let fail = true;
  await page.route("**/api/predict-forecast", (route) =>
    route.fulfill(
      fail
        ? { status: 400, json: { error: "No saved public features for this region and month." } }
        : { json: { predicted_cases: 0, weighted: true, clipped_to_zero: true } },
    ),
  );
  await openForecast(page);
  await fillForecast(page);
  await page.locator("#forecast-submit").click();
  await expect(page.locator("#forecast-error")).toContainText("No saved public features");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator("#forecast-submit")).toBeEnabled();
  fail = false;
  await predict(page);
  await expect(page.locator("#forecast-error")).toBeHidden();
  await expect(page.locator("#forecast-result-cases")).toHaveText("0");
  await expect(page.locator("#forecast-result-note")).toContainText(
    "Negative estimate displayed as zero",
  );
});

test("editing inputs or switching regions cancels an in-flight forecast", async ({ page }) => {
  let release, started, handled;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const requested = new Promise((resolve) => {
    started = resolve;
  });
  const finished = new Promise((resolve) => {
    handled = resolve;
  });
  await page.route("**/api/predict-forecast", async (route) => {
    started();
    await gate;
    await route.fulfill({ json: { predicted_cases: 999, weighted: true } }).catch(() => {});
    handled();
  });
  await openForecast(page);
  await fillForecast(page);
  await page.locator("#forecast-submit").click();
  await requested;
  await expect(page.locator("#forecast-submit")).toBeDisabled();
  await page.locator("#forecast-current-cases").fill("13");
  await page.locator("#forecast-area-select").selectOption("FR101");
  release();
  await finished;
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute(
    "data-forecast-status",
    "not-predicted",
  );
});

async function openCountry(page, country = "IT") {
  await openForecast(page);
  await page.locator("#forecast-month").selectOption("2026-06");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption(country);
}

const countryCsv =
  "country_code,nuts_id,nuts_name,observation_month,forecast_month,history_month,current_human_count,human_count_lag_12\r\nIT,ITI44,Latina,2026-06,2026-07,2025-07,12,8\r\n";
async function uploadCountry(page, contents = countryCsv) {
  await page
    .locator("#forecast-csv-file")
    .setInputFiles({ name: "completed.csv", mimeType: "text/csv", buffer: Buffer.from(contents) });
}

test("country flow downloads a blank dated template and predicts from the completed CSV", async ({
  page,
}) => {
  const fs = require("fs");
  await openCountry(page);
  await expect(page.locator("#forecast-form")).toBeHidden();
  await expect(page.locator("#forecast-country-form")).toBeVisible();
  await expect(page.locator("#forecast-country-submit")).toBeDisabled();
  const download = page.waitForEvent("download");
  await page.locator("#forecast-template-download").click();
  const template = await download;
  expect(template.suggestedFilename()).toBe("forecast_IT_2026-06.csv");
  const text = fs.readFileSync(await template.path(), "utf8");
  expect(text).toContain("IT,ITI44,Latina,2026-06,2026-07,2025-07,,");
  await uploadCountry(page);
  const request = page.waitForRequest("**/api/predict-country");
  await page.locator("#forecast-country-submit").click();
  expect((await request).postDataJSON()).toEqual({
    country_code: "IT",
    observation_month: "2026-06",
    horizon: 1,
    csv: countryCsv,
  });
  await expect(page.locator("#forecast-result")).toBeVisible();
  await expect(page.locator("#forecast-result-label")).toHaveText("Total predicted human cases");
  await expect(page.locator("#forecast-result-cases")).toHaveText("7.25");
  await expect(page.locator("#forecast-interval")).toBeHidden();
  await expect(page.locator("#forecast-result-cases")).toHaveAttribute("data-case-level", "zero");
  await expect(page.locator("#forecast-result-note")).toContainText("Sum of 1 regional estimates");
  await page.locator("#forecast-country-results summary").click();
  await expect(page.locator("#forecast-country-results-body tr")).toHaveCount(1);
  await expect(page.locator("#forecast-country-results-body")).toContainText("Latina");
  const resultsDownload = page.waitForEvent("download");
  await page.locator("#forecast-results-download").click();
  const results = await resultsDownload;
  expect(fs.readFileSync(await results.path(), "utf8")).toContain(
    '"ITI44","Latina","2026-06","2026-07","7.25"',
  );
  await page.getByRole("button", { name: "View NUTS3 regions on map" }).click();
  await expect(page.locator("#forecast-area-select")).toHaveValue("ITI44");
  await expect(page.locator("#forecast-interval strong")).toHaveText("3–11 cases");
  await expect(page.locator("#forecast-shap .shap-row")).toContainText("Cloud cover");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("8");
  await expect(page.locator("#forecast-result-cases")).toHaveText("7.25");
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute(
    "data-forecast-status",
    "predicted",
  );
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    page.viewportSize().width,
  );
});

test("CSV predictions keep other horizons when current counts are unchanged", async ({ page }) => {
  await page.route("**/api/forecast-options*", (route) => {
    const horizon = Number(new URL(route.request().url()).searchParams.get("horizon") || 1);
    return route.fulfill({
      json: {
        horizon,
        horizons: [1, 2],
        observation_months: ["2026-06"],
        region_ids: ["ITI44", "FR101"],
        country_regions: { IT: ["ITI44"], FR: ["FR101"] },
      },
    });
  });
  let current = 12;
  await page.route("**/api/predict-country", (route) => {
    const { horizon } = route.request().postDataJSON();
    return route.fulfill({
      json: {
        weighted: true,
        forecast_month: `2026-0${6 + horizon}`,
        predicted_cases: horizon * current,
        regions: [
          {
            nuts_id: "ITI44",
            current_human_count: current,
            human_count_lag_12: horizon * 8,
            predicted_cases: horizon * current,
          },
        ],
      },
    });
  });
  await openCountry(page);
  await uploadCountry(page);
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-result-cases")).toHaveText("12");
  await page.locator("#forecast-horizon").selectOption("2");
  await expect(page.locator("#forecast-horizon")).toBeEnabled();
  await uploadCountry(page, countryCsv.replace("2026-07,2025-07,12,8", "2026-08,2025-08,12,16"));
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-result-cases")).toHaveText("24");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator("#forecast-history-cases")).toHaveValue("16");
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-horizon")).toBeEnabled();
  await expect(page.locator("#forecast-history-cases")).toHaveValue("8");
  await expect(page.locator("#forecast-result-cases")).toHaveText("12");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator("#forecast-result-cases")).toHaveText("12");
  current = 13;
  await uploadCountry(page, countryCsv.replace(",12,8", ",13,8"));
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-result-cases")).toHaveText("13");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator("#forecast-current-cases")).toHaveValue("13");
  await page.locator("#forecast-horizon").selectOption("2");
  await expect(page.locator("#forecast-horizon")).toBeEnabled();
  await expect(page.locator("#forecast-history-cases")).toHaveValue("16");
  await expect(page.locator("#forecast-result")).toBeHidden();
});

test("country CSV errors stay visible and a replacement file clears the stale result", async ({
  page,
}) => {
  let invalid = true;
  await page.route("**/api/predict-country", (route) =>
    invalid
      ? route.fulfill({ status: 400, json: { error: "CSV is missing 1 NUTS3 region: ITI44" } })
      : route.fallback(),
  );
  await openCountry(page);
  await uploadCountry(page, "invalid");
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-error")).toContainText("CSV is missing");
  await expect(page.locator("#forecast-result")).toBeHidden();
  invalid = false;
  await uploadCountry(page);
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-result")).toBeVisible();
  await uploadCountry(page, countryCsv.replace(",12,8", ",13,8"));
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
    "data-forecast-status",
    "not-predicted",
  );
  await page.locator("#forecast-month").selectOption("2026-07");
  await expect(page.locator("#forecast-country-submit")).toBeDisabled();
  await page.locator("#forecast-month").selectOption("2026-06");
  await expect(page.locator("#forecast-csv-file-note")).toContainText("completed.csv");
  await expect(page.locator("#forecast-country-submit")).toBeEnabled();
  await page.getByRole("button", { name: "Clear this country’s data", exact: true }).click();
  await expect(page.locator("#forecast-country-submit")).toBeDisabled();
});

test("country forecast ignores late responses after switching months", async ({ page }) => {
  let release, started, handled;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const requested = new Promise((resolve) => {
    started = resolve;
  });
  const finished = new Promise((resolve) => {
    handled = resolve;
  });
  await page.route("**/api/predict-country", async (route) => {
    started();
    await gate;
    await route
      .fulfill({ json: { predicted_cases: 999, weighted: true, regions: [] } })
      .catch(() => {});
    handled();
  });
  await openCountry(page);
  await uploadCountry(page);
  await page.locator("#forecast-country-submit").click();
  await requested;
  await page.locator("#forecast-month").selectOption("2026-07");
  release();
  await finished;
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-month").selectOption("2026-06");
  await expect(page.locator("#forecast-result")).toBeHidden();
});

async function twoItalianRegions(page) {
  const regions = [
    { id: "ITI44", name: "Latina", country: "IT", countryName: "Italy", xy: [12.9, 41.5] },
    { id: "ITI45", name: "Frosinone", country: "IT", countryName: "Italy", xy: [13.3, 41.6] },
    { id: "FR101", name: "Paris", country: "FR", countryName: "France", xy: [2.3, 48.8] },
  ];
  await page.route("**/api/forecast-options", (route) =>
    route.fulfill({
      json: {
        observation_months: ["2026-06", "2026-07"],
        region_ids: regions.map((r) => r.id),
        country_regions: { IT: ["ITI44", "ITI45"], FR: ["FR101"] },
        horizon: 1,
      },
    }),
  );
  await page.route("**/assets/map-data.json.gz", (route) =>
    route.fulfill({
      json: {
        regions: regions.map((r) => ({ ...r, path: "M0,0h10v10h-10Z" })),
        countries: [],
      },
    }),
  );
  await page.route("**/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson", (route) =>
    route.fulfill({
      json: {
        type: "FeatureCollection",
        features: regions.map((r) => ({
          type: "Feature",
          properties: {
            NUTS_ID: r.id,
            NUTS_NAME: r.name,
            NAME_LATN: r.name,
            CNTR_CODE: r.country,
            NAME_ENGL: r.countryName,
          },
          geometry: {
            type: "Polygon",
            coordinates: [
              [
                r.xy,
                [r.xy[0] + 0.2, r.xy[1]],
                [r.xy[0] + 0.2, r.xy[1] + 0.2],
                [r.xy[0], r.xy[1] + 0.2],
                r.xy,
              ],
            ],
          },
        })),
      },
    }),
  );
  await page.reload();
}

test("editing a CSV region updates its country's total and recalculation uses the edited counts", async ({
  page,
}) => {
  await twoItalianRegions(page);
  let calls = 0;
  await page.route("**/api/predict-country", (route) => {
    const input = route.request().postDataJSON();
    calls++;
    if (calls === 2) {
      expect(input.csv).toContain('"ITI44","Latina","2026-06","2026-07","2025-07","90","8"');
      expect(input.csv).toContain('"ITI45","Frosinone","2026-06","2026-07","2025-07","20","3"');
    }
    const current = calls === 1 ? 12 : 90;
    return route.fulfill({
      json: {
        weighted: true,
        forecast_month: "2026-07",
        predicted_cases: current / 2 + 10,
        regions: [
          {
            nuts_id: "ITI44",
            nuts_name: "Latina",
            current_human_count: current,
            human_count_lag_12: 8,
            predicted_cases: current / 2,
          },
          {
            nuts_id: "ITI45",
            nuts_name: "Frosinone",
            current_human_count: 20,
            human_count_lag_12: 3,
            predicted_cases: 10,
          },
        ],
      },
    });
  });
  await openCountry(page);
  await uploadCountry(page, countryCsv + "IT,ITI45,Frosinone,2026-06,2026-07,2025-07,20,3\r\n");
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-result-cases")).toHaveText("16");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("32");
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute("data-case-level", "few");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator("#forecast-area-select")).toHaveValue("ITI44");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("8");
  await expect(page.locator("#forecast-result-cases")).toHaveText("6");
  await page.locator("#forecast-area-select").selectOption("ITI45");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("20");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("3");
  await expect(page.locator("#forecast-result-cases")).toHaveText("10");
  await page.locator("#location-view-button").click();
  await openForecast(page);
  await expect(page.locator("#forecast-area-select")).toHaveValue("ITI45");
  await expect(page.locator("#forecast-result-cases")).toHaveText("10");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator("#forecast-area-select")).toHaveValue("IT");
  await expect(page.locator("#forecast-result-cases")).toHaveText("16");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator("#forecast-area-select")).toHaveValue("ITI45");
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await page.locator("#forecast-current-cases").fill("90");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("110");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
    "data-case-level",
    "missing",
  );
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
    "data-forecast-status",
    "not-predicted",
  );
  await expect(page.locator("#forecast-country-submit")).toBeEnabled();
  await expect(page.locator("#forecast-csv-file-note")).toContainText(
    "Using current NUTS3 entries",
  );
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-result-cases")).toHaveText("55");
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
    "data-case-level",
    "some",
  );
  expect(calls).toBe(2);
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("90");
  await expect(page.locator("#forecast-result-cases")).toHaveText("45");
  await page.locator("#forecast-history-cases").fill("9");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator("#forecast-reported-cases")).toHaveText("110");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await predict(page);
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator("#forecast-result-cases")).toHaveText("16.75");
  expect(calls).toBe(2); // Summing the current regional forecasts needs no extra request.
});

test("manual regional entries sum by country and month without coloring unpredicted data", async ({
  page,
}) => {
  await twoItalianRegions(page);
  await openForecast(page);
  await fillForecast(page, "ITI44", "2026-06", "12", "8");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("12");
  await expect(page.locator("#forecast-reported-coverage")).toContainText("1 / 2");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("IT");
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
    "data-case-level",
    "missing",
  );
  await expect(page.locator("#forecast-country-submit")).toBeDisabled();
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await fillForecast(page, "ITI45", "2026-06", "0", "0");
  await expect(page.locator("#forecast-reported-coverage")).toContainText("2 / 2");
  await page.locator("#forecast-area-select").selectOption("ITI44");
  for (const value of [0, 5, 9, 10, 49, 50, 99, 100, 106]) {
    await page.locator("#forecast-current-cases").fill(String(value));
    await page.getByRole("radio", { name: "Whole country", exact: true }).check();
    await expect(page.locator("#forecast-reported-cases")).toHaveText(String(value));
    await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
      "data-case-level",
      "missing",
    );
    await expect(page.locator("#forecast-country-submit")).toBeEnabled();
    await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  }
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator(".forecast-legend-bin")).toHaveText([
    "0–9",
    "10–49",
    "50–99",
    "100+",
    "No prediction",
  ]);
  await page.locator("#forecast-month").selectOption("2026-07");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("No data");
  await page.locator("#forecast-month").selectOption("2026-06");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("106");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator(".forecast-legend-bin")).toHaveText([
    "0",
    "1–4",
    "5–9",
    "10+",
    "No prediction",
  ]);
  await page.getByRole("button", { name: "Clear this month’s data", exact: true }).click();
  await expect(page.locator("#forecast-reported-cases")).toHaveText("0");
  await expect(page.locator("#forecast-reported-coverage")).toContainText("1 / 2");
});

test("forecast SHAP uses the main map labels, bars, and readable value size", async ({ page }) => {
  await page.route("**/api/predict-forecast", (route) =>
    route.fulfill({
      json: {
        predicted_cases: 6.75,
        weighted: true,
        shap_top5: [
          { feature: "current_human_count", value: 9.878 },
          { feature: "tcc", value: -4.703 },
        ],
      },
    }),
  );
  await openForecast(page);
  await fillForecast(page);
  await predict(page);
  const chart = page.locator("#forecast-shap");
  await expect(chart.locator(".shap-row").first()).toContainText("Current human cases");
  await expect(chart.locator(".shap-row").nth(1)).toContainText("Cloud cover");
  await expect(chart.locator(".shap-track")).toHaveCount(2);
  await expect(chart.locator(".shap-row strong").first()).toHaveCSS("font-size", "12px");
});

test("country prediction colors use the national thresholds", async ({ page }) => {
  let prediction = 0;
  await page.route("**/api/predict-country", (route) =>
    route.fulfill({
      json: {
        predicted_cases: prediction,
        weighted: true,
        forecast_month: "2026-07",
        regions: [
          {
            nuts_id: "ITI44",
            nuts_name: "Latina",
            current_human_count: 12,
            human_count_lag_12: 8,
            predicted_cases: prediction,
            clipped_to_zero: false,
          },
        ],
      },
    }),
  );
  await openCountry(page);
  await uploadCountry(page);
  for (const [value, level] of [
    [0, "zero"],
    [9.9, "zero"],
    [10, "few"],
    [49.9, "few"],
    [50, "some"],
    [99.9, "some"],
    [100, "most"],
  ]) {
    prediction = value;
    await page.locator("#forecast-country-submit").click();
    await expect(page.locator("#forecast-result-cases")).toHaveText(String(value));
    await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
      "data-case-level",
      level,
    );
  }
});

test("draft case counts do not treat blank or invalid values as zero", async ({ page }) => {
  const counts = await page.evaluate(async () => {
    const { caseCount } = await import("./forecast/forecast-drafts.js");
    return ["", "   ", null, true, -1, 1.5, "0", 0, "12"].map(caseCount);
  });
  expect(counts).toEqual([null, null, null, null, null, null, 0, 0, 12]);
});

test("forecast periods handle year boundaries and reject invalid months", async ({ page }) => {
  const periods = await page.evaluate(async () => {
    const { ForecastPeriods } = await import("./forecast/forecast-periods.js");
    return [
      ForecastPeriods.from("2025-12", 2),
      ForecastPeriods.from("2024-01", 1),
      ForecastPeriods.from("2026-13", 1),
      ForecastPeriods.from("2026-02", 4),
    ];
  });
  expect(periods[0]).toMatchObject({ targetMonth: "2026-02", historyMonth: "2025-02" });
  expect(periods[1]).toMatchObject({ targetMonth: "2024-02", historyMonth: "2023-02" });
  expect(periods.slice(2)).toEqual([null, null]);
});

test("editing one region does not rewrite unchanged map regions", async ({ page }) => {
  await openForecast(page);
  await fillForecast(page, "ITI44", "2026-06", "1", "0");
  await page.evaluate(() => {
    const other = document.querySelector('[data-forecast-area="FR101"]');
    window.unchangedAreaMutations = [];
    window.areaObserver = new MutationObserver((records) =>
      window.unchangedAreaMutations.push(...records),
    );
    window.areaObserver.observe(other, {
      attributes: true,
      childList: true,
      subtree: true,
      characterData: true,
    });
  });
  await page.locator("#forecast-current-cases").fill("12");
  await expect(page.locator("#forecast-entry-count")).toContainText("1 area completed");
  expect(await page.evaluate(() => window.unchangedAreaMutations.length)).toBe(0);
});

test("invalid country responses do not overwrite regional drafts", async ({ page }) => {
  await page.route("**/api/predict-country", (route) =>
    route.fulfill({
      json: {
        predicted_cases: 5,
        regions: [
          { nuts_id: "FR101", current_human_count: 12, human_count_lag_12: 8, predicted_cases: 5 },
        ],
      },
    }),
  );
  await openCountry(page);
  await uploadCountry(page);
  await page.locator("#forecast-country-submit").click();
  await expect(page.locator("#forecast-error")).toHaveText(
    "The server returned invalid or incomplete regional predictions.",
  );
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
});

test("country responses require one valid prediction for every expected region", async ({
  page,
}) => {
  const results = await page.evaluate(async () => {
    const { hasValidCountryRegions } = await import("./forecast/forecast-drafts.js");
    const row = (nuts_id) => ({
      nuts_id,
      current_human_count: 0,
      human_count_lag_12: 1,
      predicted_cases: 0.5,
    });
    const ids = ["A", "B"];
    return [
      hasValidCountryRegions([row("A"), row("B")], ids),
      hasValidCountryRegions([row("A")], ids),
      hasValidCountryRegions([row("A"), row("A")], ids),
      hasValidCountryRegions([row("A"), row("C")], ids),
      hasValidCountryRegions([row("A"), { ...row("B"), predicted_cases: -1 }], ids),
      hasValidCountryRegions([row("A"), { ...row("B"), current_human_count: "" }], ids),
    ];
  });
  expect(results).toEqual([true, false, false, false, false, false]);
});

test("country CSV safely preserves names with accents, commas, and quotes", async ({ page }) => {
  const text = await page.evaluate(async () => {
    const { countryDraftCsv } = await import("./forecast/forecast-drafts.js");
    return countryDraftCsv({
      country: "XX",
      ids: ["XX001"],
      month: "2026-06",
      periods: { targetMonth: "2026-07", historyMonth: "2025-07" },
      getRegionDraft: () => ({ current_human_count: "0", histories: { 1: "8" } }),
      regionNames: new Map([["XX001", 'Côte, "Nord"']]),
      horizon: "1",
    });
  });
  expect(text).toContain('\ufeff"country_code"');
  expect(text).toContain('"XX","XX001","Côte, ""Nord""","2026-06","2026-07","2025-07","0","8"');
});

test("forecast displays a helpful message for a non-JSON server error", async ({ page }) => {
  await page.route("**/api/predict-forecast", (route) =>
    route.fulfill({ status: 503, contentType: "text/html", body: "Server unavailable" }),
  );
  await openForecast(page);
  await fillForecast(page);
  await page.locator("#forecast-submit").click();
  await expect(page.locator("#forecast-error")).toHaveText("Prediction failed. Please try again.");
  await expect(page.locator("#forecast-result")).toBeHidden();
});
