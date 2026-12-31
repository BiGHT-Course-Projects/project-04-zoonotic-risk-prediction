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
  await page.locator("#forecast-month").fill(month);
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
  await expect(page.locator("#forecast-month")).toHaveAttribute("min", "2026-06");
  await expect(page.locator("#forecast-month")).toHaveAttribute("max", "2026-10");
  await expect(page.locator("#forecast-data-note")).toContainText("saved public features");
  await expect(page.locator('#forecast-horizon option[value="2"]')).toBeDisabled();
  await expect(page.locator('#forecast-horizon option[value="3"]')).toBeDisabled();
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await fillForecast(page);
  await expect(page.locator("#forecast-history-period")).toContainText("July 2025");
  await expect(page.locator("#forecast-submit")).toBeEnabled();
  await page.locator("#forecast-month").fill("2026-08");
  await expect(page.locator("#forecast-submit")).toBeDisabled();
  await expect(page.locator("#forecast-form-hint")).toContainText(
    "unavailable for this observation month",
  );
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("IT");
  await expect(page.locator("#forecast-submit")).toBeDisabled();
  await expect(page.locator("#forecast-form-hint")).toContainText(
    "unavailable for this observation month",
  );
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
  await page.locator("#forecast-month").fill("2026-06");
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
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await expect(page.locator("#forecast-history-period")).toContainText("August 2025");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-current-cases").fill("9");
  await page.locator("#forecast-history-cases").fill("4");
  await predict(page);
  await page.locator("#forecast-month").fill("2026-06");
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
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("9");
  await expect(page.locator("#forecast-result")).toBeVisible();
});

test("map colors and completion counts describe entered cases independently of predictions", async ({
  page,
}) => {
  await openForecast(page);
  await fillForecast(page, "ITI44", "2026-06", "0", "0");
  const region = page.locator('[data-forecast-area="ITI44"]');
  for (const [count, level] of [
    [0, "zero"],
    [1, "few"],
    [4, "few"],
    [5, "some"],
    [10, "most"],
    [11, "most"],
  ]) {
    await page.locator("#forecast-current-cases").fill(String(count));
    const color = await page
      .locator(`#map-legend .${level} > span`)
      .evaluate((el) => getComputedStyle(el).backgroundColor);
    await expect(region).toHaveAttribute("data-case-level", level);
    await expect(region).toHaveCSS("fill", color);
  }
  await predict(page);
  await expect(region).toHaveAttribute("data-case-level", "most");
  await expect(page.locator("#forecast-entry-count")).toHaveText("1 area completed · June 2026");
  await page.locator("#forecast-month").fill("2026-07");
  await expect(region).toHaveAttribute("data-case-level", "missing");
  await expect(page.locator("#forecast-entry-count")).toHaveText("0 areas completed · July 2026");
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
  await page.locator("#forecast-month").fill("2026-06");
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
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-result-cases")).toHaveText("7.25");
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute(
    "data-forecast-status",
    "predicted",
  );
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    page.viewportSize().width,
  );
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
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator("#forecast-country-submit")).toBeDisabled();
  await page.locator("#forecast-month").fill("2026-06");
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
  await page.locator("#forecast-month").fill("2026-07");
  release();
  await finished;
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-month").fill("2026-06");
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
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await page.locator("#forecast-current-cases").fill("90");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("110");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
    "data-case-level",
    "most",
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

test("manual regional entries sum by country and month and country colors use ten times the cutoffs", async ({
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
  for (const [value, level] of [
    [0, "zero"],
    [5, "zero"],
    [9, "zero"],
    [10, "few"],
    [49, "few"],
    [50, "some"],
    [99, "some"],
    [100, "most"],
    [106, "most"],
  ]) {
    await page.locator("#forecast-current-cases").fill(String(value));
    await page.getByRole("radio", { name: "Whole country", exact: true }).check();
    await expect(page.locator("#forecast-reported-cases")).toHaveText(String(value));
    await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
      "data-case-level",
      level,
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
    "No data",
  ]);
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("No data");
  await page.locator("#forecast-month").fill("2026-06");
  await expect(page.locator("#forecast-reported-cases")).toHaveText("106");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator(".forecast-legend-bin")).toHaveText([
    "0",
    "1–4",
    "5–9",
    "10+",
    "No data",
  ]);
  await page.getByRole("button", { name: "Clear this month’s data", exact: true }).click();
  await expect(page.locator("#forecast-reported-cases")).toHaveText("0");
  await expect(page.locator("#forecast-reported-coverage")).toContainText("1 / 2");
});
