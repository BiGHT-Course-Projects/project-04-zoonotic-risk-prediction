const { test, expect } = require("./fixtures");

async function openForecast(page) {
  await page.locator("#forecast-view-button").click();
  await expect(page.locator("#forecast-map-message")).toBeHidden();
}

async function fillCaseHistory(page, current = "12", previous = "8") {
  await page.locator("#forecast-month").fill("2026-06");
  await page.locator("#forecast-horizon").selectOption("3");
  await fillCaseHistoryForCurrentMonth(page, current, previous);
}

async function fillCaseHistoryForCurrentMonth(page, current, previous) {
  await page.locator("#forecast-current-cases").fill(current);
  await page.locator("#forecast-history-cases").fill(previous);
}

test("country map selection opens the missing-case-data form", async ({ page }) => {
  await openForecast(page);
  await expect(page.locator("#forecast-month")).toBeEnabled();
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await expect(page.locator(".forecast-demo-note")).toContainText("not connected yet");
  await expect(page.locator("#forecast-map .country-area")).toHaveCount(2);
  await page.getByRole("button", { name: "Select Italy", exact: true }).click();
  await expect(page.locator("#forecast-area-title")).toHaveText("Italy");
  await expect(page.locator("#forecast-area-description")).toHaveText("Whole-country case totals");
  await expect(page.locator("#forecast-area-select")).toHaveValue("IT");
  await expect(page.locator("#forecast-month")).toBeEnabled();
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await page.locator("#forecast-month").fill("2026-06");
  await expect(page.locator("#forecast-current-cases")).toBeEnabled();
  await expect(page.locator("#forecast-edit-period")).toHaveText("Editing June 2026 only");
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute("aria-pressed", "true");
});

test("forecast countries and regions use detailed geometry without a rectangular focus ring", async ({
  page,
}) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  const detailedPath = await page.locator('[data-raw-region="ITI44"]').getAttribute("d");
  await openForecast(page);
  const country = page.locator('[data-forecast-area="IT"]');
  await expect(country).toHaveAttribute("d", detailedPath);
  await country.click();
  await expect(country).toHaveCSS("outline-style", "none");
  await page.keyboard.press("Tab");
  await country.focus();
  await expect(country).toHaveCSS("outline-style", "none");
  await expect(country).toHaveCSS("stroke", "rgb(224, 248, 255)");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute("d", detailedPath);
});

test("regions have separate drafts and selection is available from the list or keyboard", async ({
  page,
}) => {
  await openForecast(page);
  await page.locator("#forecast-area-select").selectOption("IT");
  await fillCaseHistory(page, "12", "8");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await expect(page.locator("#forecast-map .region-area")).toHaveCount(2);
  await page.getByRole("button", { name: "Select Latina (ITI44)", exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#forecast-area-title")).toHaveText("Latina");
  await expect(page.locator("#forecast-area-description")).toHaveText("ITI44 · Italy");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await fillCaseHistory(page, "2", "1");
  await page.locator("#forecast-area-select").selectOption("FR101");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("2");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await expect(page.locator("#forecast-area-title")).toHaveText("Italy");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
});

test("case history is required, accepts zero, and uses the forecast month last year", async ({
  page,
}) => {
  await openForecast(page);
  await page.locator("#forecast-area-select").selectOption("IT");
  await page.locator("#forecast-month").fill("2026-06");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await expect(page.locator("#forecast-current-cases")).toBeFocused();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await fillCaseHistory(page, "0", "0");
  await expect(page.locator("#forecast-history-period")).toContainText("September 2025");
  await expect(page.locator("#forecast-current-cases")).toHaveAttribute(
    "name",
    "current_human_count",
  );
  await expect(page.locator("#forecast-history-cases")).toHaveAttribute(
    "name",
    "human_count_lag_12",
  );
  await page.locator("#forecast-history-cases").fill("");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await expect(page.locator("#forecast-history-cases")).toBeFocused();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-history-cases").fill("0");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await expect(page.locator("#forecast-result")).toBeVisible();
  await expect(page.locator("#forecast-result-period")).toHaveText("Italy · September 2026");
  await expect(page.locator("#forecast-entry-count")).toHaveText("1 area completed · June 2026");
  await page.locator("#forecast-current-cases").fill("-1");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await expect(page.locator("#forecast-current-cases")).toBeFocused();
  await expect(page.locator("#forecast-result")).toBeHidden();
});

test("monthly drafts restore independently and changing horizon clears only its history", async ({
  page,
}) => {
  await openForecast(page);
  await page.locator("#forecast-area-select").selectOption("IT");
  await fillCaseHistory(page);
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("");
  await expect(page.locator("#forecast-history-period")).toContainText("July 2025");
  await page.locator("#forecast-history-cases").fill("5");
  await page.locator("#forecast-month").fill("2026-07");
  await page.locator("#forecast-current-cases").focus();
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("");
  await expect(page.locator("#forecast-history-period")).toContainText("August 2025");
  await expect(page.locator("#forecast-entry-count")).toHaveText("0 areas completed · July 2026");
  await expect(page.locator("#forecast-edit-period")).toHaveText("Editing July 2026 only");
  await fillCaseHistoryForCurrentMonth(page, "60", "9");
  await page.locator("#forecast-month").fill("2026-06");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("5");
  await expect(page.locator("#forecast-horizon")).toHaveValue("1");
  await page.getByRole("button", { name: "Clear this month’s data", exact: true }).click();
  await expect(page.locator("#forecast-month")).toHaveValue("2026-06");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("60");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("9");
  await page.locator("#forecast-month").fill("");
  await expect(page.locator("#forecast-current-cases")).toBeDisabled();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("60");
});

test("months ahead sits beside the observation month and stays fixed across area changes", async ({
  page,
}) => {
  await openForecast(page);
  const horizon = page.getByRole("combobox", { name: "Months ahead", exact: true });
  await expect(horizon).toBeEnabled();
  await expect(page.locator(".forecast-panel #forecast-horizon")).toHaveCount(0);
  const monthBox = await page.locator("#forecast-month").boundingBox();
  const horizonBox = await horizon.boundingBox();
  expect(Math.abs(monthBox.y - horizonBox.y)).toBeLessThan(1);
  expect(horizonBox.x).toBeGreaterThanOrEqual(monthBox.x + monthBox.width);
  await horizon.selectOption("3");
  await page.locator("#forecast-month").fill("2026-06");
  await page.locator("#forecast-area-select").selectOption("IT");
  await fillCaseHistoryForCurrentMonth(page, "12", "8");
  await page.locator("#forecast-area-select").selectOption("FR");
  await expect(horizon).toHaveValue("3");
  await fillCaseHistoryForCurrentMonth(page, "3", "2");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(horizon).toHaveValue("3");
  await expect(page.locator("#forecast-history-period")).toContainText("September 2025");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await page.locator("#forecast-month").fill("2026-07");
  await expect(horizon).toHaveValue("3");
  await expect(page.locator("#forecast-history-period")).toContainText("October 2025");
  await page.getByRole("button", { name: "Clear this month’s data", exact: true }).click();
  await expect(horizon).toHaveValue("3");
  await expect(page.locator("#forecast-month")).toHaveValue("2026-07");
});

test("changing the shared horizon updates every area's comparison data without reusing counts", async ({
  page,
}) => {
  await openForecast(page);
  await page.locator("#forecast-area-select").selectOption("IT");
  await fillCaseHistory(page, "12", "8");
  await page.locator("#forecast-area-select").selectOption("FR");
  await fillCaseHistoryForCurrentMonth(page, "3", "2");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator("#forecast-current-cases")).toHaveValue("3");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("");
  await expect(page.locator("#forecast-entry-count")).toHaveText("0 areas completed · June 2026");
  await page.locator("#forecast-history-cases").fill("4");
  await expect(page.locator("#forecast-entry-count")).toHaveText("1 area completed · June 2026");
  await page.locator("#forecast-area-select").selectOption("IT");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("");
  await page.locator("#forecast-history-cases").fill("5");
  await page.locator("#forecast-horizon").selectOption("3");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("8");
  await expect(page.locator("#forecast-entry-count")).toHaveText("2 areas completed · June 2026");
  await page.locator("#forecast-area-select").selectOption("FR");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("2");
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("4");
});

test("clearing one area preserves other drafts and no case data is submitted", async ({ page }) => {
  let submissions = 0;
  page.on("request", (request) => {
    if (request.method() !== "GET") submissions++;
  });
  await openForecast(page);
  await page.locator("#forecast-area-select").selectOption("IT");
  await fillCaseHistory(page);
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-area-select").selectOption("FR");
  await fillCaseHistory(page, "3", "2");
  await page.getByRole("button", { name: "Clear this month’s data", exact: true }).click();
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await expect(page.locator("#forecast-history-cases")).toHaveValue("");
  await expect(page.locator("#forecast-entry-count")).toHaveText("1 area completed · June 2026");
  await page.locator("#forecast-area-select").selectOption("IT");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("12");
  await expect(page.locator("#forecast-result")).toBeVisible();
  expect(submissions).toBe(0);
});

test("predicted regions keep their map status and restore their result without predicting again", async ({
  page,
}) => {
  await openForecast(page);
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await fillCaseHistory(page);
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  const latina = page.locator('[data-forecast-area="ITI44"]');
  await expect(latina).toHaveAttribute("data-forecast-status", "predicted");
  await page.locator("#forecast-area-select").selectOption("FR101");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(latina).toHaveAttribute("data-forecast-status", "predicted");
  await expect(latina).toHaveCSS("stroke", "rgb(157, 207, 224)");
  await fillCaseHistoryForCurrentMonth(page, "3", "2");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-result")).toBeVisible();
  await expect(page.locator("#forecast-result-period")).toHaveText("Latina · September 2026");
  await expect(page.locator("#forecast-result-cases")).toHaveText("12");
  await latina.click();
  await expect(page.locator("#forecast-result")).toBeVisible();
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await expect(page.locator("#forecast-result")).toBeVisible();
  await page.locator("#location-view-button").click();
  await page.locator("#forecast-view-button").click();
  await expect(page.locator("#forecast-result")).toBeVisible();
  await page.locator("#forecast-current-cases").fill("13");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(latina).toHaveAttribute("data-forecast-status", "not-predicted");
  await page.locator("#forecast-area-select").selectOption("FR101");
  await expect(page.locator("#forecast-result")).toBeVisible();
  await expect(page.locator("#forecast-result-period")).toHaveText("Paris · September 2026");
  await page.getByRole("button", { name: "Clear this month’s data", exact: true }).click();
  await expect(page.locator("#forecast-result")).toBeHidden();
  await expect(page.locator('[data-forecast-area="FR101"]')).toHaveAttribute(
    "data-forecast-status",
    "not-predicted",
  );
});

test("stored predictions follow their month and horizon and invalidate only when their inputs change", async ({
  page,
}) => {
  await openForecast(page);
  await page.locator("#forecast-area-select").selectOption("IT");
  await fillCaseHistory(page);
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-history-cases").fill("5");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await fillCaseHistoryForCurrentMonth(page, "6", "4");
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-month").fill("2026-06");
  await expect(page.locator("#forecast-result")).toBeVisible();
  await expect(page.locator("#forecast-result-period")).toHaveText("Italy · July 2026");
  await page.locator("#forecast-horizon").selectOption("3");
  await expect(page.locator("#forecast-result")).toBeVisible();
  await expect(page.locator("#forecast-result-period")).toHaveText("Italy · September 2026");
  await page.locator("#forecast-history-cases").fill("9");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-result")).toBeVisible();
  await page.getByRole("button", { name: "Preview forecast", exact: true }).click();
  await page.locator("#forecast-current-cases").fill("13");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-horizon").selectOption("3");
  await expect(page.locator("#forecast-result")).toBeHidden();
  await page.locator("#forecast-month").fill("2026-07");
  await page.locator("#forecast-horizon").selectOption("1");
  await expect(page.locator("#forecast-result")).toBeVisible();
  await expect(page.locator("#forecast-result-period")).toHaveText("Italy · August 2026");
});

test("map colors match the Europe case scale and missing data stays dark when selected", async ({
  page,
}) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  await openForecast(page);
  await page.locator("#forecast-month").fill("2026-06");
  const country = page.locator('[data-forecast-area="IT"]');
  const missingColor = await page
    .locator("#map-legend .missing > span")
    .evaluate((el) => getComputedStyle(el).backgroundColor);
  await country.click();
  await expect(country).toHaveCSS("fill", missingColor);
  for (const [count, level] of [
    [0, "zero"],
    [1, "few"],
    [5, "few"],
    [6, "some"],
    [20, "some"],
    [21, "many"],
    [50, "many"],
    [51, "most"],
  ]) {
    await page.locator("#forecast-current-cases").fill(String(count));
    const mainColor = await page
      .locator(`#map-legend .${level} > span`)
      .evaluate((el) => getComputedStyle(el).backgroundColor);
    await expect(country).toHaveAttribute("data-case-level", level);
    await expect(country).toHaveCSS("fill", mainColor);
  }
  await page.locator("#forecast-current-cases").fill("-1");
  await expect(country).toHaveCSS("fill", missingColor);
  await page.locator("#forecast-current-cases").fill("0");
  await expect(country).toHaveAttribute("data-case-level", "zero");
  await page.locator("#forecast-month").fill("2026-07");
  await expect(country).toHaveCSS("fill", missingColor);
  await page.locator("#forecast-month").fill("2026-06");
  await expect(country).toHaveAttribute("data-case-level", "zero");
  await expect(page.locator("#forecast-map-key")).toContainText("Reported cases");
  await expect(page.locator("#forecast-map-key")).toContainText("No data");
});

test("region colors, completion counts and edits are isolated by month and scope", async ({
  page,
}) => {
  await openForecast(page);
  await page.locator("#forecast-month").fill("2026-06");
  await page.getByRole("radio", { name: "NUTS3 region", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await fillCaseHistoryForCurrentMonth(page, "60", "8");
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute(
    "data-case-level",
    "most",
  );
  await page.locator("#forecast-month").fill("2026-07");
  await expect(page.locator('[data-forecast-area="ITI44"]')).toHaveAttribute(
    "data-case-level",
    "missing",
  );
  await fillCaseHistoryForCurrentMonth(page, "0", "0");
  await page.locator("#forecast-area-select").selectOption("FR101");
  await fillCaseHistoryForCurrentMonth(page, "2", "1");
  await expect(page.locator("#forecast-entry-count")).toHaveText("2 areas completed · July 2026");
  await page.locator("#forecast-month").fill("2026-06");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await expect(page.locator("#forecast-entry-count")).toHaveText("1 area completed · June 2026");
  await page.locator("#forecast-area-select").selectOption("ITI44");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("60");
  await page.getByRole("radio", { name: "Whole country", exact: true }).check();
  await page.locator("#forecast-area-select").selectOption("IT");
  await expect(page.locator("#forecast-current-cases")).toHaveValue("");
  await expect(page.locator("#forecast-entry-count")).toHaveText("0 areas completed · June 2026");
  await expect(page.locator('[data-forecast-area="IT"]')).toHaveAttribute(
    "data-case-level",
    "missing",
  );
});

test("forecast map failure can be retried without blocking navigation", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  const unavailable = (route) => route.fulfill({ status: 503 });
  await page.route("**/assets/map-data.json.gz", unavailable);
  // Reload so neither map can reuse the successful cached metadata request.
  await page.reload();
  await page.locator("#forecast-view-button").click();
  await expect(page.locator("#forecast-map-message-text")).toContainText("could not load");
  await expect(page.locator("#forecast-map-retry")).toBeVisible();
  await expect(page.locator("#forecast-area-select")).toBeDisabled();
  await page.locator("#location-view-button").click();
  await expect(page.locator("#location-title")).toBeVisible();
  await page.locator("#forecast-view-button").click();
  await expect(page.locator("#forecast-map-retry")).toBeVisible();
  await page.unroute("**/assets/map-data.json.gz", unavailable);
  await page.locator("#forecast-map-retry").click();
  await expect(page.locator("#forecast-map-message")).toBeHidden();
  await expect(page.locator("#forecast-area-select")).toBeEnabled();
});
