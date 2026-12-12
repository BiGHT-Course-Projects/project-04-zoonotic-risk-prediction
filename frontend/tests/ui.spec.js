const { test, expect, species, completeLocation } = require("./fixtures");
const modelFeatures = require("./model-features.json");

test("navigation stays above map controls and preserves location inputs", async ({ page }) => {
  await expect(page.locator("#startup-screen")).toBeHidden();
  const nav = page.locator(".workspace-nav");
  const original = await nav.boundingBox();
  const controls = await page.locator("#map-options").boundingBox();
  expect(controls.y).toBeGreaterThan(original.y + original.height);
  for (const view of ["location", "forecast", "map", "location"]) {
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
  await expect(page.locator("#location-view-button")).toHaveText("Other location");
  await expect(page.locator("#forecast-title")).toHaveText("Forecast with your data");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    page.viewportSize().width,
  );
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
  await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
  await expect(page.locator("#location-country")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
});

test("one missing field blocks a preview and editing clears the result", async ({ page }) => {
  await completeLocation(page);
  await page.locator("#feature-sp").fill("");
  await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
  await expect(page.locator("#feature-sp")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await page.locator("#feature-sp").fill("1013");
  await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
  await expect(page.locator("#preview-cases")).toHaveText("12");
  await expect(page.locator("#preview-risk-label")).toHaveText("Moderate · example");
  await expect(page.locator("#preview-period")).toHaveText("March 2027 · 3 months ahead");
  await expect(page.locator("#location-history-period")).toContainText(
    "Historical cases: March 2026",
  );
  await page.locator("#feature-sp").fill("1012");
  await expect(page.locator("#preview-cases")).toHaveText("—");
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
    await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
    await expect(count).toBeFocused();
    await expect(page.locator("#preview-cases")).toHaveText("—");
    await count.fill("1.5");
    await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
    await expect(page.locator("#preview-cases")).toHaveText("—");
    await count.fill("2");
    await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
    await expect(page.locator("#preview-cases")).toHaveText("12");
    await status.selectOption("0");
    await expect(count).toHaveValue("0");
    await expect(count).not.toBeEditable();
  }
});

test("whitespace and out-of-range values are rejected", async ({ page }) => {
  await completeLocation(page);
  await page.locator("#location-country").fill("   ");
  await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
  await expect(page.locator("#location-country")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await page.locator("#location-country").fill("Tanzania");
  await page.locator("#feature-tcc").fill("101");
  await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
  await expect(page.locator("#feature-tcc")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
  await page.locator("#feature-tcc").fill("40");
  await page.locator("#location-month").fill("10000-01");
  await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
  await expect(page.locator("#location-month")).toBeFocused();
  await expect(page.locator("#preview-cases")).toHaveText("—");
});

test("reset clears the result, location summary, selections, and automatic counts", async ({
  page,
}) => {
  await completeLocation(page);
  await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
  await expect(page.locator("#preview-cases")).toHaveText("12");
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
  await expect(page.locator("#year-select")).toBeFocused();
  const calendarOutline = await page.locator(".year-control").evaluate((el) => {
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
    await page.locator("#forecast-area-select").selectOption("IT");
    await expect(page.locator("#forecast-area-title")).toHaveText("Italy");
    await completeLocation(page);
    await page.getByRole("button", { name: "Preview prediction", exact: true }).click();
    await expect(page.locator("#preview-cases")).toHaveText("12");
  });
});
