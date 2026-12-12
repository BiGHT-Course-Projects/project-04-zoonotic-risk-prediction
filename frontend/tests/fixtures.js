const { test: base, expect } = require("@playwright/test");

// Small deterministic responses exercise the real map loader without datasets,
// training artifacts, external fonts, or a Python modeling environment.
const regions = [
  { id: "ITI44", name: "Latina", country: "IT", countryName: "Italy", coordinates: [12.9, 41.5] },
  { id: "FR101", name: "Paris", country: "FR", countryName: "France", coordinates: [2.3, 48.8] },
];

const mapRegions = regions.map((region) => {
  const [longitude, latitude] = region.coordinates;
  const x = (650 * longitude * Math.PI) / 180;
  const y = -650 * Math.log(Math.tan(Math.PI / 4 + (latitude * Math.PI) / 360));
  return { ...region, path: `M${x},${y}h10v-10h-10Z` };
});

const detailedBoundaries = {
  type: "FeatureCollection",
  features: regions.map(({ id, name, country, countryName, coordinates: [x, y] }) => ({
    type: "Feature",
    properties: { NUTS_ID: id, NUTS_NAME: name, CNTR_CODE: country, NAME_ENGL: countryName },
    geometry: {
      type: "Polygon",
      coordinates: [
        [
          [x, y],
          [x + 0.2, y],
          [x + 0.2, y + 0.2],
          [x, y + 0.2],
          [x, y],
        ],
      ],
    },
  })),
};
const detailedCountries = {
  type: "FeatureCollection",
  features: detailedBoundaries.features.map((feature) => ({
    ...feature,
    properties: {
      CNTR_CODE: feature.properties.CNTR_CODE,
      NAME_ENGL: feature.properties.NAME_ENGL,
    },
  })),
};

const test = base.extend({
  mapAvailable: [true, { option: true }],
  page: async ({ page, mapAvailable }, use) => {
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.route("https://fonts.googleapis.com/**", (route) => route.abort());
    await page.route("https://fonts.gstatic.com/**", (route) => route.abort());
    await page.route("**/api/runs", (route) =>
      route.fulfill({
        json: { runs: mapAvailable ? ["2026-11-11/14-29-56"] : [] },
      }),
    );
    await page.route("**/api/run?*", (route) =>
      route.fulfill({
        json: {
          model: "Test model",
          rows: regions.map((region, index) => ({
            nuts_id: region.id,
            year: 2025,
            target: 3 - index,
            predicted_cases: 4 - index,
            risk_score: 0.4 - index * 0.2,
            partition: "test",
          })),
        },
      }),
    );
    await page.route("**/assets/map-data.json.gz", (route) =>
      route.fulfill({ json: { regions: mapRegions, countries: mapRegions } }),
    );
    await page.route("**/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson", (route) =>
      route.fulfill({ json: detailedBoundaries }),
    );
    await page.route("**/assets/country-boundaries-01m.geojson.gz", (route) =>
      route.fulfill({ json: detailedCountries }),
    );
    await page.goto("/");
    await use(page);
    expect(errors).toEqual([]);
  },
});

const species = ["corvus_cornix", "pica_pica", "turdus_merula", "culex_pipiens", "culex_modestus"];

async function completeLocation(page) {
  await page.locator("#location-view-button").click();
  await page.locator("#location-country").fill("Tanzania");
  await page.locator("#location-region").fill("Dar es Salaam");
  await page.locator("#location-month").fill("2026-12");
  await page.locator("#location-horizon").selectOption("3");
  const values = {
    current_human_count: "12",
    human_count_lag_12: "8",
    t2m: "25",
    d2m: "18",
    tp: "3.5",
    si10: "2.5",
    swvl1: "0.25",
    swvl2: "0.30",
    e: "-2.5",
    ro: "0.5",
    tcc: "40",
    sp: "1013",
    population_density: "250",
    gdp_per_capita: "2500",
    population_less_15y: "45000",
    population_15_64y: "120000",
    population_over_65y: "15000",
  };
  for (const [name, value] of Object.entries(values)) {
    await page.locator(`#feature-${name}`).fill(value);
  }
  await page.locator("#feature-urban_rural_classification").selectOption("1");
  for (const name of species) {
    await page.locator(`#feature-${name}_observed_present_lag1`).selectOption("0");
  }
}

module.exports = { test, expect, species, completeLocation };
