const { test: base, expect } = require("@playwright/test");

// Small deterministic responses exercise the real map loader without datasets,
// training artifacts, external fonts, or a Python modeling environment.
const regions = [
  { id: "ITI44", name: "Latina", country: "IT", countryName: "Italy", coordinates: [12.9, 41.5] },
  { id: "FR101", name: "Paris", country: "FR", countryName: "France", coordinates: [2.3, 48.8] },
];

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
    await page.route("**/api/predict-location", (route) =>
      route.fulfill({
        json: {
          predicted_cases: 6.5,
          prediction_interval: { lower: 1, upper: 9 },
          model: "XGBoost",
          weighted: true,
          horizon: 1,
          forecast_month: "2027-01",
          clipped_to_zero: false,
        },
      }),
    );
    await page.route("**/api/forecast-options", (route) =>
      route.fulfill({
        json: {
          observation_months: ["2026-06", "2026-07", "2026-10"],
          region_ids: ["ITI44", "FR101"],
          country_regions: { IT: ["ITI44"], FR: ["FR101"] },
          feature_source: "features-test.parquet",
          horizon: 1,
        },
      }),
    );
    await page.route("**/api/predict-forecast", (route) => {
      const payload = route.request().postDataJSON();
      return route.fulfill({
        json: {
          predicted_cases: 6.75,
          prediction_interval: { lower: 2, upper: 10 },
          model: "XGBoost",
          weighted: true,
          horizon: 1,
          forecast_month: payload.observation_month === "2026-06" ? "2026-07" : "2026-08",
          nuts_id: payload.nuts_id,
          clipped_to_zero: false,
          feature_source: "features-test.parquet",
        },
      });
    });
    await page.route("**/api/forecast-template?*", (route) => {
      const query = new URL(route.request().url()).searchParams;
      const country = query.get("country");
      const month = query.get("observation_month");
      const region = country === "IT" ? regions[0] : regions[1];
      return route.fulfill({
        contentType: "text/csv; charset=utf-8",
        body: `\ufeffcountry_code,nuts_id,nuts_name,observation_month,forecast_month,history_month,current_human_count,human_count_lag_12\r\n${country},${region.id},${region.name},${month},2026-07,2025-07,,\r\n`,
      });
    });
    await page.route("**/api/predict-country", (route) => {
      const payload = route.request().postDataJSON();
      const region = payload.country_code === "IT" ? regions[0] : regions[1];
      return route.fulfill({
        json: {
          scope: "country",
          country_code: payload.country_code,
          predicted_cases: 7.25,
          weighted: true,
          forecast_month: "2026-07",
          region_count: 1,
          regions: [
            {
              nuts_id: region.id,
              nuts_name: region.name,
              current_human_count: 12,
              human_count_lag_12: 8,
              predicted_cases: 7.25,
              prediction_interval: { lower: 3, upper: 11 },
              raw_prediction: 7.25,
              clipped_to_zero: false,
              shap_top5: [{ feature: "tcc", value: -1.25 }],
            },
          ],
        },
      });
    });
    await page.route("**/assets/map-data.json.gz", (route) =>
      route.fulfill({
        json: { regions: regions.map(({ id, name, countryName }) => ({ id, name, countryName })) },
      }),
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
  await page.locator("#location-year").fill("2026");
  await page.locator("#location-month-select").selectOption("12");
  await page.locator("#location-horizon").selectOption("1");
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
