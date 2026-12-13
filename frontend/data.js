"use strict";

// Cache downloads across map views, and allow failed requests to be retried.
const mapDataRequests = new Map();
function loadMapData(path, collection) {
  if (mapDataRequests.has(path)) return mapDataRequests.get(path);
  const request = (async () => {
    const response = await fetch(path, {
      signal: AbortSignal.timeout(60000),
    });
    if (!response.ok) throw new Error(`Map data unavailable (${response.status})`);
    const buffer = await response.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    const data =
      bytes[0] === 0x1f && bytes[1] === 0x8b
        ? await new Response(
            new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip")),
          ).json()
        : JSON.parse(new TextDecoder().decode(buffer));
    if (!Array.isArray(data[collection])) throw new Error("Invalid map data");
    return data;
  })().catch((error) => {
    mapDataRequests.delete(path);
    throw error;
  });
  mapDataRequests.set(path, request);
  return request;
}

const loadMapMetadata = () => loadMapData("assets/map-data.json.gz", "regions");
const loadMapBoundaries = () =>
  loadMapData("assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson", "features");
const loadCountryBoundaries = () =>
  loadMapData("assets/country-boundaries-01m.geojson.gz", "features");

async function fetchTrainingJSON(path) {
  const response = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(60000) });
  if (!response.ok)
    throw new Error("Training data unavailable. Start the map with scripts/serve_ui.py.");
  return response.json();
}
async function loadTrainingRun(id, period = null) {
  const query = new URLSearchParams({ id });
  if (period) {
    query.set("year", period.year);
    if (period.month != null) query.set("month", period.month);
  }
  const data = await fetchTrainingJSON(`/api/run?${query}`);
  const output = {},
    historical = {};
  const available = new Map();
  for (const row of data.rows) {
    // Clamp only the UI copy; saved predictions and evaluation values stay unchanged.
    if (row.predicted_cases != null) row.predicted_cases = Math.max(0, row.predicted_cases);
    row.interval_clipped = row.prediction_lower < 0 || row.prediction_upper < 0;
    if (row.prediction_lower != null) row.prediction_lower = Math.max(0, row.prediction_lower);
    if (row.prediction_upper != null) row.prediction_upper = Math.max(0, row.prediction_upper);
    const key =
      row.month == null ? String(row.year) : `${row.year}-${String(row.month).padStart(2, "0")}`;
    output[key] ??= {};
    output[key][row.nuts_id] = row;
    if (row.target != null) {
      historical[key] ??= {};
      historical[key][row.nuts_id] = row.target;
    }
    const previous = available.get(key);
    available.set(key, {
      year: row.year,
      month: row.month,
      partition: row.partition,
      has_target: previous?.has_target || row.target != null,
      has_prediction:
        previous?.has_prediction || row.predicted_cases != null || row.risk_score != null,
    });
  }
  return {
    output,
    historical,
    model: data.model,
    weighted: data.weighted ?? false,
    predictionInterval: data.prediction_interval ?? null,
    shapGlobal: data.shap_summary?.features ?? [],
    runId: id,
    periods: data.periods || [...available.values()],
    ...(data.period ? { year: data.period.year, month: data.period.month } : {}),
  };
}
