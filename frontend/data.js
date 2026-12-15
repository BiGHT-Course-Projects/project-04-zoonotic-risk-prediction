import { REQUEST_TIMEOUT_MS } from "./map-config.js";
// Cache downloads across map views, and allow failed requests to be retried.
const mapDataRequests = new Map();
function loadMapData(path, collection) {
  if (mapDataRequests.has(path)) return mapDataRequests.get(path);
  const request = (async () => {
    const response = await fetch(path, {
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`Map data unavailable (${response.status})`);
    const buffer = await response.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    // Some servers decompress gzip in transit; local static servers return its bytes.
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

export const loadMapMetadata = () => loadMapData("assets/map-data.json.gz", "regions");
export const loadMapBoundaries = () =>
  loadMapData("assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson", "features");
export const loadCountryBoundaries = () =>
  loadMapData("assets/country-boundaries-01m.geojson.gz", "features");

/**
 * Fetch a local training API path and decode its JSON response.
 * @param {string} path API URL to request.
 * @returns {Promise<object>} Parsed JSON data.
 * @throws {Error} On HTTP, timeout, network or JSON decoding errors.
 */
export async function fetchTrainingJSON(path) {
  const response = await fetch(path, {
    cache: "no-store",
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok)
    throw new Error("Training data unavailable. Start the map with scripts/serve_ui.py.");
  return response.json();
}
/**
 * Load saved predictions for a run and optional year/month, without running a model.
 * @param {string} id Saved training run identifier.
 * @param {{year: number, month?: number}|null} period Optional period filter.
 * @returns {Promise<object>} Per-period output and observed counts, model metadata,
 *   available periods, quantile interval source and saved SHAP summaries.
 */
export async function loadTrainingRun(id, period = null) {
  const query = new URLSearchParams({ id });
  if (period) {
    query.set("year", period.year);
    if (period.month != null) query.set("month", period.month);
  }
  const data = await fetchTrainingJSON(`/api/run?${query}`);
  const output = {},
    observed = {};
  const available = new Map();
  for (const { target, ...prediction } of data.rows) {
    // The API uses the training column name; UI state consistently calls it observed.
    const row = { ...prediction, observed: target ?? null };
    // Clamp only the UI copy; saved predictions and evaluation values stay unchanged.
    if (row.predicted_cases != null) row.predicted_cases = Math.max(0, row.predicted_cases);
    row.interval_clipped = row.prediction_lower < 0 || row.prediction_upper < 0;
    if (row.prediction_lower != null) row.prediction_lower = Math.max(0, row.prediction_lower);
    if (row.prediction_upper != null) row.prediction_upper = Math.max(0, row.prediction_upper);
    const key =
      row.month == null ? String(row.year) : `${row.year}-${String(row.month).padStart(2, "0")}`;
    output[key] ??= {};
    output[key][row.nuts_id] = row;
    if (row.observed != null) {
      observed[key] ??= {};
      observed[key][row.nuts_id] = row.observed;
    }
    const previous = available.get(key);
    available.set(key, {
      year: row.year,
      month: row.month,
      partition: row.partition,
      has_target: previous?.has_target || row.observed != null,
      has_prediction:
        previous?.has_prediction || row.predicted_cases != null || row.risk_score != null,
    });
  }
  return {
    output,
    observed,
    model: data.model,
    weighted: data.weighted ?? false,
    predictionInterval: data.prediction_interval ?? null,
    shapGlobal: data.shap_summary?.features ?? [],
    runId: id,
    horizon: data.horizon ?? 1,
    periods: data.periods || [...available.values()],
    ...(data.period ? { year: data.period.year, month: data.period.month } : {}),
  };
}
