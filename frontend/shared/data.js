import { REQUEST_TIMEOUT_MS } from "../map/map-config.js";
// Use AbortController rather than AbortSignal.timeout for older browsers, and
// release the timer as soon as the response body has been read.
async function withTimeout(action) {
  const controller = new AbortController();
  let timedOut = false;
  const timeout = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, REQUEST_TIMEOUT_MS);
  try {
    return await action(controller.signal);
  } catch (error) {
    if (timedOut) throw new DOMException("The request timed out.", "TimeoutError");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

// Cache downloads across map views, and allow failed requests to be retried.
const mapDataRequests = new Map();
function loadMapData(path, collection) {
  if (mapDataRequests.has(path)) return mapDataRequests.get(path);
  const request = withTimeout(async (signal) => {
    const response = await fetch(path, { signal });
    if (!response.ok) throw new Error(`Map data unavailable (${response.status})`);
    const buffer = await response.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    // Some servers decompress gzip in transit; local static servers return its bytes.
    if (bytes[0] === 0x1f && bytes[1] === 0x8b && typeof DecompressionStream === "undefined") {
      throw new DOMException(
        "This browser cannot open compressed map data. Please update your browser.",
        "NotSupportedError",
      );
    }
    const data =
      bytes[0] === 0x1f && bytes[1] === 0x8b
        ? await new Response(
            new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip")),
          ).json()
        : JSON.parse(new TextDecoder().decode(buffer));
    if (!Array.isArray(data[collection])) throw new Error("Invalid map data");
    return data;
  }).catch((error) => {
    mapDataRequests.delete(path);
    throw error;
  });
  mapDataRequests.set(path, request);
  return request;
}

export const loadMapMetadata = () => loadMapData("assets/map-data.json.gz", "regions");
const staticMap = Boolean(document.querySelector('meta[name="map-snapshot"]'));
const phoneMap =
  staticMap && navigator.maxTouchPoints > 0 && Math.min(innerWidth, innerHeight) <= 600;
export const loadMapBoundaries = () =>
  loadMapData(
    staticMap
      ? `assets/pages/${phoneMap ? "boundaries-mobile-paths" : "boundaries"}.json.gz`
      : "assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson",
    "features",
  );
export const loadCountryBoundaries = () =>
  loadMapData("assets/country-boundaries-01m.geojson.gz", "features");

// API errors may be HTML or empty when a proxy or local server fails.
export async function readApiJSON(response, fallbackMessage) {
  let data;
  try {
    data = await response.json();
  } catch (error) {
    if (error.name === "AbortError" || error.name === "TimeoutError") throw error;
    throw new Error(response.ok ? "The server returned an invalid response." : fallbackMessage, {
      cause: error,
    });
  }
  if (!response.ok) {
    throw new Error(
      typeof data?.error === "string" && data.error.trim() ? data.error : fallbackMessage,
    );
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    throw new Error("The server returned an invalid response.");
  }
  return data;
}

/**
 * Fetch a local training API path and decode its JSON response.
 * @param {string} path API URL to request.
 * @returns {Promise<object>} Parsed JSON data.
 * @throws {Error} On HTTP, timeout, network or JSON decoding errors.
 */
export async function fetchTrainingJSON(path) {
  if (staticMap) {
    const manifest = await loadMapData("assets/pages/runs.json.gz", "runs");
    if (path === "/api/runs") return manifest;
    const params = new URL(path, location.href).searchParams;
    const id = params.get("id");
    if (!Object.hasOwn(manifest.defaults, id)) throw new Error("Unknown saved run");
    const year = Number(params.get("year") || manifest.defaults[id].year);
    const month = Number(
      params.get("month") || (params.has("year") ? 0 : manifest.defaults[id].month),
    );
    const data = await loadMapData(`assets/pages/${id}/${year}.json.gz`, "rows");
    return {
      ...data,
      rows: month ? data.rows.filter((row) => row.month === month) : data.rows,
      period: { year, month: month || null },
    };
  }
  return withTimeout(async (signal) => {
    const response = await fetch(path, { cache: "no-store", signal });
    return readApiJSON(
      response,
      "Training data unavailable. Start the map with scripts/serve_ui.py.",
    );
  });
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
