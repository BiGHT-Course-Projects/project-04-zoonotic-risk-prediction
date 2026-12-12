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
async function loadTrainingRun(id) {
  const data = await fetchTrainingJSON(`/api/run?id=${encodeURIComponent(id)}`);
  const output = {},
    historical = {};
  for (const row of data.rows) {
    // Clamp only the UI copy; saved predictions and evaluation values stay unchanged.
    if (row.predicted_cases != null) row.predicted_cases = Math.max(0, row.predicted_cases);
    output[row.year] ??= {};
    output[row.year][row.nuts_id] = row;
    if (row.target != null) {
      historical[row.year] ??= {};
      historical[row.year][row.nuts_id] = row.target;
    }
  }
  return { output, historical, model: data.model };
}
