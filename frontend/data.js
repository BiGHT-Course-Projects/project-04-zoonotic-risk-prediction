"use strict";
async function fetchTrainingJSON(path) {
  const response = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(60000) });
  if (!response.ok) throw new Error("Training data unavailable. Start the map with scripts/serve_ui.py.");
  return response.json();
}
async function loadTrainingRun(id) {
  const data = await fetchTrainingJSON(`/api/run?id=${encodeURIComponent(id)}`);
  const output = {}, historical = {};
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
