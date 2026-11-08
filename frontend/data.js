"use strict";

// CSV input only: no preprocessing or generated values.
// Read the actual output file, served through frontend/data/mock_output.csv.
async function loadModelOutput() {
  const response = await fetch("data/mock_output.csv", { cache: "no-store" });
  if (!response.ok) throw new Error("Model output CSV unavailable");
  const [header, ...lines] = (await response.text()).trim().split(/\r?\n/);
  const columns = header.split(",");
  if (!["nuts_id", "year", "risk_score", "predicted_cases", "average_temperature_c"].every((key) => columns.includes(key))) {
    throw new Error("Output CSV needs nuts_id,year,risk_score,predicted_cases,average_temperature_c");
  }
  const output = {};
  for (const line of lines) {
    if (!line.trim()) continue;
    const cells = line.split(",");
    const row = Object.fromEntries(columns.map((key, index) => [key, cells[index]?.trim() ?? ""]));
    if (!row.nuts_id || !/^\d{4}$/.test(row.year)) throw new Error("Invalid output region/year");
    for (const key of ["risk_score", "predicted_cases", "average_temperature_c"]) {
      row[key] = row[key] === "" ? null : Number(row[key]);
      if (row[key] !== null && !Number.isFinite(row[key])) throw new Error(`Invalid ${key}`);
    }
    if (row.risk_score !== null && (row.risk_score < 0 || row.risk_score > 1)) throw new Error("Risk scores must be between 0 and 1");
    if (row.predicted_cases !== null && (!Number.isSafeInteger(row.predicted_cases) || row.predicted_cases < 0)) throw new Error("Predicted cases must be non-negative integers");
    output[row.year] ??= {};
    if (output[row.year][row.nuts_id]) throw new Error("Duplicate output region/year");
    output[row.year][row.nuts_id] = row;
  }
  return output;
}

// Input is the preprocessing output: nuts_id,year,target (one row per region/year).
async function loadHistoricalCases() {
  const response = await fetch("data/ecdc_yearly_cases.csv");
  if (!response.ok) throw new Error("Processed case file unavailable");
  const [header, ...rows] = (await response.text()).trim().split(/\r?\n/);
  if (header.replace(/^\uFEFF/, "") !== "nuts_id,year,target") {
    throw new Error("Expected CSV columns: nuts_id,year,target");
  }
  const years = {};
  for (const row of rows) {
    if (!row.trim()) continue;
    const [id, year, target, extra] = row.split(",");
    const count = Number(target);
    if (!id || !/^\d{4}$/.test(year) || !target?.trim() || !Number.isSafeInteger(count) || count < 0 || extra !== undefined) {
      throw new Error(`Invalid case row: ${row}`);
    }
    years[year] ??= {};
    if (Object.hasOwn(years[year], id)) throw new Error(`Duplicate case row: ${id},${year}`);
    years[year][id] = count;
  }
  if (!Object.keys(years).length) throw new Error("Processed case file is empty");
  return years;
}
