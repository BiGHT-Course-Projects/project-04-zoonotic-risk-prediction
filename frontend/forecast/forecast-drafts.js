// Forecast drafts contain raw form strings; only complete, non-negative integers
// can be used in totals or sent to the prediction server.
export function caseCount(value) {
  if (typeof value !== "string" && typeof value !== "number") return null;
  if (typeof value === "string" && value.trim() === "") return null;
  const count = Number(value);
  return Number.isSafeInteger(count) && count >= 0 ? count : null;
}

export function isRegionComplete(draft, horizon) {
  return (
    caseCount(draft?.current_human_count) != null && caseCount(draft?.histories?.[horizon]) != null
  );
}

// A country prediction exists only when every official region has a current
// prediction for the same month and horizon. Partial reported totals remain
// visible, but are never substituted for a complete prediction.
export function summarizeCountry({ ids, countryDraft, getRegionDraft, regionNames, horizon }) {
  let known = 0;
  let total = 0;
  let inputsComplete = ids.length > 0;
  const regions = [];
  let firstPrediction;
  for (const id of ids) {
    const draft = getRegionDraft(id);
    const count = caseCount(draft?.current_human_count);
    if (count != null) {
      known++;
      total += count;
    }
    const complete = isRegionComplete(draft, horizon);
    inputsComplete &&= complete;
    const prediction = draft?.predictions?.[horizon];
    if (prediction && complete) {
      firstPrediction ??= prediction;
      regions.push({
        nuts_id: id,
        nuts_name: regionNames.get(id) || id,
        current_human_count: count,
        human_count_lag_12: caseCount(draft.histories[horizon]),
        predicted_cases: prediction.cases,
        clipped_to_zero: prediction.clipped,
      });
    }
  }
  const pending = Boolean(countryDraft?.pendingCsv);
  const completePrediction = !pending && inputsComplete && regions.length === ids.length;
  return {
    known: pending ? 0 : known,
    count: ids.length,
    total: pending || known === 0 ? null : total,
    countsComplete: !pending && ids.length > 0 && known === ids.length,
    inputsComplete: !pending && inputsComplete,
    prediction: completePrediction
      ? {
          cases: regions.reduce((sum, row) => sum + row.predicted_cases, 0),
          regions,
          target: firstPrediction.target,
          forecastMonth: firstPrediction.forecastMonth,
          weighted: firstPrediction.weighted,
          clipped: regions.some((row) => row.clipped_to_zero),
        }
      : undefined,
  };
}

// Reject incomplete or malformed country responses before changing any drafts.
export function hasValidCountryRegions(rows, expectedIds) {
  if (!Array.isArray(rows) || rows.length !== expectedIds.length) return false;
  const remaining = new Set(expectedIds);
  if (remaining.size !== expectedIds.length) return false;
  for (const row of rows) {
    if (
      !row ||
      !remaining.delete(row.nuts_id) ||
      typeof row.current_human_count !== "number" ||
      typeof row.human_count_lag_12 !== "number" ||
      caseCount(row.current_human_count) == null ||
      caseCount(row.human_count_lag_12) == null ||
      !Number.isFinite(row.predicted_cases) ||
      row.predicted_cases < 0
    )
      return false;
  }
  return remaining.size === 0;
}

// Quote every cell so commas, quotes, accents, and line breaks round-trip.
export function csvDocument(rows) {
  const quote = (value) => `"${String(value).replaceAll('"', '""')}"`;
  return "\ufeff" + rows.map((row) => row.map(quote).join(",")).join("\r\n");
}

export function countryDraftCsv({
  country,
  ids,
  month,
  periods,
  getRegionDraft,
  regionNames,
  horizon,
}) {
  const rows = [
    [
      "country_code",
      "nuts_id",
      "nuts_name",
      "observation_month",
      "forecast_month",
      "history_month",
      "current_human_count",
      "human_count_lag_12",
    ],
  ];
  for (const id of ids) {
    const draft = getRegionDraft(id);
    rows.push([
      country,
      id,
      regionNames.get(id) || id,
      month,
      periods.targetMonth,
      periods.historyMonth,
      caseCount(draft.current_human_count),
      caseCount(draft.histories[horizon]),
    ]);
  }
  return csvDocument(rows);
}
