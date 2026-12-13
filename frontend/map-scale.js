"use strict";

// Case-count thresholds for NUTS3 regions and country totals.
const MapScale = {
  caseBins: [
    ["zero", "0–0.5", 0.5],
    ["few", "1–4", 4],
    ["some", "5–10", 10],
    ["most", "11+", Infinity],
    ["missing", "No data"],
  ],
  // Country totals use ten times the regional numeric cutoffs.
  countryCaseBins: [
    ["zero", "0–5", 5],
    ["few", "6–40", 40],
    ["some", "41–100", 100],
    ["most", "101+", Infinity],
    ["missing", "No data"],
  ],
  caseLevel(count, bins = this.caseBins) {
    if (count == null) return "missing";
    return bins.find(([, , maximum]) => count <= maximum)?.[0] ?? "missing";
  },
};
