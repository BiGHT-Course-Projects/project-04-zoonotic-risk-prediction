"use strict";

// Shared case-count thresholds and labels for both maps.
const MapScale = {
  caseBins: [
    ["zero", "0–0.5", 0.5],
    ["few", ">0.5–5", 5],
    ["some", ">5–20", 20],
    ["many", ">20–50", 50],
    ["most", ">50", Infinity],
    ["missing", "No data"],
  ],
  caseLevel(count) {
    if (count == null) return "missing";
    return this.caseBins.find(([, , maximum]) => count <= maximum)?.[0] ?? "missing";
  },
};
