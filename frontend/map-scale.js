// Case-count thresholds for NUTS3 regions and country totals.
export const MapScale = {
  caseBins: [
    ["zero", "0", 0.5],
    ["few", "1–4", 4.5],
    ["some", "4–10", 10.5],
    ["most", "10+", Infinity],
    ["missing", "No data"],
  ],
  // Country totals use ten times the regional numeric cutoffs.
  countryCaseBins: [
    ["zero", "0–5", 5],
    ["few", ">5–45", 45],
    ["some", ">45–105", 105],
    ["most", ">105", Infinity],
    ["missing", "No data"],
  ],
  caseLevel(count, bins = this.caseBins) {
    if (count == null) return "missing";
    return bins.find(([, , maximum]) => count <= maximum)?.[0] ?? "missing";
  },
};
