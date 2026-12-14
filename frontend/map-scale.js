// Color intervals have inclusive lower bounds and exclusive upper bounds.
export const MapScale = {
  caseBins: [
    ["zero", "0", 1],
    ["few", "1–4", 5],
    ["some", "5–9", 10],
    ["most", "10+", Infinity],
    ["missing", "No data"],
  ],
  // Country totals use ten times the regional numeric cutoffs.
  countryCaseBins: [
    ["zero", "0–9", 10],
    ["few", "10–49", 50],
    ["some", "50–99", 100],
    ["most", "100+", Infinity],
    ["missing", "No data"],
  ],
  caseLevel(count, bins = this.caseBins) {
    if (count == null) return "missing";
    return bins.find(([, , upperExclusive]) => count < upperExclusive)?.[0] ?? "missing";
  },
};
