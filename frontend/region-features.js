"use strict";

// Each entry adds a supplementary row in the region details tab.
// Add your column to outputs/mock_output.csv, then copy an entry here.
// CSV values are available as region.output[column_name] for the selected year.
const REGION_FEATURES = [
  {
    label: "Average temperature",
    unit: "°C",
    mock: true,
    value: (region) => region.output?.average_temperature_c ?? null,
  },
];
