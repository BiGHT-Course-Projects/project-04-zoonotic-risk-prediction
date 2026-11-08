# Website model output

Edit `mock_output.csv`. The website reads this exact file through the symlink `frontend/data/mock_output.csv`; there is no copy or conversion step. Refresh after saving.

Columns:
- `nuts_id`: NUTS3 region code, e.g. ITI44.
- `year`: year shown in the dropdown.
- `risk_score`: fake prediction from 0 to 1 for 2026/2027. Blank for historical years.
- `predicted_cases`: synthetic non-negative integer annual human case prediction for 2026/2027. Blank for historical years. Shown in region details; map colors and rankings use only `risk_score`.
- `average_temperature_c`: fake average temperature shown in region details.
- `is_mock`: true for every example row.

All values in this file are synthetic examples. Historical ECDC case counts are separate and remain in `frontend/data/ecdc_yearly_cases.csv`.

To add supplementary information, add a CSV column, then add a row definition in `frontend/region-features.js` with `value: (region) => region.output?.your_column ?? null`. Set its label and unit. Missing values should be blank. Keep CSV values simple (no embedded commas). Set `mock: false` in the feature definition only after replacing its fake values with real data. Prediction mode remains labeled as a demo until a real model is integrated.
