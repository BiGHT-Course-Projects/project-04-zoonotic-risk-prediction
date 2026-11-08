# West Nile Europe map

Run from the repository root:

```bash
uv run python scripts/serve_ui.py
```

Open http://127.0.0.1:4173/. The server binds to localhost only.
The official NUTS 2021 boundaries must be available at
`frontend/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson` (the existing symlink points to the local reference dataset).

## Training outputs

The run selector lists `outputs/train/DATE/TIME/predictions.parquet`, newest first.
Reload to discover newly completed runs. The model name comes from the run's
`.hydra/config.yaml`. No prediction copies or mock fallback are used.

Required columns: `nuts_id`, `year`. Optional columns:

- `target`: observed count, used in Data mode for every available year.
- `prediction` or `predicted_cases`: expected annual case count (decimals allowed; `predicted_cases` takes precedence).
- `risk_score`: numeric risk score between 0 and 1.
- `partition`: train/test/validation label shown with predictions.

Prediction mode offers Risk and Expected cases. A metric without values in the
selected year is disabled. Years come from the actual output, including historical
train/test estimates; the UI does not invent future forecasts. Missing regions
remain “No data”. Risk classes use thresholds 0.35 and 0.64; expected cases use
0–0.5, >0.5–5, >5–20, >20–50, >50. Risk is never fabricated from case counts.

Search region details by NUTS code, name, or country. Selecting a result centers
the map. Map colors and rankings follow the active metric.

The server exposes `/api/runs` and `/api/run?id=DATE/TIME`; only discovered runs
can be selected. It reads Parquet without loading the saved model. Static files
are served from `frontend/`.

Negative expected case counts are displayed as zero in the UI only. Saved training outputs and model evaluation values are unchanged.
