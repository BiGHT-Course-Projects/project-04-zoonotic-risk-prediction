# Animal preprocessing

The reusable function follows the shared interface:

```python
preprocess_occurrences(source, end_year, years)
```

`source` is a GBIF CSV/TSV path, or a list of paths when combining birds and
mosquitoes. The function returns a Polars table and does not write an output file.
It uses the existing NUTS helper, the team's NUTS **2021, 1:1M** reference, and
the existing 15 km fallback for coordinates outside the polygons.

## Input files

Put the raw files in these locations:

```text
data/raw/GBIF_datasets/
├── birds_reduced_with_provenance.tsv
├── culex_pipiens.csv
└── culex_modestus.csv
```

The boundary file must be at:

```text
data/reference/nuts_versions/NUTS_RG_01M_2021_4326_LEVL_3.geojson
```

CI downloads this reference using the team's original download command. The
raw GBIF files and generated outputs are not committed to Git.

## Issues handled

- Some files named `.csv` contain tabs: detect the separator from the header.
- Years and months can be strings such as `2024.0` and `7.0`: parse them as
  numbers, but reject fractional years/months instead of rounding them.
- Missing, nonnumeric, infinite, or out-of-range dates and coordinates: drop
  those records. Missing months are not guessed from incomplete dates.
- Species names with surrounding whitespace: trim them; drop blank names.
- Coordinates just outside a NUTS polygon: use the nearest region within
  15 km. Drop unmatched records farther away.
- The two known VectorDistributionStatus datasets contain regional
  establishment assessments rather than point observations: exclude them when
  `datasetKey` is available, as discussed in `sandbox/animal_gbif.ipynb`.
- Missing region-month reports: include every official region and requested
  month, with zero-filled reporting features.
- Large files: read 50,000 rows at a time. Reuse coordinate lookups and run them
  on the calling Python thread to avoid the native callback crashes.

`individualCount` is not required or used. Its processing code remains commented
out until a policy for missing counts is agreed. Counts are counts of retained
GBIF records, not estimates of animal abundance. Distinct records can still
represent repeated visits or overlapping sources; no cross-dataset deduplication
or correction for reporting effort is claimed.

## Output and timing

There is one row per `nuts_id`, `year`, and `month`. Each species has its own
columns, for example:

```text
nuts_id | year | month | culex_pipiens_observed_present_lag1 | culex_pipiens_observation_record_count_lag1 | pica_pica_observed_present_lag1 | ...
```

Feature names use lowercase species names with underscores. No species are
combined. The set of species columns comes from the selected input files.

For target month M, use only observations from M-1:

- July 2024 reports contribute to August 2024.
- December 2023 reports contribute to January 2024, even if the requested
  output starts in 2024.
- December 2024 reports do not contribute to any target month in 2024.

For `end_year=2024, years=2`, output covers January 2023–December 2024 and uses
observations from December 2022–November 2024. The dates on the output are target
months; the raw input dates are unchanged. Do not apply a second lag when joining
these columns to the modelling table.

This prevents use of same-month observations. GBIF publication/ingestion dates
are not present in these extracts, so the lag does not establish that each report
was already available in GBIF at prediction time. A zero means no retained report,
not confirmed biological absence.

## Local CSV example

The runner is in `sandbox/` because it is an example for checking and exporting
the data, rather than a central pipeline script. Run from the project root:

```bash
uv sync --locked --all-groups
.venv/bin/python sandbox/preprocess_animals.py --source pipiens
.venv/bin/python sandbox/preprocess_animals.py --source modestus
.venv/bin/python sandbox/preprocess_animals.py --source birds
```

Default output names in `data/processed/` end with `_monthly_lag1_nuts2021.csv`.
They are deliberately different from the earlier unlagged NUTS 2024 outputs.
Existing files are not overwritten. To select other target years or a new name:

```bash
.venv/bin/python sandbox/preprocess_animals.py --source pipiens --start-year 2020 --end-year 2026 --output data/processed/pipiens_review.csv
```

For a combined modelling table, call the function directly with all sources:

```python
from zoonotic_risk_prediction.paths import (
    GBIF_BIRD_OBSERVATIONS_PATH,
    GBIF_CULEX_PIPIENS_OBSERVATIONS_PATH,
    GBIF_CULEX_MODESTUS_OBSERVATIONS_PATH,
)
from zoonotic_risk_prediction.preprocessing.animal import preprocess_occurrences

features = preprocess_occurrences(
    source=[
        GBIF_BIRD_OBSERVATIONS_PATH,
        GBIF_CULEX_PIPIENS_OBSERVATIONS_PATH,
        GBIF_CULEX_MODESTUS_OBSERVATIONS_PATH,
    ],
    end_year=2026,
    years=7,
)
```

The full bird extract can take a long time because every retained unique
coordinate needs a spatial assignment. Reading in batches limits raw-data
memory use but does not eliminate the cost of the spatial lookups.

## Tests

```bash
.venv/bin/python -m pytest tests/test_animal_preprocessing.py -v
.venv/bin/python -m pytest tests/test_animal_preprocessing.py -k coastal -v
```

Tests cover species columns, the shared signature, December–January lagging,
exclusion of same/future-month reports, invalid fields, regional-status filtering,
batch aggregation, lookup thread safety, and the existing real coastal examples.
Most use temporary files and a fake spatial lookup. The coastal tests require
the real NUTS 2021 boundary file, but no raw GBIF downloads.
