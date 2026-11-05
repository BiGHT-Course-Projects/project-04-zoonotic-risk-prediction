# Data

Raw datasets and locally derived data must not be committed to Git. The
demographic raw inputs are stored under `data/raw/regional_demographic/` and
their stable paths are defined in `src/zoonotic_risk_prediction/paths.py`.

## Demographic preprocessing

The demographic functions in
`src/zoonotic_risk_prediction/preprocessing/demographics.py` return sparse
Polars DataFrames with `nuts_id`, `year`, `month` and feature columns. The
monthly target-combination workflow is pending the provider data. Its
combination logic remains in the codebase for use when the targets arrive.

Raw demographic files are under `data/raw/regional_demographic/`. Put the
needed GISCO NUTS3 GeoJSON editions in `data/reference/nuts_versions/` and the
older-to-2021 conversion matrices in `data/reference/nuts_3_correspondance/`.
These reference files are Git-ignored and must be obtained from the shared
Drive. Historical conversion needs the source-year edition, the 2021 reference
and the corresponding conversion matrix. Source years 2008–2026 are supported.

For each source year, the dynamic preprocessors keep IDs in the NUTS edition
applicable for data transmission in that year. Earlier editions are converted
to 2021; 2021 and 2024 codes are kept unchanged. This is a simplifying
assumption: published historical data can contain later-edition codes that are
therefore excluded. If an older code is absent from its conversion matrix, it
is kept unchanged when present in the 2021 reference and otherwise dropped.
For a converted target that also has a direct unchanged value, the direct value
is kept. Geographic conversion uses `areaKm` for density and `pop18` for GDP
per capita and population counts.

For each target year `Y`, the dynamic features average available annual values
from `Y-5` through `Y-1`. Population zeros are treated as missing before
conversion and averaging. Density and population age-bin means use `log1p`;
GDP does not. The static urban-rural classification is repeated for each
requested month. A future target `LEFT JOIN` can supply nulls where a feature
has no row.

2024 codes are not mapped to 2021. A five-year window crossing that revision
can therefore produce overlapping regions under different IDs, or combine
values under an ID reused across editions. Source years with usable values
outside 2008–2026 require an explicit edition policy.

To inspect a feature for target years 2019 and 2020 from the repository root:

```bash
PYTHONPATH=src uv run python - <<'PY'
from zoonotic_risk_prediction.paths import DEMOGRAPHIC_DENSITY_PATH
from zoonotic_risk_prediction.preprocessing.demographics import preprocess_density

density = preprocess_density(DEMOGRAPHIC_DENSITY_PATH, end_year=2020, years=2)
print(density.head())
PY
```

## Processed feature data

The demographic functions return in-memory frames; they do not write Parquet
files or join feature sources. `combine.py` joins selected features to target
rows and writes the final Parquet output.

### Yearly POC

`scripts/preprocess_yearly_poc.py` combines the open-source ECDC yearly targets
for 2022–2025 with same-year means of the monthly feature frames. This is a
temporary milestone dataset, not the future monthly prediction dataset. Using
the complete feature year introduces look-ahead leakage for an advance annual
prediction, but is an intentional POC compromise because the annual target
history is short and current-year means better approximate monthly-model signal.
Animal presence means become the fraction of months with a lagged observation;
animal record-count means are average monthly counts, not annual totals.

The final, reviewed feature dataset should be DVC tracked and stored in the
shared Google Drive remote. Git stores its DVC pointer and metadata, not the
Parquet file itself.

### Setup

Install DVC and its Google Drive remote plugin, then initialise DVC once for
the repository:

```bash
uv add --group dev dvc dvc-gdrive
uv run dvc init
uv run dvc remote add -d team-drive gdrive://<shared-google-drive-folder-id>
git add .dvc .gitignore
git commit -m "CHORE: configure DVC remote"
```

The shared folder ID is team configuration. Never commit Google credentials,
OAuth tokens, or service-account keys.

### Publish a reviewed output

After generating the final Parquet locally, track it with DVC, commit the DVC
pointer, and upload the actual data:

```bash
uv run dvc add data/preprocessed/features.parquet
git add data/preprocessed/features.parquet.dvc .gitignore
git commit -m "DATA: track processed feature dataset"
uv run dvc push
```

The current `data/*` ignore rule needs a narrow exception for
`data/preprocessed/*.dvc`; keep the Parquet itself ignored.

### Retrieve an exact dataset version

```bash
git pull
uv sync
uv run dvc pull
```

## Deferred automation

Before automating processed-data uploads, configure a Google Drive service
account with access to the shared DVC folder, store its credential only in
GitHub Actions secrets, and ensure the runner can retrieve every raw input.
Only then add a workflow restricted to merges into `main` that runs
preprocessing and validation before `dvc push`. Do not upload DVC data from
pull requests.
