# Website data

- `ecdc_yearly_cases.csv`: shared preprocessing output (`nuts_id,year,target`) for historical case counts.
- `mock_output.csv`: symlink to `outputs/mock_output.csv`. This supplies fake risk scores, predicted annual case counts, and supplementary average temperature. Edit the original in `outputs/`, not a separate copy.

See `outputs/README.md` for columns and instructions. Supplementary panel rows are configured in `frontend/region-features.js`.
