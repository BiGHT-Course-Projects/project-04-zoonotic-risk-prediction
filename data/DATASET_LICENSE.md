# Dataset License

Complete this file before using data. For each dataset, document:

- the license and usage rights;
- redistribution terms;
- anonymization or de-identification status;
- any conditions or attribution requirements.

## Dataset 1: ERA5 monthly environmental data and land–sea mask

- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Redistribution:** original and processed data may be shared, including through Google Drive. Retain attribution and the licence link, and describe any modifications.
- **Anonymization:** not applicable; these environmental grids contain no personal data.
- **Attribution:** credit ECMWF and the Copernicus Climate Change Service (C3S), cite the datasets below and record the access date.

## Dataset 2: GBIF bird and mosquito occurrences

- **License:** all three GBIF downloads are listed as [Creative Commons Attribution–NonCommercial 4.0 (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/) in GBIF download metadata (verified 7 November 2026).
- **Redistribution:** for non-commercial use, retain attribution and the license link, and indicate modifications.
- **Anonymization:** not applicable; only aggregated animal observation counts by NUTS3 region and month are retained, with no observer or collector information.
- **Attribution:** GBIF.org (5 October 2026) GBIF Occurrence Download: [birds](https://doi.org/10.15468/dl.wfepa3), [Culex pipiens](https://doi.org/10.15468/dl.kqwwu3), [Culex modestus](https://doi.org/10.15468/dl.v622v5).

## Dataset 3: ECDC West Nile fever annual targets

- **License:** reuse permitted under [ECDC database terms](https://www.ecdc.europa.eu/en/ecdc-intellectual-property-notices), unless otherwise stated.
- **Redistribution:** commercial and non-commercial reproduction permitted with source acknowledgement; explicitly state modifications.
- **Anonymization:** not applicable; only regional annual case counts are retained.
- **Attribution:** Dataset provided by ECDC based on data provided by public health authorities, scientific institutes or health care providers in the relevant reporting countries and/or by WHO. Project modification: regional codes harmonised and cases aggregated by NUTS3 and year.

## Dataset 4: Eurostat demographic data

- **License:** reuse authorised under [Eurostat's statistical data reuse policy](https://ec.europa.eu/eurostat/help/copyright-notice), subject to any dataset-specific exceptions.
- **Redistribution:** commercial and non-commercial reuse permitted with source acknowledgement; identify project modifications.
- **Anonymization:** not applicable; published regional statistics contain no individual records.
- **Attribution:** Eurostat, population density, population by age, GDP per inhabitant and NUTS 2021 urban-rural classification. Modified through filtering, selection of latest previous values, transformations and monthly expansion; see `data-provenance.md`.

## Dataset 5: ECDC West Nile fever monthly targets and human case history features

- **License:** subject to ECDC's [conditions for publishing and reproducing EU/EEA surveillance data](https://www.ecdc.europa.eu/en/publications-data/access-eueea-surveillance-data-third-parties), unless otherwise stated. These conditions apply to the aggregate data received following a private request on 9 December 2026; no Creative Commons license is assigned here to this privately supplied extract.
- **Redistribution:** the published conditions authorise publication and reproduction with acknowledgement of ECDC and the contributing Member States, subject to data protection obligations and any separately stated restrictions. Identifiable third-party copyrighted material is excluded from this permission. No additional sharing or publication restrictions accompanied the private delivery.
- **Anonymization:** the local source contains aggregate counts by reporting country, month and place of infection, with no direct personal identifiers in its columns.
- **Attribution:** "Data provided by ECDC based on data reported by EU/EEA Member States."
- **Project modifications:** country and regional codes harmonised; selected countries and unresolved locations excluded; suppressed counts replaced with seeded draws; cases aggregated by NUTS3 and month; absent eligible region-months zero-filled within the source period; prediction-origin and lagged case features derived. See `data-provenance.md`.
