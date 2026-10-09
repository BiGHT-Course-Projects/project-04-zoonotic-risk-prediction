# Decision Log

Record every important technical and project decision with a short rationale and its
consequences. This makes the final report easier to write and helps staff and new team
members understand the tradeoffs behind your choices.

Update the log as decisions are made — a decision not written down is a decision lost.

Use one subsection per decision. Copy the template below for each new decision and paste
it above the previous entry, keeping the most recent decision first.

## Template

### YYYY-MM-DD

- **Decision:** <short title of the decision>
- **Context:** <what led to this decision — the situation, constraint, or problem behind it>
- **Options considered:** <alternatives you discussed, even the rejected ones>
- **Rationale:** <why you chose this option over the others>
- **Impact / follow-up:** <what changes because of this decision — exports, build steps, scope changes, known risks>

---

Typical decisions to record:

- chosen core use case;
- datasets included or rejected;
- baseline model;
- evaluation split;
- API or UI contract;
- features cut from scope;
- known risks and fallbacks.


### 2026-10-05

- **Decision:** Select ERA5 temperature, dewpoint, precipitation, soil moisture (layers 1–2), wind speed, evaporation, runoff, cloud cover and surface pressure (among 262 possible features).
- **Context:** Environmental signals are needed for West Nile risk modelling.
- **Options considered:** A focused subset or a broader variable selection.
- **Rationale:** These variables describe potentially relevant thermal, moisture and weather conditions.
- **Impact / follow-up:** Test predictive value and remove redundant features.

---

### 2026-10-08

- **Decision:** Use monthly averages for data, with coarser aggregation if needed.
- **Context:** Discussed temporal granularity with teammates.
- **Options considered:** Daily, weekly, monthly or coarser data.
- **Rationale:** Finer granularity may introduce too much noise.
- **Impact / follow-up:** Align datasets monthly and reassess during modelling.
