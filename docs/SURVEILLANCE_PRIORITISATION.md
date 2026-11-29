# Surveillance prioritisation (Phase 1)

**Question:** where could additional surveillance of a genus be most informative?
**Not:** where the genus is present, abundant or dangerous. No record never means absence.

Code: `core/mosquitovision/surveillance/` · settings: `config.yaml` → `surveillance` · API: `/api/surveillance/*` ·
evaluation: `reports/surveillance_evaluation/priority_v1/` (`python -m mosquitovision.surveillance.evaluate`).

## Unit and inputs
- 0.5° cells (about 50 km): **regional** priorities, not trap locations.
- GBIF records per cell-month from `suitability_v1/units.csv` (read only), plus platform observations that an
  expert has **approved or corrected**.
- Unverified AI observations are **not evidence**: they never change the score; they only add a
  "verification needed" count with escalation reasons (detector found nothing, Classifier V2 below its review
  threshold, V2 and V1 disagree, Anopheles suggestion).
- The Classifier V2 review threshold 0.737 is an **operational review threshold** (5 % quantile of its top score
  on validation crops), not a calibrated probability of being correct.

## Score
Indicators, each scaled 0–1, using records up to the reference year only:

| Indicator | Meaning | Weight now | Why |
|---|---|---|---|
| Nearby evidence | recency-weighted records of the genus in the 8 neighbouring cells (half-life 3 years) | 1 | Tested: beats random clearly |
| Coverage gap | few mosquito records of any kind in the cell | **0** | Worse than random alone; lowered the score in the development period → separate layer (rule fixed in advance) |
| Suitability | Aedes model percentile, only where it does not extrapolate | **0** | Tested (notebook 06): no measurable gain (−0.005, 95 % CI −0.057 to +0.048); shown as context only |

Statuses: **recently recorded** (monitor; not ranked), **insufficient information** (nothing points here),
otherwise ranked: **high** (top 10 %), **moderate** (next 20 %), **low**. Relative ranks, not risk levels.
Anopheles and Culex never use suitability (their models failed their checks; their maps are withheld).

## Evaluation (no number below is typed by hand; see REPORT.md)
- Inputs up to **2020**; label: a cell's **first** record of the genus in **2021–2023** (2024–25 excluded: reporting
  delay). Leakage guard raises if a later record reaches the score.
- Design decisions were made on a **development period** (inputs ≤2017, labels 2018–2020). The 2021–2023 results
  had already been seen when the coverage rule was applied; the decision itself used only the development period.
- Results (all candidate cells): Aedes PR-AUC 0.443 vs 0.111 random, top 10 % of cells held 48 % of new cells;
  Culex 0.343 vs 0.141 (32 %). Anopheles: 26 new cells → **not evaluated**.
- Among cells surveyed both before and during the test window the gain is small (Aedes 0.719 vs 0.620 random).
- **Main limitation:** records follow observers, so the test measures where a genus was **reported** next.

## Field investigations (Phase 2, built)
Page **Investigations** · API `/api/investigations` · code `app/backend/investigations.py` · tests
`tests/test_investigations.py`.

- Plan a visit from the dashboard list or the map ("Plan a field visit"). The plan stores the priority, rank and
  inputs hash the place had at that moment.
- Status flow: planned → in progress → completed → awaiting verification → verified / rejected / insufficient
  evidence (expert only, with a written reason). Insufficient evidence sends it back to the field.
- History is append-only: every step keeps who, when and why.
- Findings: date, outcome (mosquitoes found / none found / could not inspect), genus seen, sites inspected,
  method, notes, optional photo analysed by the existing AI pipeline (stored, but not evidence by itself).
- Effect: only a **verified** finding with mosquitoes of a named genus becomes a confirmed record in the
  priorities. "None found" is shown as surveillance done, never as absence.
- Tokens: `MV_COORDINATOR_TOKENS` (field teams) and `MV_EXPERT_TOKENS` (experts), JSON in `.env`.
- Not validated with real teams yet: the workflow is tested as software (API and browser), not as practice.

## Not done (later phases)
Counts over time and citizen reporting.

## Suitability test (notebook 06, done)
`suitability_eval_2020`, trained only on records up to 2020, was added to the score as a candidate. Change in
PR-AUC: **−0.005 (95 % CI −0.057 to +0.048)**. The rule required the whole interval above 0, so suitability
**stays out of the score**. Alone it ranks far better than random (0.289 vs 0.111) but adds nothing beyond nearby
records. Its own reliability check: weak evidence (better than location-only on later years, not on unseen regions).
