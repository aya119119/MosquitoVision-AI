# suitability_eval_2020: Aedes suitability trained on records up to 2020

A separate experiment for the surveillance-priority evaluation. suitability_v1 is unchanged.

Reliability rule (prediction/reliability.py): **Weak evidence**. The weather model beat both simple baselines in 1 of 2 validations. With a different background the map stays broadly similar (rank correlation 0.70).

| genus | validation | prevalence | climate_pr_auc | month_only_pr_auc | location_only_pr_auc | beats_both_baselines |
|---|---|---|---|---|---|---|
| Aedes | spatial_blocks | 0.641 | 0.842 | 0.708 | 0.848 | False |
| Aedes | years_after_2019 | 0.761 | 0.899 | 0.819 | 0.869 | True |

| genus | records | cells | years | months | presence_units | passes | failing |
|---|---|---|---|---|---|---|---|
| Aedes | 16761 | 335 | 19 | 12 | 2989 | True | - |
| Anopheles | 952 | 148 | 20 | 12 | 456 | True | - |
| Culex | 2375 | 270 | 19 | 12 | 890 | True | - |

## Limitations

- A score is relative environmental suitability: how much the weather of a place and month resembles the weather of recorded occurrences compared with the background. It is not the probability that mosquitoes are present.
- GBIF holds presence records only. A cell without records was not sampled or not reported; it is not an absence.
- Records are concentrated where people look (cities, some countries, recent years, targeted species).
- Climate has a resolution of about 50 km (solar radiation about 100 km): water bodies, cities and other local breeding conditions are invisible to the model.
- Genus-level models mix species with different ecologies.
- Maps average past years. They are not a weather-based forecast of the coming days.
- Trained on fewer years (up to 2020) than suitability_v1.
