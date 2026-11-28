# Environmental suitability, first version

## What was used

| item | value |
|---|---|
| generated_utc | 2026-11-28T11:35:21Z |
| gbif_records_returned | 65016 |
| records_after_quality_filters | 47181 |
| cell_month_units | 8937 |
| cells_with_records | 775 |
| study_cells | 1926 |
| climate_cells_failed | 12 |
| record_years | 2000-2025 |
| map_years | 2016-2025 |
| countries | MA, DZ, TN, ES, PT, FR, IT |
| grid | 0.5 degrees |
| background | target group (all Culicidae) |

## Is there enough data per genus?

| genus | records | cells | years | months | presence_units | passes | failing |
|---|---|---|---|---|---|---|---|
| Aedes | 31912 | 534 | 24 | 12 | 6143 | True | - |
| Anopheles | 1232 | 194 | 25 | 12 | 603 | True | - |
| Culex | 8594 | 524 | 24 | 12 | 2828 | True | - |

## Chosen model per genus

XGBoost is chosen only if its mean PR-AUC (spatial blocks and later years) is at least the Random Forest's.

| genus | model |
|---|---|
| Aedes | random_forest |
| Anopheles | random_forest |
| Culex | random_forest |

## Does climate beat the baselines?

PR-AUC of the chosen model. A model that does not beat `location_only` and `month_only` has mostly learnt where and when people record mosquitoes.

| genus | validation | prevalence | climate_pr_auc | month_only_pr_auc | location_only_pr_auc | beats_both_baselines |
|---|---|---|---|---|---|---|
| Aedes | spatial_blocks | 0.687 | 0.850 | 0.762 | 0.817 | True |
| Aedes | years_after_2022 | 0.731 | 0.867 | 0.785 | 0.832 | True |
| Anopheles | spatial_blocks | 0.067 | 0.108 | 0.080 | 0.171 | False |
| Anopheles | years_after_2020 | 0.034 | 0.041 | 0.049 | 0.074 | False |
| Culex | spatial_blocks | 0.316 | 0.516 | 0.442 | 0.467 | True |
| Culex | years_after_2023 | 0.298 | 0.307 | 0.259 | 0.426 | False |

## All validation results

### Aedes

| feature_set | background | model | validation | presences | prevalence | roc_auc | pr_auc | brier | brier_of_constant | boyce |
|---|---|---|---|---|---|---|---|---|---|---|
| climate_season | random | random_forest | spatial_blocks | 6143 | 0.407 | 0.893 | 0.805 | 0.129 | 0.241 | 1.000 |
| climate_season | random | random_forest | years_after_2022 | 1494 | 0.428 | 0.885 | 0.809 | 0.134 | 0.245 | 0.992 |
| climate_season | random | xgboost | spatial_blocks | 6143 | 0.407 | 0.886 | 0.799 | 0.133 | 0.241 | 1.000 |
| climate_season | random | xgboost | years_after_2022 | 1494 | 0.428 | 0.886 | 0.818 | 0.133 | 0.245 | 0.998 |
| location_only | random | random_forest | spatial_blocks | 6143 | 0.407 | 0.895 | 0.805 | 0.138 | 0.241 | 0.965 |
| location_only | random | random_forest | years_after_2022 | 1494 | 0.428 | 0.907 | 0.828 | 0.126 | 0.245 | 0.977 |
| location_only | random | xgboost | spatial_blocks | 6143 | 0.407 | 0.833 | 0.667 | 0.161 | 0.241 | 0.782 |
| location_only | random | xgboost | years_after_2022 | 1494 | 0.428 | 0.854 | 0.732 | 0.152 | 0.245 | 0.974 |
| climate | target_group | random_forest | spatial_blocks | 6143 | 0.687 | 0.732 | 0.846 | 0.191 | 0.215 | 0.785 |
| climate | target_group | random_forest | years_after_2022 | 1494 | 0.731 | 0.745 | 0.868 | 0.170 | 0.197 | 0.976 |
| climate | target_group | xgboost | spatial_blocks | 6143 | 0.687 | 0.709 | 0.811 | 0.200 | 0.215 | 0.825 |
| climate | target_group | xgboost | years_after_2022 | 1494 | 0.731 | 0.747 | 0.872 | 0.168 | 0.197 | 0.990 |
| climate_season | target_group | random_forest | spatial_blocks | 6143 | 0.687 | 0.740 | 0.850 | 0.188 | 0.215 | 0.835 |
| climate_season | target_group | random_forest | years_after_2022 | 1494 | 0.731 | 0.742 | 0.867 | 0.170 | 0.197 | 0.961 |
| climate_season | target_group | xgboost | spatial_blocks | 6143 | 0.687 | 0.717 | 0.820 | 0.197 | 0.215 | 0.819 |
| climate_season | target_group | xgboost | years_after_2022 | 1494 | 0.731 | 0.746 | 0.873 | 0.167 | 0.197 | 0.995 |
| climate_season_history | target_group | random_forest | spatial_blocks | 6143 | 0.687 | 0.751 | 0.870 | 0.223 | 0.215 | 0.996 |
| climate_season_history | target_group | random_forest | years_after_2022 | 1494 | 0.731 | 0.819 | 0.899 | 0.137 | 0.197 | 0.992 |
| climate_season_history | target_group | xgboost | spatial_blocks | 6143 | 0.687 | 0.714 | 0.830 | 0.272 | 0.215 | 0.990 |
| climate_season_history | target_group | xgboost | years_after_2022 | 1494 | 0.731 | 0.827 | 0.906 | 0.138 | 0.197 | 0.983 |
| climate_season_location | target_group | random_forest | spatial_blocks | 6143 | 0.687 | 0.767 | 0.865 | 0.178 | 0.215 | 0.891 |
| climate_season_location | target_group | random_forest | years_after_2022 | 1494 | 0.731 | 0.791 | 0.891 | 0.157 | 0.197 | 0.991 |
| climate_season_location | target_group | xgboost | spatial_blocks | 6143 | 0.687 | 0.767 | 0.847 | 0.179 | 0.215 | 0.977 |
| climate_season_location | target_group | xgboost | years_after_2022 | 1494 | 0.731 | 0.794 | 0.895 | 0.160 | 0.197 | 0.981 |
| location_only | target_group | random_forest | spatial_blocks | 6143 | 0.687 | 0.715 | 0.817 | 0.201 | 0.215 | 0.946 |
| location_only | target_group | random_forest | years_after_2022 | 1494 | 0.731 | 0.700 | 0.832 | 0.203 | 0.197 | 0.934 |
| location_only | target_group | xgboost | spatial_blocks | 6143 | 0.687 | 0.660 | 0.780 | 0.201 | 0.215 | 0.958 |
| location_only | target_group | xgboost | years_after_2022 | 1494 | 0.731 | 0.689 | 0.824 | 0.194 | 0.197 | 0.949 |
| month_only | target_group | random_forest | spatial_blocks | 6143 | 0.687 | 0.620 | 0.762 | 0.218 | 0.215 | 0.789 |
| month_only | target_group | random_forest | years_after_2022 | 1494 | 0.731 | 0.613 | 0.785 | 0.199 | 0.197 | 0.965 |
| month_only | target_group | xgboost | spatial_blocks | 6143 | 0.687 | 0.623 | 0.772 | 0.210 | 0.215 | 0.821 |
| month_only | target_group | xgboost | years_after_2022 | 1494 | 0.731 | 0.624 | 0.803 | 0.190 | 0.197 | 0.958 |

### Anopheles

| feature_set | background | model | validation | presences | prevalence | roc_auc | pr_auc | brier | brier_of_constant | boyce |
|---|---|---|---|---|---|---|---|---|---|---|
| climate_season | random | random_forest | spatial_blocks | 603 | 0.063 | 0.874 | 0.332 | 0.049 | 0.059 | 0.913 |
| climate_season | random | random_forest | years_after_2020 | 147 | 0.033 | 0.852 | 0.168 | 0.035 | 0.032 | 0.605 |
| climate_season | random | xgboost | spatial_blocks | 603 | 0.063 | 0.870 | 0.308 | 0.050 | 0.059 | 0.678 |
| climate_season | random | xgboost | years_after_2020 | 147 | 0.033 | 0.850 | 0.175 | 0.035 | 0.032 | 0.862 |
| location_only | random | random_forest | spatial_blocks | 603 | 0.063 | 0.889 | 0.468 | 0.044 | 0.059 | 0.800 |
| location_only | random | random_forest | years_after_2020 | 147 | 0.033 | 0.856 | 0.342 | 0.032 | 0.032 | 0.257 |
| location_only | random | xgboost | spatial_blocks | 603 | 0.063 | 0.852 | 0.303 | 0.051 | 0.059 | 0.269 |
| location_only | random | xgboost | years_after_2020 | 147 | 0.033 | 0.812 | 0.289 | 0.036 | 0.032 | 0.770 |
| climate | target_group | random_forest | spatial_blocks | 603 | 0.067 | 0.617 | 0.101 | 0.063 | 0.063 | 0.337 |
| climate | target_group | random_forest | years_after_2020 | 147 | 0.034 | 0.572 | 0.041 | 0.052 | 0.033 | -0.400 |
| climate | target_group | xgboost | spatial_blocks | 603 | 0.067 | 0.574 | 0.090 | 0.064 | 0.063 | 0.140 |
| climate | target_group | xgboost | years_after_2020 | 147 | 0.034 | 0.596 | 0.045 | 0.056 | 0.033 | -0.726 |
| climate_season | target_group | random_forest | spatial_blocks | 603 | 0.067 | 0.638 | 0.108 | 0.063 | 0.063 | 0.922 |
| climate_season | target_group | random_forest | years_after_2020 | 147 | 0.034 | 0.569 | 0.041 | 0.052 | 0.033 | -0.408 |
| climate_season | target_group | xgboost | spatial_blocks | 603 | 0.067 | 0.581 | 0.100 | 0.064 | 0.063 | 0.729 |
| climate_season | target_group | xgboost | years_after_2020 | 147 | 0.034 | 0.586 | 0.045 | 0.056 | 0.033 | -0.642 |
| climate_season_history | target_group | random_forest | spatial_blocks | 603 | 0.067 | 0.661 | 0.120 | 0.062 | 0.063 | 0.320 |
| climate_season_history | target_group | random_forest | years_after_2020 | 147 | 0.034 | 0.633 | 0.049 | 0.059 | 0.033 | -0.543 |
| climate_season_history | target_group | xgboost | spatial_blocks | 603 | 0.067 | 0.598 | 0.102 | 0.064 | 0.063 | 0.661 |
| climate_season_history | target_group | xgboost | years_after_2020 | 147 | 0.034 | 0.642 | 0.050 | 0.064 | 0.033 | -0.558 |
| climate_season_location | target_group | random_forest | spatial_blocks | 603 | 0.067 | 0.752 | 0.172 | 0.060 | 0.063 | 0.174 |
| climate_season_location | target_group | random_forest | years_after_2020 | 147 | 0.034 | 0.602 | 0.049 | 0.057 | 0.033 | -0.360 |
| climate_season_location | target_group | xgboost | spatial_blocks | 603 | 0.067 | 0.743 | 0.175 | 0.060 | 0.063 | 0.919 |
| climate_season_location | target_group | xgboost | years_after_2020 | 147 | 0.034 | 0.644 | 0.055 | 0.059 | 0.033 | -0.578 |
| location_only | target_group | random_forest | spatial_blocks | 603 | 0.067 | 0.764 | 0.171 | 0.062 | 0.063 | 0.542 |
| location_only | target_group | random_forest | years_after_2020 | 147 | 0.034 | 0.709 | 0.074 | 0.062 | 0.033 | -0.506 |
| location_only | target_group | xgboost | spatial_blocks | 603 | 0.067 | 0.572 | 0.106 | 0.065 | 0.063 | 0.185 |
| location_only | target_group | xgboost | years_after_2020 | 147 | 0.034 | 0.661 | 0.057 | 0.061 | 0.033 | -0.161 |
| month_only | target_group | random_forest | spatial_blocks | 603 | 0.067 | 0.509 | 0.080 | 0.066 | 0.063 | -0.115 |
| month_only | target_group | random_forest | years_after_2020 | 147 | 0.034 | 0.522 | 0.049 | 0.045 | 0.033 | 0.081 |
| month_only | target_group | xgboost | spatial_blocks | 603 | 0.067 | 0.467 | 0.068 | 0.065 | 0.063 | 0.237 |
| month_only | target_group | xgboost | years_after_2020 | 147 | 0.034 | 0.501 | 0.046 | 0.041 | 0.033 | 0.181 |

### Culex

| feature_set | background | model | validation | presences | prevalence | roc_auc | pr_auc | brier | brier_of_constant | boyce |
|---|---|---|---|---|---|---|---|---|---|---|
| climate_season | random | random_forest | spatial_blocks | 2828 | 0.240 | 0.850 | 0.608 | 0.130 | 0.183 | 0.999 |
| climate_season | random | random_forest | years_after_2023 | 220 | 0.244 | 0.806 | 0.492 | 0.147 | 0.184 | 0.873 |
| climate_season | random | xgboost | spatial_blocks | 2828 | 0.240 | 0.853 | 0.622 | 0.128 | 0.183 | 1.000 |
| climate_season | random | xgboost | years_after_2023 | 220 | 0.244 | 0.794 | 0.481 | 0.151 | 0.184 | 0.811 |
| location_only | random | random_forest | spatial_blocks | 2828 | 0.240 | 0.846 | 0.604 | 0.136 | 0.183 | 0.979 |
| location_only | random | random_forest | years_after_2023 | 220 | 0.244 | 0.862 | 0.655 | 0.129 | 0.184 | 0.920 |
| location_only | random | xgboost | spatial_blocks | 2828 | 0.240 | 0.799 | 0.516 | 0.151 | 0.183 | 0.820 |
| location_only | random | xgboost | years_after_2023 | 220 | 0.244 | 0.809 | 0.460 | 0.151 | 0.184 | 0.173 |
| climate | target_group | random_forest | spatial_blocks | 2828 | 0.316 | 0.673 | 0.490 | 0.198 | 0.216 | 0.983 |
| climate | target_group | random_forest | years_after_2023 | 220 | 0.298 | 0.499 | 0.311 | 0.225 | 0.209 | 0.402 |
| climate | target_group | xgboost | spatial_blocks | 2828 | 0.316 | 0.650 | 0.459 | 0.203 | 0.216 | 0.950 |
| climate | target_group | xgboost | years_after_2023 | 220 | 0.298 | 0.495 | 0.308 | 0.227 | 0.209 | 0.199 |
| climate_season | target_group | random_forest | spatial_blocks | 2828 | 0.316 | 0.693 | 0.516 | 0.194 | 0.216 | 0.997 |
| climate_season | target_group | random_forest | years_after_2023 | 220 | 0.298 | 0.481 | 0.307 | 0.227 | 0.209 | 0.205 |
| climate_season | target_group | xgboost | spatial_blocks | 2828 | 0.316 | 0.683 | 0.498 | 0.196 | 0.216 | 0.986 |
| climate_season | target_group | xgboost | years_after_2023 | 220 | 0.298 | 0.459 | 0.292 | 0.235 | 0.209 | -0.094 |
| climate_season_history | target_group | random_forest | spatial_blocks | 2828 | 0.316 | 0.694 | 0.509 | 0.199 | 0.216 | 0.966 |
| climate_season_history | target_group | random_forest | years_after_2023 | 220 | 0.298 | 0.520 | 0.305 | 0.238 | 0.209 | -0.012 |
| climate_season_history | target_group | xgboost | spatial_blocks | 2828 | 0.316 | 0.685 | 0.495 | 0.209 | 0.216 | 0.984 |
| climate_season_history | target_group | xgboost | years_after_2023 | 220 | 0.298 | 0.516 | 0.308 | 0.253 | 0.209 | 0.325 |
| climate_season_location | target_group | random_forest | spatial_blocks | 2828 | 0.316 | 0.723 | 0.560 | 0.186 | 0.216 | 0.997 |
| climate_season_location | target_group | random_forest | years_after_2023 | 220 | 0.298 | 0.554 | 0.342 | 0.219 | 0.209 | 0.693 |
| climate_season_location | target_group | xgboost | spatial_blocks | 2828 | 0.316 | 0.732 | 0.571 | 0.184 | 0.216 | 1.000 |
| climate_season_location | target_group | xgboost | years_after_2023 | 220 | 0.298 | 0.605 | 0.396 | 0.213 | 0.209 | 0.781 |
| location_only | target_group | random_forest | spatial_blocks | 2828 | 0.316 | 0.644 | 0.467 | 0.210 | 0.216 | 0.990 |
| location_only | target_group | random_forest | years_after_2023 | 220 | 0.298 | 0.654 | 0.426 | 0.216 | 0.209 | 0.506 |
| location_only | target_group | xgboost | spatial_blocks | 2828 | 0.316 | 0.635 | 0.450 | 0.211 | 0.216 | 0.940 |
| location_only | target_group | xgboost | years_after_2023 | 220 | 0.298 | 0.613 | 0.435 | 0.213 | 0.209 | 0.425 |
| month_only | target_group | random_forest | spatial_blocks | 2828 | 0.316 | 0.637 | 0.442 | 0.209 | 0.216 | 0.807 |
| month_only | target_group | random_forest | years_after_2023 | 220 | 0.298 | 0.407 | 0.259 | 0.257 | 0.209 | -0.724 |
| month_only | target_group | xgboost | spatial_blocks | 2828 | 0.316 | 0.639 | 0.437 | 0.206 | 0.216 | 0.770 |
| month_only | target_group | xgboost | years_after_2023 | 220 | 0.298 | 0.311 | 0.230 | 0.252 | 0.209 | -0.616 |

## Which variables the chosen models rely on

Drop in held-out PR-AUC when one variable (all its time windows) is shuffled. Association, not cause.

| genus | variable | pr_auc_drop_mean | pr_auc_drop_std |
|---|---|---|---|
| Aedes | T2M_MIN | 0.081 | 0.031 |
| Aedes | T2M | 0.021 | 0.012 |
| Aedes | season | 0.021 | 0.008 |
| Aedes | RH2M | 0.016 | 0.007 |
| Aedes | ALLSKY_SFC_SW_DWN | 0.015 | 0.009 |
| Aedes | T2M_MAX | 0.012 | 0.008 |
| Aedes | WS2M | 0.011 | 0.006 |
| Aedes | PRECTOTCORR | 0.010 | 0.006 |
| Anopheles | T2M_MIN | 0.023 | 0.018 |
| Anopheles | PRECTOTCORR | 0.022 | 0.023 |
| Anopheles | T2M | 0.019 | 0.017 |
| Anopheles | RH2M | 0.016 | 0.017 |
| Anopheles | season | 0.014 | 0.010 |
| Anopheles | T2M_MAX | 0.011 | 0.011 |
| Anopheles | ALLSKY_SFC_SW_DWN | 0.006 | 0.006 |
| Anopheles | WS2M | 0.006 | 0.023 |
| Culex | season | 0.072 | 0.023 |
| Culex | ALLSKY_SFC_SW_DWN | 0.066 | 0.027 |
| Culex | RH2M | 0.049 | 0.011 |
| Culex | T2M_MAX | 0.041 | 0.017 |
| Culex | WS2M | 0.028 | 0.013 |
| Culex | T2M_MIN | 0.021 | 0.008 |
| Culex | PRECTOTCORR | 0.017 | 0.009 |
| Culex | T2M | 0.016 | 0.010 |

## Sensitivity to the background choice

Rank correlation between the maps trained with target-group and with random background (1 = same ranking of places and months). Low values mean the map depends strongly on that choice.

| genus | rank_correlation |
|---|---|
| Aedes | 0.621 |
| Anopheles | -0.682 |
| Culex | -0.665 |

## Limitations

- A score is relative environmental suitability: how much the weather of a place and month resembles the weather of recorded occurrences compared with the background. It is not the probability that mosquitoes are present.
- GBIF holds presence records only. A cell without records was not sampled or not reported; it is not an absence.
- Records are concentrated where people look (cities, some countries, recent years, targeted species).
- Climate has a resolution of about 50 km (solar radiation about 100 km): water bodies, cities and other local breeding conditions are invisible to the model.
- Genus-level models mix species with different ecologies.
- Maps average past years. They are not a weather-based forecast of the coming days.

## Data credit

Occurrence records: GBIF.org search API (no DOI; make a GBIF download for anything published). Climate: NASA Langley Research Center POWER Project. Coastlines and country shapes: Natural Earth.
