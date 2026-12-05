# Task 07 — geographic radius neighbors and hybrid fallback

## Method and selection

Radius neighbors use haversine great-circle distance with Earth radius 6371 km. Every query uses only the current fold's training listings during CV, and only the fixed training split at test time. Same room type is required; the stricter size rule also requires known bedrooms within ±1 and capacity within ±2. Missing size values fail the stricter rule but remain usable under the same-room rule. Radius price estimates are simple means of qualifying training-listed prices; zero-distance neighbors are included with equal weight.

The hybrid fallback is Task 04's pre-specified rf_original configuration, refitted inside every CV fold and on the full training split. Its fixed forest settings are {"regressor__forest__max_depth": null, "regressor__forest__max_features": 1.0, "regressor__forest__min_samples_leaf": 1, "regressor__forest__n_estimators": 200, "regressor__forest__n_jobs": 1, "regressor__forest__random_state": 42}. Radius, minimum-neighbor, and comparability settings are selected by mean full-hybrid CV MAE, which uses the fallback for uncovered validation listings. The fallback's parameters are fixed from the original RF reference, not retuned by Task 07.

## Selected configuration and results

Selected setting: radius=0.5 km, minimum neighbors=5, comparability=room_type_size. Hybrid CV MAE=69.23 (fold SD=44.58) and complete held-out test MAE=40.71, RMSE=85.61, R²=-0.501 on 577 listings.
The pure-radius component covered 495/577 test listings (85.8%); its covered-only MAE is 40.20 dataset units. This is not comparable to whole-test MAE because uncovered listings are absent from the radius-only score.

## Candidate coverage and prediction quality

`neighbor_coverage.csv` records all radius/minimum/comparability candidates using training CV coverage, covered-only radius MAE, and complete-hybrid CV MAE. Test coverage is populated only for the CV-selected hybrid setting and was not used for selection.

## Comparison and interpretation

- KNN: training CV MAE 63.37 (fold SD 49.77); held-out test MAE 39.33.
- Ridge: training CV MAE 57.08 (fold SD 49.80); held-out test MAE 26.86.
- Tuned RF: training CV MAE 50.82 (fold SD 51.08); held-out test MAE 23.87.
- Original RF: training CV MAE 51.14 (fold SD 51.21); held-out test MAE 24.22.
- Median baseline: training CV MAE 61.36 (fold SD 50.82); held-out test MAE 36.05.
Hybrid CV MAE is higher or equal than KNN by 5.86 dataset units.
Hybrid CV MAE is higher or equal than Ridge by 12.14 dataset units.
Hybrid CV MAE is higher or equal than Tuned RF by 18.41 dataset units.
Hybrid CV MAE is higher or equal than Original RF by 18.08 dataset units.
Hybrid CV MAE is higher or equal than Median baseline by 7.87 dataset units.
On the complete 577-row test set, hybrid MAE is higher or equal than KNN by 1.37 dataset units; this is post-selection reporting, not tuning.
On the complete 577-row test set, hybrid MAE is higher or equal than Ridge by 13.84 dataset units; this is post-selection reporting, not tuning.
On the complete 577-row test set, hybrid MAE is higher or equal than Tuned RF by 16.84 dataset units; this is post-selection reporting, not tuning.
On the complete 577-row test set, hybrid MAE is higher or equal than Original RF by 16.48 dataset units; this is post-selection reporting, not tuning.
On the complete 577-row test set, hybrid MAE is higher or equal than Median baseline by 4.66 dataset units; this is post-selection reporting, not tuning.
Pure-radius covered-only MAE is 40.20 on 495/577 test listings; it is not a like-for-like comparison with complete-test KNN, hybrid, Ridge, RF or baseline MAE.

A radius-only prediction compares a listing with nearby listings of the same room type (and, for the stricter rule, similar size). The hybrid trades some pure-neighbor simplicity for complete test coverage by using the original Random Forest fallback when too few comparables exist. A neighbor's listed price is an observed comparison, not proof of an appropriate price or a causal effect.
Distances are genuine geographic kilometers from haversine calculations. Neighbor feature tables include listing IDs only, not host names, URLs, or descriptions. Prices remain in dataset units because currency is unverified.

## Artifacts

- `results/neighbor_coverage.csv`: CV candidate coverage and errors; selected-setting test coverage reported separately.
- `results/hybrid_cv_folds.csv`, `results/cv/hybrid.csv`, `results/metrics/hybrid.json`, `results/predictions/hybrid.csv`.
- `results/radius_covered_predictions.csv` and `results/radius_covered_summary.csv`: covered-only output.
- `results/radius_neighbor_examples.csv`: selected test queries with top training comparables and true geographic distances.
- A whole-test `radius.json`/`radius.csv` is written only if the selected pure-radius rule covers every test listing and every CV validation fold; otherwise no full-radius metric is fabricated.
