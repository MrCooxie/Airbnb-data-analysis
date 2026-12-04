# Task 05 — KNN comparable-listing results

## Method

All feature sets and K/weight choices were compared using the same five shuffled folds on the 2,308 training listings. Imputation, scaling, and room-type encoding are inside each fold's pipeline. The selected configuration uses CV MAE only; the 577-row test set was evaluated after selection.
Feature sets: A = accommodates, bedrooms, room_type; B = A plus latitude/longitude; C = B plus kitchen, dishwasher, and air-conditioning indicators selected a priori for interpretability. Continuous features are median-imputed and standardized; room_type is most-frequent-imputed and one-hot encoded; the three amenity flags are most-frequent-imputed without scaling. Distances are Euclidean distances in transformed feature space, not kilometers.

## Selected model and test evaluation

Selected by lowest mean training CV MAE: feature set A (Property only), K=5, weights=uniform. Training CV MAE=63.37 (fold SD=49.77); held-out test MAE=39.33, RMSE=62.54, R²=0.199, n_test=577. These are advertised prices in dataset units.

## Feature-set comparison

- A (Property only): best CV MAE=63.37 (SD=49.77) at K=5, weights=uniform.
- B (Property + location): best CV MAE=72.11 (SD=43.09) at K=20, weights=uniform.
- C (Property + location + 3 amenities): best CV MAE=65.71 (SD=50.46) at K=3, weights=distance.
Best location-inclusive CV MAE (B) is higher or unchanged than property-only (A) by 8.74 dataset units. This is a training-CV comparison, not a causal effect.
Best CV MAE with the three selected amenities (C) is lower than property+location (B) by 6.39 dataset units. Amenity flags mean listed/not listed, not verified present/absent.
Feature set C's best CV MAE is higher or unchanged than property-only A by 2.35 units; the amenity-inclusive set did not beat A in this comparison.

## Comparison with other training-CV results

- Ridge: training CV MAE 57.08 (fold SD 49.80).
- Tuned Random Forest: training CV MAE 50.82 (fold SD 51.08).
- Median baseline: training CV MAE 61.36 (fold SD 50.82).
The selected KNN CV MAE is higher or equal than Ridge by 6.29 dataset units; this compares CV summaries, not test-based model selection.
The selected KNN CV MAE is higher or equal than Tuned Random Forest by 12.55 dataset units; this compares CV summaries, not test-based model selection.
The selected KNN CV MAE is higher or equal than Median baseline by 2.01 dataset units; this compares CV summaries, not test-based model selection.

## Comparable-listing examples and limitations

`knn_neighbor_examples.csv` lists three test queries and their nearest training listings only. IDs are listing IDs; no host names, URLs, or descriptions are included. Distances are in the selected pipeline's scaled feature space, not kilometers. Neighbors are explanatory comparables, not evidence that their prices are appropriate or that features cause price differences.
CV fold variability is reported because price distributions are heavy-tailed. The selected CV score is not a nested-CV estimate; test results are one final holdout assessment and must not be used to retune the feature set or hyperparameters.
