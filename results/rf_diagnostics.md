# Random Forest tuning diagnostics

## Method and provenance
- Reproduce: `python -m src.tune_random_forest` from the repository root in an environment with `requirements.txt` installed.
- Dataset snapshot: 2026-09-25; baseline Git HEAD: `f06845cf20db5ba7469c28b71e8e779e303852f2`.
- Seed 42; immutable `results/splits.csv`; 2308 train / 577 test. All valid positive prices retained, including extremes; no resplit or clipping of targets.
- Exactly the 17 ordered CORE_FEATURES; IDs, host IDs and neighbourhood metadata are excluded from predictors. All 16 numeric features, including binary flags, use fold-fitted median imputation. room_type uses OneHotEncoder(handle_unknown='ignore'). No scaling.
- Full preprocessor/forest Pipeline wrapped in TransformedTargetRegressor(np.log1p, np.expm1). Predictions are already inverse-transformed by predict; never inverted twice. Original-scale negative MAE scoring, 5 shuffled KFold splits seed 42, error_score='raise', refit=True.
- Original reference: 200 trees, leaf=1, max_depth=None, max_features=1.0, seed=42. The checked-in HW10 notebook currently has leaf=5; leaf=1 is the prescribed Task04 original comparator, not a byte-for-byte reproduction of that cell. Preprocessing and numeric feature order were checked against HW10.
- Grid: `{"regressor__forest__max_depth": [null, 20], "regressor__forest__max_features": [0.7, 1.0], "regressor__forest__min_samples_leaf": [1, 5, 10], "regressor__forest__n_estimators": [100, 200]}`. 24 configurations × 5 folds = 120 training-only search fits plus selected all-training refit. Original separately has 5 CV fits plus all-training fit.
- Resource policy: search n_jobs=2, pre_dispatch=2; forest n_jobs=1; native numerical thread pools limited to 1. Initial host inspection: 22 logical CPUs, about 13 GiB available memory. No grid reduction.
- Test prices/metadata are used only for validation/evaluation/diagnostics, never tuning. Each fitted original/tuned model generates one final test vector; later saved-model verification is an inference-only reproducibility check.
- Local metadata-only label normalization reuses Task02 `_labels` for prediction neighbourhood labels, including Beberbeķi and Šķirotava. No source table or model feature changes.
- Versions: `{"ftfy": "6.3.1", "joblib": "1.6.0", "matplotlib": "3.11.2", "numpy": "2.4.6", "pandas": "3.1.2", "python": "3.11.15", "scikit-learn": "1.9.1"}`.
- SHA256 provenance: `{"data/processed/modeling_table.csv.gz": "c6073f5ce3e99cf4101c609f544475357e4a54af0b2ef6139bed19a9873e2a69", "results/splits.csv": "a789d1f3a11b0934fb8fa8e7411ca1cfb40aa5d29ab1a865d452017f8944f678", "src/tune_random_forest.py": "26c19f4a79478f6f1f61c206a6c6161d3fbc85ecf02a5a4f801d85b64cde28f9"}`.

## Observed results (dataset price units)
| Model | CV MAE mean | CV MAE std (population) | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| rf_original | 51.144955 | 51.213420 | 24.224018 | 52.801584 | 0.429087 |
| rf_tuned | 50.818811 | 51.080250 | 23.868041 | 52.210338 | 0.441801 |

Selected parameters (training CV only): `{"regressor__forest__max_depth": null, "regressor__forest__max_features": 0.7, "regressor__forest__min_samples_leaf": 1, "regressor__forest__n_estimators": 100}`.
Tuned minus original: CV MAE -0.326144; test MAE -0.355978. Negative differences favor tuned. Test improvement is not guaranteed by CV selection.

## Price distribution and fold evidence
Recomputed distributions agree with Task01 `results/split_diagnostics.csv` (checked numerically). Its stored `extreme_price_imbalance=False` flag is retained unchanged; it does not negate the observed maximum-price disparity.

```csv
split,n,median_price,max_price,mean_price,n_over_500
train,2308,70.28999999999999,58412.0,113.95505632582324,12
test,577,72.0,792.0,89.19409012131716,3
```

```csv
fold,train_n,train_max_price,train_n_over_500,validation_n,validation_max_price,validation_n_over_500,original_validation_mae,tuned_validation_mae
1,1846,58412.000000,10,462,917.600000,2,29.849918,28.853953
2,1846,58412.000000,10,462,615.000000,2,23.678820,23.649883
3,1846,58412.000000,9,462,948.000000,3,26.270155,26.330565
4,1847,948.000000,7,461,58412.000000,5,153.446989,152.881563
5,1847,58412.000000,12,461,478.250000,0,22.478894,22.378093
```

Historical HW10 reference CV MAE **51.73** and test MAE **24.53** are historical reported values, not the new measurements above. The observed training maximum 58412 versus test maximum 792, and fold-specific extreme counts/MAEs above, support tail imbalance as a contributor to CV/test divergence. In particular, the validation fold containing the training maximum receives an unusually large absolute-error contribution. Log-target fitting reduces the influence of extreme training targets relative to original-scale loss, while original-scale MAE still penalizes their validation errors heavily. This is an evidence-based interpretation, not proof of the entire cause or of equivalence to the historical run. Finite-sample variation, notebook configuration differences, and selecting among 24 candidates also matter. CV standard deviation is fold variability, not a confidence interval; selected CV scores are not an unbiased nested-CV estimate. Test was not used to select the winner.

## Artifacts and downstream handoff
- `results/metrics/rf_original.json`, `results/metrics/rf_tuned.json`: shared Task03 metrics schema.
- `results/predictions/rf_original.csv`, `results/predictions/rf_tuned.csv`: shared column order, sorted immutable held-out IDs. Task06 error analysis uses tuned predictions.
- `results/cv/rf_tuned.csv`: every native cv_results_ field (negative scores retained), parameter columns, explicit positive fold/mean/std MAEs, rank, is_best and best_params. `rf_original.csv` gives separate original CV evidence in the same wide format; cv_results_ test_score means training-CV validation, not held-out test.
- `results/cv/rf_fold_diagnostics.csv`: training/validation maximum prices and counts above 500 with both validation MAEs.
- `results/figures/random_forest_tuning.png`: validation MAE versus leaf size and max_features. Lines average equally over all combinations of the other three parameters (not minima or separate retuning). Original reference is dashed; selected tuned configuration is a star, not a marginal mean.
- `results/models/rf_tuned.joblib`: compressed fitted selected model for Tasks06/08, load with joblib in matching package versions. Serialization uses NumPy functions, not custom __main__ callables. Never load untrusted joblib files. File remains local/ignored by existing policy.
