# Task 09 evaluation audit

## Reproduction and scope

- Run from repository root: `python -m src.evaluate_models`.
- Snapshot: 2026-09-25; saved split: `results/splits.csv`; train n=2308, test n=577.
- Baseline Git HEAD at audit run: `5d278d6c07a8fc07e5c2d12e01ee74f06a0bfc1a`. No model was fitted or tuned by this audit.
- Full-test models included: `rf_tuned`, `rf_original`, `regularized`, `baseline`, `knn`, `hybrid`.
- Main table order is sorted by independently recalculated test MAE for display only; test MAE was not used to select or refit models.
- The comparison figure displays CV fold means without SD bars for readability; fold SD remains in the table/audit. Both panels use independent x-scales.

## Integrity checks

- All included prediction CSVs have the exact contract header, unique IDs, and exactly the same saved held-out ID set.
- Every actual target was aligned by string ID to the canonical modeling table; actual prices agree across all models.
- Neighborhood labels were normalized with Task 02's known label repairs before metadata comparison; room type and bedrooms also match source rows by ID.
- Predictions are finite and nonnegative. Signed/absolute residual formulas were independently checked.
- MAE, RMSE and R² were independently recalculated from each prediction file and reconciled to its metrics JSON (rtol=1e-9, atol=1e-8).
- Selected five-fold CV MAEs were recalculated from the saved model-specific CV table and reconciled to metrics JSON; the selected candidate/parameters were checked against its CV table.
- Declared feature lists, where present, contain only the 17 contract predictors; target/metadata columns are rejected.
- Training-only KFold(5, shuffle=True, random_state=42) protocols and final-only test use were cross-checked against model source/metrics notes. No test score selected settings.

## Recomputed full-test metrics

| Model | IDs | MAE | RMSE | R² | CV MAE mean ± population SD | CV fold MAEs |
|---|---:|---:|---:|---:|---:|---|
| `rf_tuned` | 577 | 23.86804068 | 52.21033810 | 0.44180095 | 50.81881148 ± 51.08024983 | 28.853953, 23.649883, 26.330565, 152.881563, 22.378093 |
| `rf_original` | 577 | 24.22401842 | 52.80158443 | 0.42908692 | 51.14495518 ± 51.21342032 | 29.849918, 23.678820, 26.270155, 153.446989, 22.478894 |
| `regularized` | 577 | 26.86104815 | 59.12159049 | 0.28423856 | 57.08028436 ± 49.80465526 | 29.426562, 42.556262, 30.161065, 156.107458, 27.150075 |
| `baseline` | 577 | 36.04887348 | 72.39325127 | -0.07317920 | 61.35871753 ± 50.81584617 | 37.945584, 33.332922, 38.147576, 162.919870, 34.447636 |
| `knn` | 577 | 39.33385442 | 62.54272156 | 0.19900532 | 63.36628020 ± 49.77152763 | 40.390143, 37.969922, 40.518082, 162.831592, 35.121662 |
| `hybrid` | 577 | 40.70596252 | 85.60668469 | -0.50069156 | 69.22524346 ± 44.57568027 | 51.709704, 43.862626, 52.244478, 157.912718, 40.396692 |

## Coverage-limited radius result

- Radius-only predictions cover 495/577 held-out listings (85.7886%); 82 are uncovered.
- Covered-only MAE/RMSE/R² = 40.20134683 / 87.17224894 / -1.01561794.
- This covered subset is excluded from `model_comparison.csv`; it is not comparable to full-test metrics. No whole-test radius metric/prediction exists.
- The hybrid is included only because it predicts every held-out ID.

## Fairness and caveats

- All full-test rows share the immutable split and actual target values; predictions were read, not regenerated.
- Log-target models report inverse-transformed original-price metrics as stored by their pipelines.
- CV folds were also used in prior model selection; CV summaries are not nested-CV estimates. Fold SD is not a confidence interval.
- Task 06's tuned-RF overall MAE/RMSE reconcile to its metrics JSON; subgroup diagnostics remain post-hoc.
- KNN examples: 3 held-out queries; all neighbors are training IDs, no self matches.
- Radius examples: 3 held-out queries; all neighbors are training IDs, no self matches.
- Prices are advertised nightly listing prices in dataset units. Location/amenity effects are predictive associations, not causal claims.

## Reproducibility provenance

- Python 3.11.15; pandas 3.1.2; NumPy 2.4.6; scikit-learn 1.9.1; Matplotlib 3.11.2.
- SHA-256 digests of principal inputs:
  - `results/splits.csv`: `a789d1f3a11b0934fb8fa8e7411ca1cfb40aa5d29ab1a865d452017f8944f678`
  - `data/processed/modeling_table.csv.gz`: `c6073f5ce3e99cf4101c609f544475357e4a54af0b2ef6139bed19a9873e2a69`
  - `results/metrics/rf_tuned.json`: `9983a7d70de4a9d3886428d786152f73febbc0d33df90eba7753185c4326017c`
  - `results/predictions/rf_tuned.csv`: `aad87746cb63fbe22faf9aefb3df180b3f5af0dd644f9c4b86b977dfc9ad735c`
  - `results/metrics/rf_original.json`: `59b4b9956385f611d271d1df893f0104e715364cb59abc0296b698a7ef01bf91`
  - `results/predictions/rf_original.csv`: `965845d0b7a399b397c4e4b1ee762cc38e78f0b95d756b6f145a10c998c5de2c`
  - `results/metrics/regularized.json`: `3df4402ec34fe980aa7c897e3209f9884356e5a91f30e4b64668f221c121b4f2`
  - `results/predictions/regularized.csv`: `08aee626115475061682fc6ecd34db05fd384c530e6d2775cd2797cbb36443d1`
  - `results/metrics/baseline.json`: `af126c6b5673e63761ecc3d3b8a635c6d4aa2bf16efdc35ab3d5d5eae0d4db2e`
  - `results/predictions/baseline.csv`: `cc79f860d0384b488119f74eb99dcc35871e82ead4f07b5ba576cec9bfeb0816`
  - `results/metrics/knn.json`: `d9ed9ef8ea45a83e58935e22e83aca80bf1dfdad8a09a8e081eb4e0f9f26e95b`
  - `results/predictions/knn.csv`: `397725235b5bfd4230379cbffe8e9050ef1501d0e3d865509a5f3a8730c6ac56`
  - `results/metrics/hybrid.json`: `a7cca93f2bdc786446f9f47f3029be5b41bf6a86d4227a9e8887abde44450feb`
  - `results/predictions/hybrid.csv`: `8a663b5d2210a36e97ac43b2a3ed6c794f1e2a4620752af3c5fe0c4c2790cb30`
  - `src/evaluate_models.py`: `d3c343664f8c73d5d1547b494e3557def0dc3f90a12adb78fca7a351dc51d969`
