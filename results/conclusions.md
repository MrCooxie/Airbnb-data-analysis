# Final model comparison and conclusions

## Evaluation scope

All listed model rows use the same saved 577-listing holdout from the 2026-09-25 Riga snapshot. MAE/RMSE/R² were independently recalculated from saved predictions and reconciled to their metrics JSON (`results/model_comparison.csv`). CV scores are the five training-fold MAEs; the table and audit retain fold SD. The comparison figure shows CV means without SD bars for readability; panels use independent x-scales. Model order is sorted by holdout MAE for display only, not as a tuning/selection rule. Price values are in dataset units, not a verified currency.

| Model | CV MAE mean ± SD | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| `rf_tuned` | 50.82 ± 51.08 | 23.87 | 52.21 | 0.442 |
| `rf_original` | 51.14 ± 51.21 | 24.22 | 52.80 | 0.429 |
| `regularized` | 57.08 ± 49.80 | 26.86 | 59.12 | 0.284 |
| `baseline` | 61.36 ± 50.82 | 36.05 | 72.39 | -0.073 |
| `knn` | 63.37 ± 49.77 | 39.33 | 62.54 | 0.199 |
| `hybrid` | 69.23 ± 44.58 | 40.71 | 85.61 | -0.501 |


## Answers to the research questions

1. **Which listing characteristics are associated with advertised prices?** Task 08's frozen-RF permutation analysis ranked bedrooms (+6.92), accommodates (+4.01), longitude (+2.46), latitude (+1.65), review_scores_rating (+1.41) as the five largest individual mean MAE increases when permuted (`results/feature_importance.csv`). In paired ablations, removing coordinates raised CV MAE from 50.82 to 53.51 (+2.69); removing ten amenity flags raised it to 51.88 (+1.06). These measure predictive dependence under that fixed model, not causal price effects (`results/feature_ablation.csv`). Among EDA neighborhoods with at least 20 listings, median prices ranged from Torņakalns (53.00, n=55) to Imanta (103.00, n=27); these are unadjusted descriptions, not neighborhood effects (`results/eda_summary.csv`). Association and predictive usefulness do not establish causation; amenity flags mean “listed,” not verified present.

2. **Do regularized regression and Random Forest improve on a median baseline?** On this fixed holdout, the lowest observed MAE among the completed full-test models was `rf_tuned` at 23.87; the median baseline MAE was 36.05. The observed gap was 12.18 units (33.8% of baseline MAE). Tuned RF had MAE 23.87, RMSE 52.21, and R² 0.442. These are one-holdout measurements; small numerical gaps do not establish statistical significance or a universally best model.

3. **Are neighbor methods understandable and competitive?** The selected KNN used property-only features (room type, bedrooms, guest capacity), K=5, and achieved test MAE 39.33; its example neighbors are training listings, and its distances are in transformed feature space, not kilometers (`results/knn_neighbor_examples.csv`). The pure-radius component covered 495/577 test listings (85.8%); covered-only MAE was 40.20. That score is not directly comparable with full-test scores because 82 rows were uncovered. The hybrid does have full coverage, but its complete-test metrics appear in the table. (`results/radius_covered_summary.csv`, `results/metrics/hybrid.json`). Neighbor prices are comparisons, not evidence of an appropriate rate.

4. **Where does the tuned RF make larger errors?** The highest-MAE actual-price band was `(200,infinity)`: n=27, MAE 145.81, mean signed error -139.04. That band made up 78.1% of total squared error. Overall tuned-RF mean signed error was -6.37. Among neighborhoods with at least 10 test listings, tuned-RF MAE ranged from Pleskodāle (7.50, n=11) to Avoti (25.42, n=76); group size and listing composition limit interpretation (`results/error_analysis.csv`). These are post-hoc diagnostics, not model inputs or grounds for retuning on the holdout (`results/error_analysis.csv`).

## Why RF cross-validation and holdout differ

The saved training split's maximum price was 58,412.00 with 12 listings above 500; the test maximum was 792.00 with 3 above 500 (`results/split_diagnostics.csv`). RF validation fold 4 contained a maximum of 58,412.00 and 5 listings above 500; its tuned-RF fold MAE was 152.88, versus much smaller MAEs in the other folds (`results/cv/rf_fold_diagnostics.csv`). This distribution difference is consistent with the very large CV fold variability; it is a contributor supported by these diagnostics, not proof of the entire CV/holdout gap. The historical HW10 RF values (CV MAE about 51.73, test MAE about 24.53) are references, not these newly audited measurements (`results/rf_diagnostics.md`).

## Limitations

The target is an advertised nightly listing price, not a transaction, achieved revenue, demand measure, or optimal rate. The dataset covers one city and one snapshot; currency is unverified. Valid extreme prices were retained. This is a random listing-level split, not a host- or geography-grouped generalization test, and listings from the same host may cross the split. CV fold SD describes observed fold variability, not a confidence interval; selected CV scores are not nested-CV estimates. Subgroup summaries are sensitive to sample size and listing mix. No causal amenity, location, or “best price” claim is supported.

## Handoff for Task 10 and Task 12

- Use Task 04's CV-selected `rf_tuned` as the primary model example: CV MAE 50.82 ± 51.08; held-out n=577, MAE 23.87, RMSE 52.21, R² 0.442. Sources: `results/model_comparison.csv`, `results/metrics/rf_tuned.json`. The median-baseline holdout MAE is 36.05 (`results/metrics/baseline.json`).
- Feature/location handoff: Removing coordinates worsened paired CV MAE by 2.69 units; removing ten amenity flags worsened it by 1.06 (`results/feature_ablation.csv`). Use `results/figures/feature_importance.png`, `location_impact.png`, and `amenity_impact.png` with `results/feature_findings.md`.
- Main failure caveat: actual-price band `(200,infinity)` had n=27, MAE 145.81, and 78.1% of tuned-RF squared error (`results/error_analysis.csv`). Use `results/figures/error_by_price_range.png`.
- Neighbor caveat: Radius-only covered 495/577 listings; covered-only MAE 40.20 is not a full-test score. Hybrid has full coverage and MAE 40.71. Sources: `results/radius_covered_summary.csv`, `results/metrics/hybrid.json`, `results/figures/neighbor_coverage.png`. Keep covered-only radius results separate from the whole-test comparison.
- Consolidated comparison figure: `results/figures/model_comparison.png`; source table: `results/model_comparison.csv`.
