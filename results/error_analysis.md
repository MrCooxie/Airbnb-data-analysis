# Prediction error analysis — rf_tuned

## Methodology and reproduction

Inside Airbnb Riga snapshot label 2026-09-25 (notebook-observed last_scraped may be 2026-09-28). Frozen rf_tuned predictions, held-out n=577, train n=2308. One observation is one listing.
Run from the repository root: `python -m src.analyze_errors` after Task 04. Only this module's CSV, Markdown and four PNG files are written. No retraining, model selection, new predictions, preparation pipeline, resplitting, clipping, target imputation or outlier removal occurs.
IDs are loaded as unique nonempty strings, and prediction membership must exactly equal the saved test IDs. Metadata/capacity is joined one-to-one by ID (not row order); actual prices, room types, normalized neighborhoods and bedrooms must agree with the source. Processed metadata is preferred; a read-only raw-column fallback is available. Unicode repair reuses src.explore_data._labels (ftfy plus two known spelling corrections), in memory only.
Saved signed_error is checked against predicted minus actual; absolute_error against its absolute value. Actuals must be positive finite and predictions nonnegative finite, on the original target scale, validated against source targets and Task 04 original-scale metrics. No inverse transformation is applied here. Reconciliation tolerance: rtol=1e-09, atol=1e-08. Bias is recomputed; Task 04 JSON does not require a bias field.
Recomputed MAE=23.868040679491, JSON=23.868040679491; recomputed RMSE=52.210338104430, JSON=52.210338104430; mean signed error=-6.371093580410 dataset price units.
`error_analysis.csv` is tidy by section/group: overall, price_band, neighborhood, room_type. n is the group count; mae, median_abs_error, mean_signed_error, rmse and median_actual_price use dataset price units. sum_squared_error uses squared units; squared_error_share divides group SSE by overall SSE (0 when all errors are zero). plot_eligible marks chart inclusion; all groups remain exported. Empty bands have n=0, SSE/share=0 and undefined statistics blank. Actual-price bands are (0,50], (50,100], (100,200], (200,infinity), right-closed at finite boundaries, strictly post-hoc and never model inputs or a reason to tune on this holdout.

## Evidence-based findings

1. **Overall bias:** mean signed error -6.37 indicates net underestimation; MAE 23.87, median absolute error 13.89 and RMSE 52.21. The difference between MAE and RMSE reflects the greater weight of large residuals, not an uncertainty interval.
2. **Actual-price bands:** (0,50]: n=117, MAE 16.20, bias 15.95, RMSE 21.28; (50,100]: n=320, MAE 13.50, bias 2.18, RMSE 18.58; (100,200]: n=113, MAE 32.03, bias -22.00, RMSE 40.03; (200,infinity): n=27, MAE 145.81, bias -139.04, RMSE 213.29. These outcome-defined comparisons are diagnostic, not prospective performance guarantees.
3. **Costly listings and squared error:** actual price >200 accounts for 27/577 listings (4.68%) but 78.09% of total squared error. The largest 5 absolute-error cases contribute 63.51% of total squared error. These valid extremes remain in every evaluation metric.
4. **Neighborhoods with n≥10:** 9/34 named/observed groups are chart-eligible, covering 511/577 test listings. Eligible-group MAE ranges from Pleskodāle (7.50, n=11, bias -0.72, median actual 63.00) to Avoti (25.42, n=76, bias -12.39, median actual 60.38). Differences may reflect listing composition; even n≥10 is uncertain. Smaller or missing-name groups are exported but not ranked in the chart.
5. **Room types:** Entire home/apt: n=542, MAE 23.46, bias -6.02, RMSE 50.58, 88.17% of total squared error; Private room: n=33, MAE 31.08, bias -13.46, RMSE 75.01, 11.80% of total squared error; Shared room: n=2, MAE 14.73, bias 14.73, RMSE 14.78, 0.03% of total squared error. Squared-error shares measure contribution, not per-listing difficulty; common groups have greater exposure. Singleton and other small categories cannot establish stable differences or a reliable room-type ranking.

## Full actual-price-band statistics

| group | n | mae | median_abs_error | mean_signed_error | rmse |
|---|---|---|---|---|---|
| (0,50] | 117 | 16.20 | 13.68 | 15.95 | 21.28 |
| (50,100] | 320 | 13.50 | 9.81 | 2.18 | 18.58 |
| (100,200] | 113 | 32.03 | 26.08 | -22.00 | 40.03 |
| (200,infinity) | 27 | 145.81 | 102.06 | -139.04 | 213.29 |

## Largest absolute-error cases (anonymized)

Case labels are local diagnostic aliases, with no raw listing/host IDs, URLs, names or addresses. Sorted by descending absolute error, ties resolved deterministically by internal string ID. Bedrooms/capacity are source values, not imputed; — denotes missing. Unmeasured characteristics, unusual advertised offers or data quality could explain residuals; this analysis cannot establish why a specific listing differs.

| case | actual_price | predicted_price | absolute_error | room_type | neighbourhood_fixed | bedrooms | accommodates |
|---|---|---|---|---|---|---|---|
| Case01 | 792.00 | 151.80 | 640.20 | Entire home/apt | Centrs | 2.00 | 6.00 |
| Case02 | 713.50 | 131.18 | 582.32 | Entire home/apt | Avoti | 3.00 | 6.00 |
| Case03 | 517.00 | 115.21 | 401.79 | Private room | Mīlgrāvis | 4.00 | 9.00 |
| Case04 | 469.00 | 232.94 | 236.06 | Entire home/apt | Šķirotava | 4.00 | 12.00 |
| Case05 | 330.33 | 149.40 | 180.93 | Entire home/apt | Centrs | 4.00 | 7.00 |

## Figure captions

- `figures/actual_vs_predicted.png`: rf_tuned · snapshot 2026-09-25 · held-out n=577. Left: all test listings, equal axes and perfect-prediction line. Right: clearly labeled visual zoom, both axes 0–193.78 (95th percentile actual), 33 points outside view only; all extremes retained in evaluation. Axes show actual/predicted advertised nightly listed prices in dataset units.
- `figures/error_by_price_range.png`: rf_tuned · snapshot 2026-09-25 · held-out n=577. All four actual-price bands with MAE, RMSE and n; empty bands explicitly identified. No evaluation exclusions; outcome grouping is post-hoc only.
- `figures/error_by_neighborhood.png`: rf_tuned · snapshot 2026-09-25 · held-out n=577. Only named groups with n≥10, sorted by MAE with counts; 25 groups / 66 listings hidden in this chart, not removed from evaluation or CSV. Unicode labels normalized; no ranking of tiny groups.
- `figures/error_by_room_type.png`: rf_tuned · snapshot 2026-09-25 · held-out n=577. All observed room types with MAE, RMSE and counts; no evaluation exclusions. A singleton bar is descriptive of one listing, not an estimated population effect.

## Limits and scientific interpretation

Dataset price units are not asserted to be EUR or another verified currency. The target is advertised nightly listing price, not achieved revenue, transactions, demand, or an optimal rate. Comparisons are predictive/descriptive associations, not causal effects. This single random listing-level holdout is not an uncertainty estimate and may share hosts with training. Small groups, composition differences and expensive outliers limit generalization. No confidence intervals, statistical significance, or evidence that these diagnostics warrant retuning is claimed.

## Provenance

Runtime: Python 3.11.15; numpy 2.4.6; pandas 3.1.2; scikit-learn 1.9.1; matplotlib 3.11.2; ftfy 6.3.1.
SHA-256 digests of read inputs and analysis dependencies (relative paths, no local home paths). Task 04 metrics record the frozen model parameters; split seed remains 42. The code hash identifies the exact analysis implementation independently of an uncommitted branch state.

| Path | SHA-256 |
|---|---|
| `results/predictions/rf_tuned.csv` | `aad87746cb63fbe22faf9aefb3df180b3f5af0dd644f9c4b86b977dfc9ad735c` |
| `results/metrics/rf_tuned.json` | `9983a7d70de4a9d3886428d786152f73febbc0d33df90eba7753185c4326017c` |
| `results/splits.csv` | `a789d1f3a11b0934fb8fa8e7411ca1cfb40aa5d29ab1a865d452017f8944f678` |
| `data/processed/modeling_table.csv.gz` | `c6073f5ce3e99cf4101c609f544475357e4a54af0b2ef6139bed19a9873e2a69` |
| `src/analyze_errors.py` | `2f4b94f25851d1ad34ec2086e8e5a596116039e27328e482959bd894d5302fe3` |
| `src/project_config.py` | `1da5f19dd35315e980e5a9cd8b310c0e2d897953fb15ba0928452edb4dc3cadc` |
| `src/data_utils.py` | `abfd56ef79be136645b048392e31bdaed142a317c110126c89ff5d9c86583eed` |
| `src/explore_data.py` | `5d5389ffe45b85b5f072b2079e22e88541708771efebfc015899c57fc04dbee7` |
| `src/prepare_data.py` | `197389382eb39ac773881914f4516e4c1c73d6abc224c96d2fd7640469c140b2` |
