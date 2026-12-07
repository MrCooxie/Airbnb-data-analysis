# Feature importance and controlled ablations — frozen rf_tuned

## Reproduction and protocol
- Run from the repository root: `python -m src.feature_analysis` with `requirements.txt` installed. No model binary is loaded.
- Inside Airbnb Riga snapshot 2026-09-25; baseline Git HEAD `1717b750b9037168c2b35c9f5b39ed98ecb97fb2`. Canonical saved `results/splits.csv`, n_train=2308. All valid positive-price extremes retained, maximum 58412. No target clipping, filtering, resplit or target imputation.
- Exactly 17 ordered CORE_FEATURES for the full model. Metadata/identifiers are never predictors. Frozen Task 04 selected parameters: `{"max_depth": null, "max_features": 0.7, "min_samples_leaf": 1, "n_estimators": 100, "n_jobs": 1, "random_state": 42}`. No tuning or model selection here.
- Shared Task 04 pipeline: numeric median imputation (including binary flags), room_type OneHotEncoder(handle_unknown='ignore'), log1p target/expm1 inverse. Fresh fold-local fitting, original-scale MAE. No double inverse transform.
- Identical five shuffled training KFold memberships, seed 42, across all variants. Membership hashes in `feature_ablation_folds.csv` hash validation positional indices in canonical training source order, not identifiers. Each variant is refit once/fold (15 fits total); the full fold refits are reused for importance.
- Permutation importance: scikit-learn scoring='neg_mean_absolute_error', all 17 raw input columns (room_type jointly before OHE), ten repeats, random_state=42 **reset in each of five validation folds**, all validation rows. 850 recorded increases = 17 × 5 × 10. Increase = baseline negative-MAE score minus permuted negative-MAE score = permuted MAE minus baseline MAE. Negative values are retained.
- Importance mean and SD pool 50 equally weighted fold/repeat increases per feature; SD is population ddof=0 across all 50, combining between-fold and within-fold permutation variation. These are correlated measurements, not 50 independent datasets, not SEM or a confidence interval. CV mean/SD equally weight five fold MAEs (population ddof=0); paired differences are ablated minus full within each fold.
- Only training features/targets compute the experiments. Shared data loaders validate the full input-table contract, then all holdout arrays are discarded. No holdout predictions/evaluation. Prior EDA and Task 06 outputs are read only as descriptive context after experiments, never to choose parameters, features or thresholds.
- Exact selected Task 04 mean, population SD and all five selected fold MAEs were verified (rtol=1e-10, atol=1e-9) before any outputs were written.
- Resource policy: forest n_jobs=1, permutation n_jobs=1, native threadpool limits=1, sequential fold/variant refits.

## Observed importance (dataset price units)
Top five mean increases ± pooled SD: **Bedrooms +6.9199 ± 0.8909; Guest capacity +4.0060 ± 1.0595; Longitude +2.4591 ± 0.6098; Latitude +1.6499 ± 0.4191; Review rating +1.4053 ± 0.4743**.

Bedrooms: +6.919936 ± 0.890867; guest capacity: +4.006027 ± 1.059522. These are predictive dependencies of this model, not causal price premiums. Bedrooms/capacity can substitute for each other and interact; single-feature permutations can understate shared information or create unrealistic combinations. Coordinates and amenities can likewise correlate. Neither a low nor negative importance proves a feature intrinsically useless, and individual importances need not sum to a group-ablation effect.

## Controlled ablations
All selected RF hyperparameters are fixed, including max_features=0.7. Because the number of encoded inputs changes, the absolute number of candidate predictors per split may change; this is a fixed-policy comparison, not separately optimized models. The coordinate ablation drops exactly latitude/longitude (15 inputs). The amenity ablation drops exactly ten has_* indicators (7 inputs), retaining is_superhost.

| Configuration | Inputs | CV MAE mean | Population SD | Paired removal-minus-full mean | Paired delta SD |
|---|---:|---:|---:|---:|---:|
| full | 17 | 50.818811 | 51.080250 | +0.000000 | 0.000000 |
| without_coordinates | 15 | 53.505121 | 50.739722 | +2.686309 | 0.392629 |
| without_amenities | 7 | 51.876813 | 51.052051 | +1.058001 | 0.274685 |

**Location:** including this group helped mean training-CV MAE by 2.686309 units relative to removing it. Paired removal-minus-full deltas, folds 1–5: +2.568882, +2.698634, +3.033875, +2.014329, +3.115827. This is the observed fixed-policy result, not a significance or causality claim.

**Amenities:** including this group helped mean training-CV MAE by 1.058001 units relative to removing it. Paired removal-minus-full deltas, folds 1–5: +0.865581, +0.734744, +1.528909, +0.999822, +1.160950. This is the observed fixed-policy result, not a significance or causality claim.

## Cross-checks (context only, not selection evidence)
- `results/eda_summary.csv` and `eda_findings.md`: neighborhoods with n≥20 have medians from Torņakalns 53.00 (n=55) to Imanta 103.00 (n=27). Unadjusted neighborhood differences are compatible with location signal but do not guarantee coordinate ablation improvement. Coordinates are approximate, not neighborhood identity, addresses or a causal neighborhood effect; listing composition and spatial sample density matter.
- EDA's amenity medians are unadjusted associations. Listed sauna/hot-tub groups are rare; zero means **not mentioned**, not verified absent. Conditional individual importance and joint amenity ablation answer different questions; do not assume every flag is useful.
- `results/error_analysis.csv` and `error_analysis.md` use frozen held-out predictions: highest-MAE actual-price band is (200,infinity) (n=27, MAE=145.81, bias=-139.04). Neighborhood errors also vary with composition/small samples. These existing holdout diagnostics provide context only; none are used in fold experiments or any feature/parameter choice. No new test metric is computed here.

## Limits
The validation fold containing the 58412-unit training extreme has a large original-scale MAE; see per-fold maxima, counts above 500 and matched MAEs in `feature_ablation_folds.csv`. Log-target fitting reduces training-tail influence but original-unit scoring retains large validation errors. The extreme is not removed. Fold SD is variability, not uncertainty of a future price or a CI; no formal significance claim is made. These training validation folds were previously used for Task 04 hyperparameter selection, so this is not nested CV and not an unbiased independent evaluation of a newly selected model. No deployed model or feature set is selected, and existing RF metrics, predictions, binaries, split and processed data remain unchanged. Listing-level random splits may share hosts; these are neither geographic nor host-grouped generalization tests. Prices are advertised nightly listing prices, not transactions, realized revenue, demand or optimal rates; dataset price units do not establish currency.

## Figure captions and handoff for comparison / poster
- `results/figures/feature_importance.png`: frozen selected rf_tuned, train n=2308, snapshot 2026-09-25; bar lengths and top-five labels show mean original-price-scale validation MAE increase after permutation. Whiskers show pooled population SD over 50 fold/repeat estimates (not a CI); negative values are retained. This is predictive dependence, not causal contribution. The figure is rendered from `feature_importance.csv`; annotations do not alter estimates.
- `results/figures/location_impact.png`: full 17 vs without coordinates 15, fixed parameters and paired training folds; CV MAE mean/population SD and all per-fold pairs. The signed quantified location insight is in the ablation table above; positive removal-minus-full favors retaining location.
- `results/figures/amenity_impact.png`: full 17 vs without ten amenity flags 7, identical protocol. Original-unit MAE with all extremes retained.
- `results/feature_importance.csv`: 17 summary rows. `results/feature_permutation_folds.csv`: all 850 fold/repeat records with baseline, permuted MAE and signed increase.
- `results/feature_ablation.csv`: 3 configuration rows, feature lists, frozen settings, protocol, means/SDs, all five fold MAEs and paired deltas. `results/feature_ablation_folds.csv`: 15 configuration/fold rows with sample counts, tail diagnostics, MAE, paired delta and membership hash. No raw listing or host identifiers are exported.

## Runtime and SHA-256 provenance
Versions: `{"joblib": "1.6.0", "matplotlib": "3.11.2", "numpy": "2.4.6", "pandas": "3.1.2", "python": "3.11.15", "scikit-learn": "1.9.1", "threadpoolctl": "3.8.0"}`.

| Read input / implementation dependency | SHA-256 |
|---|---|
| `data/processed/modeling_table.csv.gz` | `c6073f5ce3e99cf4101c609f544475357e4a54af0b2ef6139bed19a9873e2a69` |
| `results/splits.csv` | `a789d1f3a11b0934fb8fa8e7411ca1cfb40aa5d29ab1a865d452017f8944f678` |
| `results/metrics/rf_tuned.json` | `9983a7d70de4a9d3886428d786152f73febbc0d33df90eba7753185c4326017c` |
| `results/cv/rf_tuned.csv` | `72445298f7953ab1fe990b6abe8dcf9176fc2bbec1784a62f6ab5aceefc9fd79` |
| `results/eda_summary.csv` | `f5435151abcb7cf693329afb862ba1308a27f8e1b8f4c03ae49969e7ed0e3d99` |
| `results/eda_findings.md` | `5e5d3fefc735b5495d21de1b730e58a7bfb425ccd96135b7ea1f3df6f55bb5f1` |
| `results/error_analysis.csv` | `5cb7668cc569b075a8002a21e2b3c20b6cbe2478d198b53fcfbc1f949ab91104` |
| `results/error_analysis.md` | `4d54bd1426283f3ed31f7f557a61cf6016c7d0ce4872362183f4e3eda6fc0db7` |
| `src/feature_analysis.py` | `5a47d20fdb79ec36c80a959ee59976949a59b2e7c475360d673efb34514e64f6` |
| `src/data_utils.py` | `abfd56ef79be136645b048392e31bdaed142a317c110126c89ff5d9c86583eed` |
| `src/project_config.py` | `1da5f19dd35315e980e5a9cd8b310c0e2d897953fb15ba0928452edb4dc3cadc` |
| `src/tune_random_forest.py` | `26c19f4a79478f6f1f61c206a6c6161d3fbc85ecf02a5a4f801d85b64cde28f9` |
| `src/train_regression.py` | `5464494b324221e02465bfe53942ff2360e05941d40f14163efccae140c398ed` |
| `requirements.txt` | `0919b22f1ba9301c9c15eb3f4af7092eb9982864ddde50ddeb3ceb6585298235` |
