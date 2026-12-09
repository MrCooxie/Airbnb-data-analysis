# What Makes an Airbnb Expensive?

**An analysis of advertised accommodation prices in Riga**<br>
Oliver Hani and Hannes Hani · Project I1 · University of Tartu, Introduction to Data Science, Autumn 2026

[Project repository](https://github.com/MrCooxie/Airbnb-data-analysis) · [Inside Airbnb](https://insideairbnb.com/get-the-data/)

## Project overview

This project investigates which observable listing characteristics are associated with advertised nightly prices in Riga, and how accurately several regression and comparable-listing methods estimate those listed prices. The goal is descriptive and predictive—not to estimate a causal price premium, recommend an optimal rate, or measure bookings or revenue.

The analysis uses the Inside Airbnb Riga snapshot labeled **25 September 2026**. Prices are reported in **dataset price units**: the source metadata does not establish a verified currency. The source contains 3,420 listings; 535 rows without a valid positive price were excluded, leaving 2,885 listings for analysis. Valid positive-price extremes were retained.

### Research questions

1. Which listing characteristics are most useful for predicting advertised nightly price?
2. How do a median baseline, Ridge regression, Random Forest, K-nearest neighbors, and a geographic-neighbor hybrid compare under one shared evaluation protocol?
3. Where are prediction errors largest, and what can nearby listings and neighborhood summaries tell us descriptively?

## Main findings

The primary Random Forest was selected using training-only cross-validation. All complete-model holdout results below use the same 577 listings. MAE is mean absolute error; RMSE penalizes large errors more heavily; R² measures explained variation relative to a constant-mean prediction. All values are in dataset price units.

| Model | Training CV MAE mean ± fold SD | Holdout MAE | Holdout RMSE | Holdout R² |
|---|---:|---:|---:|---:|
| Tuned Random Forest | 50.82 ± 51.08 | **23.87** | 52.21 | 0.442 |
| Original Random Forest | 51.14 ± 51.21 | 24.22 | 52.80 | 0.429 |
| Ridge regression | 57.08 ± 49.80 | 26.86 | 59.12 | 0.284 |
| Median baseline | 61.36 ± 50.82 | 36.05 | 72.39 | -0.073 |
| K-nearest neighbors | 63.37 ± 49.77 | 39.33 | 62.54 | 0.199 |
| Geographic-neighbor / Random Forest hybrid | 69.23 ± 44.58 | 40.71 | 85.61 | -0.501 |

On this fixed holdout, tuned Random Forest MAE was **33.8% lower** than the median baseline MAE. This is a result on one split, not evidence that the model will be best for every listing or future snapshot.

The wide CV fold spread is important context. One training-CV validation fold contained the 58,412-unit training extreme and had tuned-RF MAE 152.88; the final holdout maximum was 792. This tail difference contributes to the large gap between the mean CV MAE and holdout MAE. Fold SD describes variation across these folds, not a confidence interval.

Other findings:

- Bedrooms and guest capacity had the largest individual permutation-importance values in the frozen Random Forest. Removing latitude and longitude raised paired five-fold CV MAE by 2.69 units; removing ten listed-amenity indicators raised it by 1.06. These are model-specific predictive associations, not causal effects.
- In the tuned-RF holdout diagnostics, 27 of 577 listings with actual prices above 200 units contributed 78.1% of total squared error. The expensive tail remains difficult to estimate.
- The selected geographic hybrid used a 0.5 km radius, at least five neighbors, the same room type, and similar known size; it fell back to the original Random Forest where there were too few comparables. The pure-radius component covered 495 of 577 holdout listings (85.8%). Its covered-only MAE is not comparable to full-holdout scores.
- Among neighborhoods with at least 20 listings, unadjusted median advertised prices ranged from 53.0 units in Torņakalns (n=55) to 103.0 in Imanta (n=27). These differences are descriptive and reflect listing composition as well as location.

### Selected figures

**Model comparison.** Both panels show MAE; they use independent horizontal scales. Lower values are better.

![Training cross-validation and final holdout MAE by model](results/figures/model_comparison.png)

**Permutation importance.** Whiskers show pooled population SD across five folds and ten permutations, not a confidence interval. Importance measures reliance of this fitted model, not causation.

![Random Forest permutation importance](results/figures/feature_importance.png)

**Neighborhood map.** Numbered map ranks match the bars. Only neighborhoods with at least 20 listings are ranked; gray indicates fewer or no listings. Medians are unadjusted, and currency is unverified.

![Riga neighborhood median advertised prices](results/figures/neighbourhood_price_choropleth.png)

Additional figures are in [`results/figures/`](results/figures/), including the price distribution, error-by-price-band analysis, actual-versus-predicted values, KNN comparison, and neighbor coverage. Vector versions of the three figures above are available under [`results/figures/vector/`](results/figures/vector/); Canva-sized SVGs are in its `canva/` subdirectory.

## Data and methods

### Data preparation

The detailed listings snapshot is stored at [`data/raw/listings.csv.gz`](data/raw/listings.csv.gz). If it is absent, download the Riga 2026-09-25 detailed listings file from [Inside Airbnb](https://data.insideairbnb.com/latvia/riga/riga/2026-09-25/data/listings.csv.gz) and save it at that path. The preparation script also supports a legacy root-level `listings.csv.gz`.

`src/prepare_data.py` parses the displayed price without converting or assuming currency, retains finite positive-price rows, repairs known neighborhood text, and derives ten amenity indicators plus a superhost indicator. A zero amenity flag means **not listed**, not verified absent. Missing predictor values are retained for fold-local pipeline imputation; target prices are not imputed.

The shared modeling table has 21 columns: listing ID, host ID, neighborhood metadata, the numeric price target, and 17 predictors. IDs, host IDs, and neighborhood names are metadata—not model features. The 17 predictors are:

- Numeric: latitude, longitude, accommodates, bedrooms, review rating.
- Categorical: room type.
- Binary: superhost and ten amenity-listed flags (kitchen, washer, dishwasher, air conditioning, free parking, balcony/patio, elevator, workspace, sauna, hot tub).

Preparation saves `data/processed/listings_cleaned.csv.gz`, `data/processed/modeling_table.csv.gz`, `results/splits.csv`, and `results/split_diagnostics.csv`. The processed tables are derived locally and are not part of the tracked source snapshot.

### Evaluation protocol

- One reproducible 80/20 split: 2,308 training listings and 577 holdout listings, created once with `random_state=42` and reused by every complete model.
- Five-fold shuffled cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) is run on training rows only. Model and preprocessing choices are made from training-fold MAE, not holdout scores.
- Imputation, scaling, and one-hot encoding are fitted inside each model pipeline and each CV fold.
- The primary selection metric is MAE. MAE, RMSE, and R² are reported separately for CV and the holdout, on the original price scale.
- Hyperparameter and configuration selection uses these training folds, so the reported CV summaries are not nested-CV estimates.
- No valid positive-price extremes are removed to improve scores. Outcome-based error bands are post-hoc diagnostics only.

### Compared methods

- **Median baseline:** predicts the training-set median price.
- **Ridge regression:** log-transformed target, fold-fitted numeric imputation and scaling, one-hot room type, and training-CV selection over five alpha values.
- **Random Forest:** log-transformed target and fold-fitted preprocessing. The original reference uses 200 trees; the tuned search evaluates 24 configurations over tree count, depth, leaf size, and feature fraction.
- **K-nearest neighbors:** compares three pre-specified feature sets and several neighbor counts/weightings. Distances are Euclidean distances in transformed feature space, not geographic kilometers. The selected model uses property-only features, K=5, and uniform weights.
- **Geographic radius and hybrid:** haversine distance in kilometers, with same-room-type and stricter similar-size comparability rules. Radius settings are selected on training folds. The hybrid uses the fixed original-RF configuration as fallback; an incomplete pure-radius score is reported only for covered listings.
- **Feature analysis:** ten-repeat permutation importance and paired feature-group ablations on the same training folds, with the selected Random Forest settings frozen.
- **Error analysis:** post-hoc summaries of saved tuned-RF predictions; it does not retrain the model or alter the split.

## Reproducing the analysis

Use Python 3.10 or later. Run commands from the repository root so the `src` modules resolve project-relative paths.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file supplies NumPy, pandas, scikit-learn, ftfy, and Matplotlib. The raw listings snapshot is already included in the repository. Run the pipeline in dependency order:

```bash
python -m src.prepare_data
python -m src.explore_data
python -m src.visualize_data
python -m src.train_regression
python -m src.tune_random_forest
python -m src.train_knn
python -m src.radius_neighbors
python -m src.analyze_errors
python -m src.feature_analysis
python -m src.evaluate_models
```

`src.tune_random_forest` performs the 24-configuration search. The other model and analysis commands use the saved split and the artifacts produced by their prerequisites. They write derived tables, metrics, figures, and Markdown findings under `results/`; data preparation writes processed tables under `data/processed/`.

### Optional neighborhood map

The choropleth also needs Riga neighborhood boundaries in GeoJSON format. Obtain the neighborhood GeoJSON from the [Inside Airbnb data portal](https://insideairbnb.com/get-the-data/) and place it at either `data/raw/neighbourhoods.geojson` or `data/raw/neighbourhoods(2).geojson`. Then run:

```bash
python -m src.plot_neighbourhood_prices
```

The map script reports an actionable error if neither boundary file is present. It writes the map to `results/figures/neighbourhood_price_choropleth.png` and its aggregate table to `results/neighbourhood_price_map_summary.csv`.

## Repository guide

### Source code

| File | Purpose |
|---|---|
| `src/__init__.py` | Marks `src` as the importable analysis package. |
| `src/project_config.py` | Central paths, snapshot label, seed, split, target, metadata, and ordered feature contract. |
| `src/data_utils.py` | Validates and loads the modeling table and split; aligns features, targets, and metadata by listing ID. |
| `src/prepare_data.py` | Parses and filters the raw target, creates the modeling table and fixed split, and records split diagnostics. |
| `src/explore_data.py` | Descriptive price, room-type, neighborhood, and amenity summaries, figures, and findings. |
| `src/visualize_data.py` | Four-panel overview of prices, categories, neighborhoods, split, and a small modeling-table preview. |
| `src/train_regression.py` | Fits the median baseline and Ridge regression; writes metrics, fold scores, and holdout predictions. |
| `src/tune_random_forest.py` | Evaluates the original Random Forest and runs the 24-setting training-only tuning search. |
| `src/train_knn.py` | Compares KNN feature sets and hyperparameters; writes selected-model outputs and neighbor examples. |
| `src/radius_neighbors.py` | Runs geographic-radius coverage analysis and the full-coverage hybrid with fixed Random Forest fallback. |
| `src/feature_analysis.py` | Computes frozen-model permutation importance and paired coordinate/amenity ablations. |
| `src/analyze_errors.py` | Validates and summarizes saved tuned-RF residuals by price band, neighborhood, and room type. |
| `src/evaluate_models.py` | Reconciles saved metrics/predictions across models, then writes the comparison table, figure, audit, and conclusions. |
| `src/plot_neighbourhood_prices.py` | Joins neighborhood GeoJSON boundaries to listing medians and produces a numbered map/ranking. |

### Data, notebooks, and results

- `data/raw/`: source listings snapshot.
- `data/processed/`: locally generated cleaned and modeling tables.
- `notebooks/homework/IDS2026_HW07.ipynb` and `IDS2026_HW10.ipynb`: course notebooks retained as project background and reference; the scripts above are the reproducible analysis entry points.
- `results/splits.csv` and `results/split_diagnostics.csv`: shared membership and distribution summary.
- `results/metrics/`, `results/cv/`, and `results/predictions/`: model metrics, fold-level results, and per-listing holdout predictions.
- `results/figures/`: EDA, modeling, feature, error, and neighborhood figures.
- `results/*.md`: findings and interpretation for EDA, Random Forest tuning, KNN, geographic neighbors, feature analysis, error analysis, and final comparison.

The analysis is predictive and descriptive. A listed nearby price is a comparison, not a recommendation; neighborhood medians and feature importance do not establish causal effects. The single-city, single-snapshot, listing-level split may include multiple listings from one host across training and holdout. Small groups, the extreme price tail, and unverified currency limit generalization and interpretation.
