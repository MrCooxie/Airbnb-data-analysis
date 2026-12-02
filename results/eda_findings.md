# Task 02 — descriptive EDA findings

## Provenance and reproduction

Inside Airbnb Riga detailed listings, snapshot label 2026-09-25; project notebook notes last_scraped may be 2026-09-28. Analysis source: `data/raw/listings.csv.gz` (read-only raw fallback). Original-price audit source: `data/raw/listings.csv.gz`.
Run from the repository root: `python -m src.explore_data` (dependencies: `requirements.txt`). Paths are resolved from shared project configuration, not the working directory.
Runtime: Python 3.14.9; numpy 2.5.5; pandas 3.1.2; scikit-learn 1.9.1; ftfy 6.3.1; matplotlib 3.11.2; pytest 9.2.0. No random sampling or fitting is performed.
Task 01's processed table is preferred when present; otherwise only price parsing, Unicode repair, and the ten HW10 amenity indicators are computed in memory using Task 01's parsers/patterns. No prepared data or splits are written.
EDA-local label normalization applies ftfy.fix_text, then an exact known-label mapping for two residual spellings that ftfy 6.3.1 leaves unchanged: escaped source `Beberbe\u00c4\u00b7i` → Beberbeķi (source UTF-8 hex `42656265726265c384c2b769`), and `\u00c5\u00a0\u00c4\u00b7irotava` → Šķirotava (source UTF-8 hex `c385c2a0c384c2b769726f74617661`; U+00A0 is a nonbreaking space). These are semantic label corrections before descriptive aggregation in either source mode, not blanket encoding conversion. Clean names are unchanged and normalization is idempotent. No predictive features, targets, schemas, shared code, Task 01 artifacts, or source data are changed.

Original listings: 3,420; retained valid positive finite prices: 2,885; missing or unparseable prices: 535; nonpositive prices: 0. Original counts refer to raw input; subgroup frequencies and all price statistics refer to the analysis source's retained rows.
In `eda_summary.csv`, `section`/`group` identify rows; `n` is frequency and `share` uses all retained listings as denominator. Audit counts are separate, blank when unknown; q01/q25/q75/q95/q99 use pandas' linear-interpolated quantiles. Empty amenity groups have n=0 and no price statistics; all named and missing neighborhood/room groups are exported.

## Plot captions and observations

### Price distribution — `figures/price_distribution.png`
Across all 2,885 valid-price listings, mean advertised nightly price is 109.00, median 71.00, and maximum 58,412.00 dataset units (25th/75th percentiles 53.00/99.00). The right-hand ≤99th-percentile visual zoom ends at 356.16 and hides 29 extremes for plotting only; the left log-scale histogram and all descriptive statistics retain every positive finite target, and no model dataset is filtered.

### Room types — `figures/room_type_prices.png`
Entire home/apt: n=2,707, median 71.50; Private room: n=174, median 51.00; Shared room: n=3, median 25.00; Hotel room: n=1, median 71.89 dataset units. All categories, including rare or missing ones, remain; outlier markers are hidden in the box plot only, and small groups should not be over-interpreted.

### Neighborhoods — `figures/neighborhood_prices.png`
Among 13 named neighborhoods meeting n ≥ 20 (2,664 listings), medians range from Torņakalns (53.00, n=55) to Imanta (103.00, n=27) dataset units. Unicode names are repaired before aggregation; smaller and missing-name groups remain in the CSV but not this chart, and differing listing composition may explain differences.

### Amenities — `figures/amenity_prices.png`
Listed counts range from has_sauna (n=55) to has_kitchen (n=2,778); each of the ten flags is compared with its not listed complement using valid-target rows only. The following complete table supplies the chart's median/count values; these unadjusted differences are not causal and may reflect room type, size or location rather than amenities themselves.

| Amenity flag | Listed n | Listed median | Not listed n | Not listed median |
|---|---:|---:|---:|---:|
| has_kitchen | 2,778 | 71.00 | 107 | 70.00 |
| has_washer | 2,469 | 73.61 | 416 | 57.25 |
| has_dishwasher | 1,086 | 87.75 | 1,799 | 64.00 |
| has_air_conditioning | 422 | 90.00 | 2,463 | 69.00 |
| has_free_parking | 1,033 | 70.00 | 1,852 | 72.00 |
| has_balcony_or_patio | 356 | 89.00 | 2,529 | 69.20 |
| has_elevator | 550 | 80.00 | 2,335 | 69.00 |
| has_workspace | 1,472 | 77.00 | 1,413 | 66.00 |
| has_sauna | 55 | 127.67 | 2,830 | 70.29 |
| has_hot_tub | 83 | 109.00 | 2,802 | 70.00 |

## Scientific limitations

Prices are advertised nightly listing prices in dataset units, not verified currency, realized revenue, demand, or optimal rates. One observation is one listing, not a booked night. Missing targets are not imputed; no positive-price outliers are dropped or winsorized. Counts/medians are descriptive, without uncertainty intervals or adjustment for confounding.
Amenity 0 means not listed, not verified unavailable. Missing or malformed amenity arrays are interpreted by Task 01's parser as no listed amenities; in raw fallback, missing arrays=0, malformed arrays=0. Processed tables do not retain parsing diagnostics, so these audit counts are unknown in processed mode.
EDA covers all retained rows for description only. It does not choose features, thresholds, or models from the holdout; future feature/model selection must use training-only cross-validation and preserve Task 01's split and all valid targets.
