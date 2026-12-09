# Riga neighborhood price maps

## Interpretation and method

Frozen Inside Airbnb Riga snapshot **2026-09-25**: **577 held-out listings**, **2,885 source listings**, and all **58 source boundary geometries**. No training or resplitting.
`python -m src.map_neighborhood_prices` validates saved rf_tuned predictions using `src.analyze_errors.validate_predictions`: exact unique string-ID test membership, source targets and normalized metadata by ID, signed/absolute errors, and original-scale saved MAE/RMSE. Reconciled MAE **23.868040679491**, RMSE **52.210338104430**.
The primary score is `100 * (actual_price - predicted_price) / predicted_price` per held-out listing; then the **median of those individual percentages** per normalized neighborhood. It is not a ratio of medians or a mean. Positive means advertised above the model; negative means advertised below it. Every denominator must be strictly positive and finite. No epsilon, clipping, target repair, outlier removal, new predictions, or spatial interpolation is used.
This is **not objective price fairness**, transaction value, an optimal rate, or a causal location effect. Residuals can reflect omitted features, model error and listing composition. The single holdout is not a confidence interval; n≥10 does not establish significance. No host IDs, listing IDs or addresses are exported. Numbered map markers identify polygons, not listing locations.
The companion map is median advertised nightly price of **all 2,885 source listings**, training and test together, with its independent **n≥20** threshold and sequential color legend. Prices use **dataset units; currency is not independently verified**. It is descriptive, not a held-out model evaluation.

## Display inclusion and full join audit

- **Model-relative gap**: 9 colored / 58 total regions; 511/577 listings in colored regions; 49 gray regions (24 with zero listings, 25 with 1–9); 66 listings below threshold. No evaluation exclusion.
- **Median advertised price**: 13 colored / 58 total regions; 2664/2885 listings in colored regions; 45 gray regions (12 with zero listings, 33 with 1–19); 221 listings below threshold. No evaluation exclusion.
- Boundary/listing names both use `src.explore_data._labels` (ftfy plus the two existing exact repairs). Both held-out and all-source joins have **zero unmatched labels**. Duplicate normalized boundaries, missing names, invalid/null geometries and any unmatched listing name fail explicitly.
- **37/58** source boundary labels required in-memory Unicode repair. Exact raw GeoJSON bytes are retained. The CSV includes all 58 boundary rows, including count 0, missing medians as blank, eligibility flags, raw names and repaired names.
- Thin white edges are genuine source polygons; holes and every MultiPolygon component are retained. Ring orientation is normalized in memory solely for correct vector nonzero-fill holes. No guessed grid, point cloud, or external raster basemap is used.
- Coordinates are longitude/latitude from GeoJSON. Projection is a local equirectangular display: `x = (lon - 24.1) * cos(56.95 degrees)`, `y = lat - 56.95`. Equal axis scale; no metric distance claim or scale bar. City context shows all 58 regions; the dashed box is the detail extent. Detail bounds enclose every eligible region, not only the central core.
- Primary colors are symmetric about exactly zero; the limit is the ceiling of the largest eligible absolute median (no clipping). Teal = below model, coral = above model. Companion colors span the full eligible median-price range. Gray means below the map-specific count threshold or no listings, not a zero price/gap. All observations contribute to CSV summaries; extremes are retained, and listing-level records are not publicly exported.

## Eligible model-relative results

| Neighborhood | Held-out n | Median gap (%) |
|---|---:|---:|
| Avoti | 76 | -3.307475 |
| Brasa | 13 | +15.742408 |
| Centrs | 205 | -2.803237 |
| Grīziņkalns | 30 | +0.324664 |
| Maskavas forštate | 24 | +4.359423 |
| Pleskodāle | 11 | +1.179963 |
| Torņakalns | 16 | -11.815947 |
| Vecpilsēta | 111 | -1.101544 |
| Āgenskalns | 25 | +6.135566 |

## Eligible all-source median-price results

| Neighborhood | Source n | Median advertised price (dataset units) |
|---|---:|---:|
| Avoti | 402 | 65.000000 |
| Brasa | 62 | 62.500000 |
| Centrs | 977 | 75.250000 |
| Grīziņkalns | 135 | 54.500000 |
| Imanta | 27 | 103.000000 |
| Maskavas forštate | 131 | 60.670000 |
| Pleskodāle | 43 | 58.000000 |
| Purvciems | 42 | 64.000000 |
| Pētersala-Andrejsala | 29 | 70.000000 |
| Teika | 47 | 65.000000 |
| Torņakalns | 55 | 53.000000 |
| Vecpilsēta | 602 | 80.000000 |
| Āgenskalns | 112 | 68.250000 |

## Source and reproducibility

Boundary source: **Inside Airbnb**, matching Riga 2026-09-25 snapshot. URL: https://data.insideairbnb.com/latvia/riga/riga/2026-09-25/visualisations/neighbourhoods.geojson
Frozen boundary SHA-256: `42e970c772f444bbe5844949d1a2ef3fcafd82a5730d05200c0dabcb94d4d099` (104,160 bytes; 58 features). Public boundary data saved without modification at `data/reference/riga_neighbourhoods.geojson`; source metadata at `data/reference/riga_neighbourhoods.source.json`.
If reference data is missing, run `python -m src.map_neighborhood_prices --download-boundaries`. Download requires the exact recorded SHA-256; it will never overwrite a mismatching existing reference. Ordinary reproduction is offline. No new dependencies are required beyond existing project plotting/data libraries.
Outputs: `results/neighborhood_price_map.csv`, this report, and `results/figures/neighborhood_price_gap.{svg,pdf,png}` plus `results/figures/neighborhood_median_price.{svg,pdf,png}`. SVG and PDF contain vector polygons and text (no raster layers); PNG is 300 DPI. These map-only outputs are the only files regenerated.

### Input and implementation SHA-256

| Path | SHA-256 |
|---|---|
| `results/predictions/rf_tuned.csv` | `aad87746cb63fbe22faf9aefb3df180b3f5af0dd644f9c4b86b977dfc9ad735c` |
| `results/metrics/rf_tuned.json` | `9983a7d70de4a9d3886428d786152f73febbc0d33df90eba7753185c4326017c` |
| `results/splits.csv` | `a789d1f3a11b0934fb8fa8e7411ca1cfb40aa5d29ab1a865d452017f8944f678` |
| `data/processed/modeling_table.csv.gz` | `c6073f5ce3e99cf4101c609f544475357e4a54af0b2ef6139bed19a9873e2a69` |
| `data/reference/riga_neighbourhoods.geojson` | `42e970c772f444bbe5844949d1a2ef3fcafd82a5730d05200c0dabcb94d4d099` |
| `data/reference/riga_neighbourhoods.source.json` | `a30494cd2e9e07e8d4701dccbe1168311d35f82405628961b3b2d1a95de8eefe` |
| `src/map_neighborhood_prices.py` | `a58454ba57ebf3b1bca4542e5f3dfe9ea48ce38e86d25edf3083284de880f0e0` |
| `src/analyze_errors.py` | `2f4b94f25851d1ad34ec2086e8e5a596116039e27328e482959bd894d5302fe3` |
| `src/data_utils.py` | `abfd56ef79be136645b048392e31bdaed142a317c110126c89ff5d9c86583eed` |
| `src/explore_data.py` | `5d5389ffe45b85b5f072b2079e22e88541708771efebfc015899c57fc04dbee7` |
| `src/prepare_data.py` | `197389382eb39ac773881914f4516e4c1c73d6abc224c96d2fd7640469c140b2` |
| `src/project_config.py` | `1da5f19dd35315e980e5a9cd8b310c0e2d897953fb15ba0928452edb4dc3cadc` |
