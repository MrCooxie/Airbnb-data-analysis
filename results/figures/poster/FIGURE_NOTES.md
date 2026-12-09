# Clean poster figure notes

Reproduce: `python -m src.export_clean_poster_figures`

These are poster-only copies of the original live renderers. Only figure-level text below y=0.12 is hidden; axes, labels, legends, thresholds, headers, values, error bars, map geometry and color limits are unchanged. Tight bounding boxes trim outside whitespace without stretching the drawing. PNGs are 300 DPI; SVG text is editable and PDFs embed TrueType fonts.

## Final poster attribution and caveats

Place the Inside Airbnb Riga source/snapshot attribution once in the final Canva poster footer. Do not discard the scientific qualifications below when writing the poster captions. Model-relative gaps are not objective fairness or causal effects; the all-source median-price map is descriptive and is not a held-out evaluation. Prices use dataset units; currency is unverified.

No estimator fitting, prediction generation, pipeline execution, or analytical output replacement occurs.

## model_comparison_poster

Removed from artwork (verbatim):

> Inside Airbnb · Riga · snapshot 2026-09-25 · advertised nightly prices; currency unverified

> Single-holdout results, not confidence intervals. Sorted for display only; settings selected using training CV.
> Training-CV means and fold SDs remain in model_comparison.csv and evaluation_audit.md.

Preserved visible text artists: 22. Original canvas (inches): [np.float64(12.0), np.float64(7.2)]; tight canvas including 0.06-inch margins: [np.float64(10.69861111111111), np.float64(5.786591579861111)].

## feature_importance_poster

Removed from artwork (verbatim):

None; the source renderer already has no figure-level footer.

Scientific context: frozen tuned RF; training-only five-fold permutation importance with ten repeats per fold. Whiskers show pooled population SD, not confidence intervals. Importance measures predictive dependence, not causation. See `results/feature_findings.md` for source and protocol details.

Preserved visible text artists: 36. Original canvas (inches): [np.float64(12.0), np.float64(9.5)]; tight canvas including 0.06-inch margins: [np.float64(10.14722222222222), np.float64(8.7275)].

## location_impact_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · snapshot 2026-09-25 · canonical train n=2308 · 5 shuffled folds seed 42
> rf_tuned frozen: 100 trees · depth=None · leaf=1 · max_features=0.7 · RF seed=42
> Median numeric imputation + room-type OHE; log1p/expm1 target · dataset price units (currency unverified)
> One refit/variant/fold; all valid extremes retained. Permutation analysis separately uses 10 repeats/fold.

Preserved visible text artists: 34. Original canvas (inches): [np.float64(12.0), np.float64(6.0)]; tight canvas including 0.06-inch margins: [np.float64(11.606143663194443), np.float64(4.819563802083334)].

## amenity_impact_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · snapshot 2026-09-25 · canonical train n=2308 · 5 shuffled folds seed 42
> rf_tuned frozen: 100 trees · depth=None · leaf=1 · max_features=0.7 · RF seed=42
> Median numeric imputation + room-type OHE; log1p/expm1 target · dataset price units (currency unverified)
> One refit/variant/fold; all valid extremes retained. Permutation analysis separately uses 10 repeats/fold.

Preserved visible text artists: 34. Original canvas (inches): [np.float64(12.0), np.float64(6.0)]; tight canvas including 0.06-inch margins: [np.float64(11.606143663194443), np.float64(4.819563802083334)].

## actual_vs_predicted_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · rf_tuned · snapshot 2026-09-25 · held-out n=577
> Right limit = 95th percentile of actual prices; visualization only. All extremes retained in evaluation.

Preserved visible text artists: 47. Original canvas (inches): [np.float64(12.0), np.float64(6.0)]; tight canvas including 0.06-inch margins: [np.float64(10.878776516255208), np.float64(5.416363636363637)].

## error_by_neighborhood_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · rf_tuned · snapshot 2026-09-25 · held-out n=577
> Named neighborhoods n≥10 only; 511/577 listings shown. All groups exported; no evaluation exclusions.

Preserved visible text artists: 23. Original canvas (inches): [np.float64(11.0), np.float64(6.05)]; tight canvas including 0.06-inch margins: [np.float64(10.819999999999999), np.float64(5.23475)].

## error_by_price_range_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · rf_tuned · snapshot 2026-09-25 · held-out n=577
> All actual-price bands shown (dataset units); post-hoc diagnostics only, never model inputs. No evaluation exclusions.

Preserved visible text artists: 19. Original canvas (inches): [np.float64(11.0), np.float64(5.5)]; tight canvas including 0.06-inch margins: [np.float64(10.819999999999999), np.float64(4.742500000000001)].

## error_by_room_type_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · rf_tuned · snapshot 2026-09-25 · held-out n=577
> All room types shown; singleton/small samples are uncertain, not reliable rankings. No evaluation exclusions.

Preserved visible text artists: 17. Original canvas (inches): [np.float64(11.0), np.float64(5.5)]; tight canvas including 0.06-inch margins: [np.float64(10.819999999999999), np.float64(4.742500000000001)].

## price_distribution_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · snapshot label 2026-09-25
> Extremes hidden in right panel for plotting only; retained in all statistics and the modeling dataset.

Preserved visible text artists: 40. Original canvas (inches): [np.float64(13.0), np.float64(5.6)]; tight canvas including 0.06-inch margins: [np.float64(12.819999999999999), np.float64(5.000000000000001)].

## neighborhood_prices_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · snapshot label 2026-09-25
> Only named neighborhoods with ≥20 listings shown; all neighborhood counts remain in eda_summary.csv.

Preserved visible text artists: 37. Original canvas (inches): [np.float64(11.0), np.float64(6.94)]; tight canvas including 0.06-inch margins: [np.float64(10.819999999999999), np.float64(6.239500000000001)].

## neighborhood_median_price_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · snapshot 2026-09-25 · all 2,885 source listings (training + test) · 221 listings below display threshold, retained in CSV.

> Listed prices are not transactions, revenue, or evidence of neighborhood effects. Composition and small groups limit comparisons.

> Boundaries: Inside Airbnb · Riga 2026-09-25 neighbourhoods.geojson · local equirectangular display; no basemap · source URL / SHA-256: map_findings.md

Preserved visible text artists: 105. Original canvas (inches): [np.float64(16.0), np.float64(9.0)]; tight canvas including 0.06-inch margins: [np.float64(15.347978855812931), np.float64(7.5148658854166674)].

## neighborhood_price_gap_poster

Removed from artwork (verbatim):

> Inside Airbnb Riga · snapshot 2026-09-25 · frozen rf_tuned holdout n=577 · 66 listings below display threshold, retained in CSV.

> Predictive association, not objective fairness, value, or a causal neighborhood effect. Small-group estimates remain uncertain.

> Boundaries: Inside Airbnb · Riga 2026-09-25 neighbourhoods.geojson · local equirectangular display; no basemap · source URL / SHA-256: map_findings.md

Preserved visible text artists: 80. Original canvas (inches): [np.float64(16.0), np.float64(9.0)]; tight canvas including 0.06-inch margins: [np.float64(15.347978855812931), np.float64(7.5148658854166674)].

