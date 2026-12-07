"""Frozen-RF predictive diagnostics on canonical training-held-out folds.

Run from the repository root: python -m src.feature_analysis
No tuning, model-binary loading, test evaluation, or shared artifact writes.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from src.data_utils import get_train_test, load_model_table, load_split
from src.project_config import (
    CORE_FEATURES, DATASET_SNAPSHOT, MODELING_TABLE_PATH, RESULTS_DIR,
    ROOT, SEED, SPLITS_PATH,
)
from src.tune_random_forest import make_rf_pipeline

N_SPLITS = 5
N_REPEATS = 10
FROZEN_PARAMS = dict(n_estimators=100, max_depth=None, min_samples_leaf=1,
                     max_features=0.7, random_state=SEED, n_jobs=1)
FOREST_PARAMS = tuple(FROZEN_PARAMS)
PROTOCOL = 'train-only KFold(5,shuffle=True,random_state=42); original-scale neg_mean_absolute_error; fixed RF; no retuning'
LABELS = {
    'latitude': 'Latitude', 'longitude': 'Longitude', 'room_type': 'Room type',
    'accommodates': 'Guest capacity', 'bedrooms': 'Bedrooms',
    'review_scores_rating': 'Review rating', 'is_superhost': 'Superhost',
    'has_kitchen': 'Kitchen listed', 'has_washer': 'Washer listed',
    'has_dishwasher': 'Dishwasher listed', 'has_air_conditioning': 'Air conditioning listed',
    'has_free_parking': 'Free parking listed', 'has_balcony_or_patio': 'Balcony / patio listed',
    'has_elevator': 'Elevator listed', 'has_workspace': 'Workspace listed',
    'has_sauna': 'Sauna listed', 'has_hot_tub': 'Hot tub listed',
}


def load_selected(path=RESULTS_DIR / 'metrics/rf_tuned.json'):
    """Reject incompatible prerequisites rather than silently changing the experiment."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing Task 04 selected metrics: {path}. Restore the completed Task 04 artifacts; no tuning is performed here.')
    try:
        metrics = json.loads(path.read_text(encoding='utf-8'))
        expected = dict(model_key='rf_tuned', dataset_snapshot=DATASET_SNAPSHOT,
                        split_file='results/splits.csv', n_train=2308, n_test=577)
        for key, value in expected.items():
            if metrics[key] != value:
                raise ValueError(f'{key} must equal {value!r}')
        params = metrics['params']
        for key, value in dict(FROZEN_PARAMS, estimator='RandomForestRegressor',
                               target_transform='log1p; inverse expm1', features=CORE_FEATURES).items():
            if params[key] != value:
                raise ValueError(f'params/{key} must equal {value!r}')
        for key in ['cv_mae_mean', 'cv_mae_std']:
            if not np.isfinite(metrics[key]) or metrics[key] < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'Invalid Task 04 metrics {path}: {exc}. Restore compatible selected rf_tuned metrics.') from exc
    return metrics


def load_training(table_path=MODELING_TABLE_PATH, split_path=SPLITS_PATH, metrics_path=RESULTS_DIR / 'metrics/rf_tuned.json'):
    """Use shared ID alignment and source order; discard all holdout arrays.

    Shared loaders validate the source table's contract, including target validity.
    Holdout features/targets never enter the returned experimental inputs.
    """
    selected = load_selected(metrics_path)
    for path in [Path(table_path), Path(split_path)]:
        if not path.is_file():
            raise FileNotFoundError(f'Missing Task 01 prerequisite: {path}. Restore processed modeling_table.csv.gz and saved splits.csv; do not regenerate or resplit in this task.')
    table, split = load_model_table(table_path), load_split(split_path)
    x, _, y, _, _, _ = get_train_test(table, split)
    if len(x) != selected['n_train'] or split.split.eq('test').sum() != selected['n_test']:
        raise ValueError('Task 01 split counts differ from Task 04 selected metrics; restore aligned prerequisites.')
    _validate_training(x, y)
    return x.reset_index(drop=True), y.reset_index(drop=True), selected


def _validate_training(x, y):
    if x.columns.tolist() != CORE_FEATURES or len(x) != len(y) or len(x) < N_SPLITS:
        raise ValueError('Training inputs must have ordered CORE_FEATURES and aligned targets for five folds.')
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Training targets must remain finite, positive and unfiltered.')
    for col in CORE_FEATURES:
        if col != 'room_type':
            values = pd.to_numeric(x[col], errors='raise')
            if np.isinf(values).any():
                raise ValueError(f'Infinite training feature: {col}')
    if x.room_type.isna().any() or not x.room_type.map(lambda v: isinstance(v, str)).all():
        raise ValueError('room_type must contain nonmissing strings.')


def feature_variants():
    return {
        'full': list(CORE_FEATURES),
        'without_coordinates': [f for f in CORE_FEATURES if f not in ['latitude', 'longitude']],
        'without_amenities': [f for f in CORE_FEATURES if not f.startswith('has_')],
    }


def make_variant(features, params):
    """Fresh reference pipeline, changing only selectors and frozen forest settings."""
    if any(params.get(k) != v for k, v in FROZEN_PARAMS.items()):
        raise ValueError('All variants must use the frozen selected RF parameters.')
    model = make_rf_pipeline()
    preprocessor = model.regressor.named_steps['preprocessor']
    preprocessor.transformers = [
        (name, transformer, [f for f in features if f != 'room_type'] if name == 'numeric' else ['room_type'])
        for name, transformer, _ in preprocessor.transformers
    ]
    model.set_params(**{f'regressor__forest__{k}': params[k] for k in FOREST_PARAMS})
    return model


def training_folds(n):
    return list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(np.arange(n)))


def mae_increases(baseline_negative_mae, permuted_negative_mae):
    """sklearn score drop = permuted MAE minus baseline MAE (not its negative)."""
    return baseline_negative_mae - np.asarray(permuted_negative_mae)


def summarize_importance(evidence):
    """Equal-weight fold/repeat observations; pooled population SD, not SEM/CI."""
    rows = []
    for feature, group in evidence.groupby('feature', sort=False):
        values = group.mae_increase.to_numpy()
        rows.append(dict(feature=feature, importance_mean=float(values.mean()),
                         importance_std=float(values.std(ddof=0)),
                         n_folds=group.fold.nunique(), n_repeats=group.repeat.nunique(),
                         n_measurements=len(values), units='dataset price units',
                         aggregation='equal weight all fold-repeat increases; population SD ddof=0',
                         scoring='neg_mean_absolute_error', permutation_seed=SEED))
    return pd.DataFrame(rows).sort_values('importance_mean', ascending=False, kind='stable').reset_index(drop=True)


def compute_training(x, y, params, n_repeats=N_REPEATS):
    """15 fold refits; permutation importance only for full model, held-out rows."""
    _validate_training(x, y)
    if not isinstance(n_repeats, int) or n_repeats < 1:
        raise ValueError('n_repeats must be a positive integer')
    folds = training_folds(len(x))  # Construct once; identical indices for all variants.
    evidence, fold_rows = [], []
    with threadpool_limits(limits=1):
        for fold, (train, validation) in enumerate(folds, 1):
            membership_hash = hashlib.sha256(np.asarray(validation, dtype='<i8').tobytes()).hexdigest()
            baseline = None
            for config, features in feature_variants().items():
                model = make_variant(features, params)
                model.fit(x.iloc[train][features], y.iloc[train])
                pred = model.predict(x.iloc[validation][features])
                if not np.isfinite(pred).all() or (pred < 0).any():
                    raise ValueError('Nonfinite or negative inverse-transformed validation prediction')
                mae = float(mean_absolute_error(y.iloc[validation], pred))
                if config == 'full':
                    baseline = mae
                    result = permutation_importance(
                        model, x.iloc[validation][features], y.iloc[validation],
                        scoring='neg_mean_absolute_error', n_repeats=n_repeats,
                        random_state=SEED, n_jobs=1,
                    )
                    # result.importances is score_baseline - score_permuted.
                    for i, feature in enumerate(features):
                        for repeat, increase in enumerate(result.importances[i], 1):
                            evidence.append(dict(feature=feature, fold=fold, repeat=repeat,
                                                 baseline_mae=mae, permuted_mae=mae + float(increase),
                                                 mae_increase=float(increase), permutation_seed=SEED))
                assert baseline is not None  # Full is always first in the ordered variants.
                fold_rows.append(dict(configuration=config, feature_count=len(features), fold=fold,
                                      n_train=len(train), n_validation=len(validation),
                                      validation_max_price=float(y.iloc[validation].max()),
                                      validation_n_over_500=int(y.iloc[validation].gt(500).sum()),
                                      validation_mae=mae, delta_vs_full=mae - baseline,
                                      fold_membership_sha256=membership_hash))
    fold_table = pd.DataFrame(fold_rows)
    rows = []
    for config, features in feature_variants().items():
        group = fold_table.loc[fold_table.configuration.eq(config)].sort_values('fold')
        row = dict(configuration=config, feature_count=len(features),
                   cv_mae_mean=float(group.validation_mae.mean()),
                   cv_mae_std=float(group.validation_mae.std(ddof=0)),
                   paired_delta_mean=float(group.delta_vs_full.mean()),
                   paired_delta_std=float(group.delta_vs_full.std(ddof=0)),
                   n_folds=N_SPLITS, n_training=len(x), scoring='neg_mean_absolute_error',
                   cv_seed=SEED, std_convention='population ddof=0',
                   delta_convention='ablated minus full MAE; positive favors full',
                   protocol=PROTOCOL, model_key='rf_tuned', dataset_snapshot=DATASET_SNAPSHOT,
                   features=json.dumps(features), params=json.dumps({k: params[k] for k in FOREST_PARAMS}, sort_keys=True))
        for _, item in group.iterrows():
            row[f'fold{item.fold}_mae'] = item.validation_mae
            row[f'fold{item.fold}_delta_vs_full'] = item.delta_vs_full
        rows.append(row)
    evidence = pd.DataFrame(evidence)
    importance, ablation = summarize_importance(evidence), pd.DataFrame(rows)
    for frame in [importance, ablation, evidence, fold_table]:
        if not np.isfinite(frame.select_dtypes('number')).all().all():
            raise ValueError('Nonfinite experiment output')
    return importance, ablation, evidence, fold_table


def verify_reference(ablation, folds, selected, cv_path=RESULTS_DIR / 'cv/rf_tuned.csv'):
    """Fail before writing if canonical refits no longer reproduce selected CV."""
    path = Path(cv_path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing Task 04 CV evidence: {path}. Restore results/cv/rf_tuned.csv.')
    cv = pd.read_csv(path)
    best = cv.loc[cv.is_best.eq(True)]
    if len(best) != 1 or best.model_key.iloc[0] != 'rf_tuned':
        raise ValueError('Task 04 CV must contain exactly one selected rf_tuned row.')
    row = best.iloc[0]
    expected_params = {f'regressor__forest__{k}': selected['params'][k]
                       for k in ['n_estimators', 'max_depth', 'min_samples_leaf', 'max_features']}
    if json.loads(row.params) != expected_params:
        raise ValueError('Task 04 selected CV parameters disagree with metrics JSON.')
    actual = folds.loc[folds.configuration.eq('full')].sort_values('fold').validation_mae.to_numpy()
    expected = np.array([row[f'split{i}_validation_mae'] for i in range(N_SPLITS)])
    full = ablation.loc[ablation.configuration.eq('full')].iloc[0]
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-9) or not np.allclose(
        [full.cv_mae_mean, full.cv_mae_std], [selected['cv_mae_mean'], selected['cv_mae_std']], rtol=1e-10, atol=1e-9
    ):
        raise ValueError('Frozen full-model CV differs from Task 04. Check source order, processed table, split, versions and settings; do not retune.')


def _caption(n):
    return (f'Inside Airbnb Riga · snapshot {DATASET_SNAPSHOT} · canonical train n={n} · 5 shuffled folds seed 42\n'
            'rf_tuned frozen: 100 trees · depth=None · leaf=1 · max_features=0.7 · RF seed=42\n'
            'Median numeric imputation + room-type OHE; log1p/expm1 target · dataset price units (currency unverified)')


def plot_importance(importance, path):
    data = importance.sort_values('importance_mean')
    positions = np.arange(len(data))
    means = data.importance_mean.to_numpy(dtype=float)
    deviations = data.importance_std.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(12, 9.5))
    ax.set_axisbelow(True)
    ax.barh(
        positions,
        means,
        xerr=deviations,
        capsize=2,
        color='#2f8f8a',
        error_kw={'elinewidth': 1.1, 'capthick': 1.1, 'ecolor': '#344054'},
    )
    ax.set_yticks(positions, [LABELS[feature] for feature in data.feature])
    ax.tick_params(axis='y', labelsize=10.5)
    ax.tick_params(axis='x', labelsize=9.5)
    ax.axvline(0, color='#222222', linewidth=1.1)
    ax.set_xlabel('Mean increase in validation MAE after permutation (original dataset price units)', fontsize=11)
    ax.grid(axis='x', alpha=0.2)
    ax.set_xlim(
        min(-0.15, float((data.importance_mean - data.importance_std).min()) - 0.1),
        float((data.importance_mean + data.importance_std).max()) + 1.0,
    )
    ax.set_ylim(-0.5, len(data) - 0.25)
    top_features = set(importance.nlargest(5, 'importance_mean').feature)
    for position, row in enumerate(data.itertuples(index=False)):
        if row.feature in top_features:
            ax.annotate(
                f'+{row.importance_mean:.2f}',
                xy=(row.importance_mean, position),
                xytext=(4, 6),
                textcoords='offset points',
                ha='left',
                va='bottom',
                fontsize=9,
                color='#344054',
            )
    fig.suptitle('Random Forest permutation importance', fontsize=17, y=0.98)
    ax.set_title('Mean increase in 5-fold validation MAE after shuffling each feature', fontsize=12, pad=12)
    fig.subplots_adjust(left=0.27, right=0.96, top=0.87, bottom=0.12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_ablation(ablation, folds, removed, path, n):
    configs = ['full', removed]
    names = ['Full\n(17 features)', 'Without coordinates\n(15 features)' if removed == 'without_coordinates' else 'Without amenities\n(7 features)']
    subset = ablation.set_index('configuration').loc[configs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].bar(names, subset.cv_mae_mean, yerr=subset.cv_mae_std, capsize=5, color=['steelblue', 'darkorange'])
    axes[0].set(ylabel='Validation MAE (dataset price units)', title='Fold mean ± population SD (not CI)')
    for i, value in enumerate(subset.cv_mae_mean):
        axes[0].text(i, value + 1, f'{value:.3f}', ha='center', va='bottom')
    for fold in range(1, N_SPLITS + 1):
        pair = folds.loc[folds.fold.eq(fold)].set_index('configuration').loc[configs]
        axes[1].plot(names, pair.validation_mae, 'o-', label=f'Fold {fold}')
    axes[1].set(ylabel='Validation MAE (dataset price units)', title='Same validation rows paired across variants')
    axes[1].legend(fontsize=8)
    axes[1].set_xlim(-0.3, 1.3)
    delta = subset.loc[removed, 'paired_delta_mean']
    fig.suptitle(f'Controlled {"location" if removed == "without_coordinates" else "amenity"} ablation — no retuning\nRemoval minus full mean MAE = {delta:+.3f} (positive favors full)')
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.27, top=0.8, wspace=0.25)
    fig.text(0.02, 0.025, _caption(n) + '\nOne refit/variant/fold; all valid extremes retained. Permutation analysis separately uses 10 repeats/fold.', fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _context():
    """Prior descriptive outputs only; never feed these into fold computation."""
    paths = ['results/eda_summary.csv', 'results/eda_findings.md',
             'results/error_analysis.csv', 'results/error_analysis.md']
    for path in paths:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(f'Missing context artifact {path}; restore completed EDA/error analysis outputs.')
    eda = pd.read_csv(ROOT / paths[0])
    errors = pd.read_csv(ROOT / paths[2])
    return eda, errors


def write_findings(output_dir, importance, ablation, folds, selected, y, eda, errors):
    indexed = ablation.set_index('configuration')
    imp = importance.set_index('feature')
    top = '; '.join(f'{LABELS[row.feature]} {row.importance_mean:+.4f} ± {row.importance_std:.4f}'
                    for row in importance.head(5).itertuples())
    neighborhood = eda.loc[eda.section.eq('neighborhood') & eda.n.ge(20)]
    cheapest = neighborhood.loc[neighborhood['median'].idxmin()]
    expensive = neighborhood.loc[neighborhood['median'].idxmax()]
    error_band = errors.loc[errors.section.eq('price_band')].sort_values('mae').iloc[-1]
    versions = {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'matplotlib', 'joblib', 'threadpoolctl']}
    versions['python'] = platform.python_version()
    protected = [
        'data/processed/modeling_table.csv.gz', 'results/splits.csv',
        'results/metrics/rf_tuned.json', 'results/cv/rf_tuned.csv',
        'results/eda_summary.csv', 'results/eda_findings.md',
        'results/error_analysis.csv', 'results/error_analysis.md',
        'src/feature_analysis.py', 'src/data_utils.py', 'src/project_config.py',
        'src/tune_random_forest.py', 'src/train_regression.py', 'requirements.txt',
    ]
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in protected}
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    text = f'''# Feature importance and controlled ablations — frozen rf_tuned

## Reproduction and protocol
- Run from the repository root: `python -m src.feature_analysis` with `requirements.txt` installed. No model binary is loaded.
- Inside Airbnb Riga snapshot {DATASET_SNAPSHOT}; baseline Git HEAD `{head}`. Canonical saved `results/splits.csv`, n_train={len(y)}. All valid positive-price extremes retained, maximum {y.max():g}. No target clipping, filtering, resplit or target imputation.
- Exactly 17 ordered CORE_FEATURES for the full model. Metadata/identifiers are never predictors. Frozen Task 04 selected parameters: `{json.dumps({k: selected['params'][k] for k in FOREST_PARAMS}, sort_keys=True)}`. No tuning or model selection here.
- Shared Task 04 pipeline: numeric median imputation (including binary flags), room_type OneHotEncoder(handle_unknown='ignore'), log1p target/expm1 inverse. Fresh fold-local fitting, original-scale MAE. No double inverse transform.
- Identical five shuffled training KFold memberships, seed 42, across all variants. Membership hashes in `feature_ablation_folds.csv` hash validation positional indices in canonical training source order, not identifiers. Each variant is refit once/fold (15 fits total); the full fold refits are reused for importance.
- Permutation importance: scikit-learn scoring='neg_mean_absolute_error', all 17 raw input columns (room_type jointly before OHE), ten repeats, random_state=42 **reset in each of five validation folds**, all validation rows. 850 recorded increases = 17 × 5 × 10. Increase = baseline negative-MAE score minus permuted negative-MAE score = permuted MAE minus baseline MAE. Negative values are retained.
- Importance mean and SD pool 50 equally weighted fold/repeat increases per feature; SD is population ddof=0 across all 50, combining between-fold and within-fold permutation variation. These are correlated measurements, not 50 independent datasets, not SEM or a confidence interval. CV mean/SD equally weight five fold MAEs (population ddof=0); paired differences are ablated minus full within each fold.
- Only training features/targets compute the experiments. Shared data loaders validate the full input-table contract, then all holdout arrays are discarded. No holdout predictions/evaluation. Prior EDA and Task 06 outputs are read only as descriptive context after experiments, never to choose parameters, features or thresholds.
- Exact selected Task 04 mean, population SD and all five selected fold MAEs were verified (rtol=1e-10, atol=1e-9) before any outputs were written.
- Resource policy: forest n_jobs=1, permutation n_jobs=1, native threadpool limits=1, sequential fold/variant refits.

## Observed importance (dataset price units)
Top five mean increases ± pooled SD: **{top}**.

Bedrooms: {imp.loc['bedrooms', 'importance_mean']:+.6f} ± {imp.loc['bedrooms', 'importance_std']:.6f}; guest capacity: {imp.loc['accommodates', 'importance_mean']:+.6f} ± {imp.loc['accommodates', 'importance_std']:.6f}. These are predictive dependencies of this model, not causal price premiums. Bedrooms/capacity can substitute for each other and interact; single-feature permutations can understate shared information or create unrealistic combinations. Coordinates and amenities can likewise correlate. Neither a low nor negative importance proves a feature intrinsically useless, and individual importances need not sum to a group-ablation effect.

## Controlled ablations
All selected RF hyperparameters are fixed, including max_features=0.7. Because the number of encoded inputs changes, the absolute number of candidate predictors per split may change; this is a fixed-policy comparison, not separately optimized models. The coordinate ablation drops exactly latitude/longitude (15 inputs). The amenity ablation drops exactly ten has_* indicators (7 inputs), retaining is_superhost.

| Configuration | Inputs | CV MAE mean | Population SD | Paired removal-minus-full mean | Paired delta SD |
|---|---:|---:|---:|---:|---:|
'''
    for row in ablation.itertuples():
        text += f'| {row.configuration} | {row.feature_count} | {row.cv_mae_mean:.6f} | {row.cv_mae_std:.6f} | {row.paired_delta_mean:+.6f} | {row.paired_delta_std:.6f} |\n'
    for config, group_name in [('without_coordinates', 'Location'), ('without_amenities', 'Amenities')]:
        row = indexed.loc[config]
        deltas = folds.loc[folds.configuration.eq(config)].sort_values('fold').delta_vs_full
        effect = 'helped' if row.paired_delta_mean > 0 else 'worsened' if row.paired_delta_mean < 0 else 'did not change'
        text += (f'\n**{group_name}:** including this group {effect} mean training-CV MAE by {abs(row.paired_delta_mean):.6f} units relative to removing it. '
                 f'Paired removal-minus-full deltas, folds 1–5: ' + ', '.join(f'{d:+.6f}' for d in deltas) + '. This is the observed fixed-policy result, not a significance or causality claim.\n')
    text += f'''
## Cross-checks (context only, not selection evidence)
- `results/eda_summary.csv` and `eda_findings.md`: neighborhoods with n≥20 have medians from {cheapest['group']} {cheapest['median']:.2f} (n={int(cheapest.n)}) to {expensive['group']} {expensive['median']:.2f} (n={int(expensive.n)}). Unadjusted neighborhood differences are compatible with location signal but do not guarantee coordinate ablation improvement. Coordinates are approximate, not neighborhood identity, addresses or a causal neighborhood effect; listing composition and spatial sample density matter.
- EDA's amenity medians are unadjusted associations. Listed sauna/hot-tub groups are rare; zero means **not mentioned**, not verified absent. Conditional individual importance and joint amenity ablation answer different questions; do not assume every flag is useful.
- `results/error_analysis.csv` and `error_analysis.md` use frozen held-out predictions: highest-MAE actual-price band is {error_band['group']} (n={int(error_band.n)}, MAE={error_band.mae:.2f}, bias={error_band.mean_signed_error:.2f}). Neighborhood errors also vary with composition/small samples. These existing holdout diagnostics provide context only; none are used in fold experiments or any feature/parameter choice. No new test metric is computed here.

## Limits
The validation fold containing the {y.max():g}-unit training extreme has a large original-scale MAE; see per-fold maxima, counts above 500 and matched MAEs in `feature_ablation_folds.csv`. Log-target fitting reduces training-tail influence but original-unit scoring retains large validation errors. The extreme is not removed. Fold SD is variability, not uncertainty of a future price or a CI; no formal significance claim is made. These training validation folds were previously used for Task 04 hyperparameter selection, so this is not nested CV and not an unbiased independent evaluation of a newly selected model. No deployed model or feature set is selected, and existing RF metrics, predictions, binaries, split and processed data remain unchanged. Listing-level random splits may share hosts; these are neither geographic nor host-grouped generalization tests. Prices are advertised nightly listing prices, not transactions, realized revenue, demand or optimal rates; dataset price units do not establish currency.

## Figure captions and handoff for comparison / poster
- `results/figures/feature_importance.png`: frozen selected rf_tuned, train n={len(y)}, snapshot {DATASET_SNAPSHOT}; bar lengths and top-five labels show mean original-price-scale validation MAE increase after permutation. Whiskers show pooled population SD over 50 fold/repeat estimates (not a CI); negative values are retained. This is predictive dependence, not causal contribution. The figure is rendered from `feature_importance.csv`; annotations do not alter estimates.
- `results/figures/location_impact.png`: full 17 vs without coordinates 15, fixed parameters and paired training folds; CV MAE mean/population SD and all per-fold pairs. The signed quantified location insight is in the ablation table above; positive removal-minus-full favors retaining location.
- `results/figures/amenity_impact.png`: full 17 vs without ten amenity flags 7, identical protocol. Original-unit MAE with all extremes retained.
- `results/feature_importance.csv`: 17 summary rows. `results/feature_permutation_folds.csv`: all 850 fold/repeat records with baseline, permuted MAE and signed increase.
- `results/feature_ablation.csv`: 3 configuration rows, feature lists, frozen settings, protocol, means/SDs, all five fold MAEs and paired deltas. `results/feature_ablation_folds.csv`: 15 configuration/fold rows with sample counts, tail diagnostics, MAE, paired delta and membership hash. No raw listing or host identifiers are exported.

## Runtime and SHA-256 provenance
Versions: `{json.dumps(versions, sort_keys=True)}`.

| Read input / implementation dependency | SHA-256 |
|---|---|
'''
    for path, digest in hashes.items():
        text += f'| `{path}` | `{digest}` |\n'
    (output_dir / 'feature_findings.md').write_text(text, encoding='utf-8')


def run_pipeline(results_dir=RESULTS_DIR):
    x, y, selected = load_training()
    importance, ablation, evidence, folds = compute_training(x, y, selected['params'])
    verify_reference(ablation, folds, selected)
    eda, errors = _context()
    output = Path(results_dir)
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    for frame, filename in [(importance, 'feature_importance.csv'), (ablation, 'feature_ablation.csv'),
                            (evidence, 'feature_permutation_folds.csv'), (folds, 'feature_ablation_folds.csv')]:
        frame.to_csv(output / filename, index=False)
    plot_importance(importance, figures / 'feature_importance.png')
    plot_ablation(ablation, folds, 'without_coordinates', figures / 'location_impact.png', len(y))
    plot_ablation(ablation, folds, 'without_amenities', figures / 'amenity_impact.png', len(y))
    write_findings(output, importance, ablation, folds, selected, y, eda, errors)
    print(ablation[['configuration', 'feature_count', 'cv_mae_mean', 'cv_mae_std', 'paired_delta_mean']].to_string(index=False))
    print(f'Wrote {len(importance)} importance summaries, {len(evidence)} permutations, {len(folds)} ablation folds to {output}')
    return importance, ablation, evidence, folds


def main():
    run_pipeline()


if __name__ == '__main__':
    main()
