"""Task04: reproduce and tune RF using training-only CV and the immutable split.

Reproduce from repository root: python -m src.tune_random_forest
Only task-owned RF artifacts are written; processed tables and splits are read-only.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
import subprocess

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from src.data_utils import get_train_test
from src.explore_data import _labels
from src.project_config import (
    CORE_FEATURES, DATASET_SNAPSHOT, RESULTS_DIR, ROOT, SEED,
    SPLITS_PATH, SPLIT_DIAGNOSTICS_PATH, MODELING_TABLE_PATH,
)
from src.train_regression import _validate_inputs, _score_predictions, _prediction_frame, _write_model_outputs

LOGGER = logging.getLogger(__name__)
N_SPLITS = 5
SEARCH_JOBS = 2
PARAM_GRID = {
    'regressor__forest__n_estimators': [100, 200],
    'regressor__forest__max_depth': [None, 20],
    'regressor__forest__min_samples_leaf': [1, 5, 10],
    'regressor__forest__max_features': [0.7, 1.0],
}


def make_rf_pipeline() -> TransformedTargetRegressor:
    """HW10 preprocessing: ALL numeric features (including binary) use median.

    Original comparison follows the Task04 leaf=1 reference. The checked-in
    HW10 notebook cell currently uses leaf=5; this difference is explicit.
    """
    preprocessor = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median'), [c for c in CORE_FEATURES if c != 'room_type']),
        ('categorical', OneHotEncoder(handle_unknown='ignore'), ['room_type']),
    ], remainder='drop')
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('forest', RandomForestRegressor(n_estimators=200, min_samples_leaf=1,
                                         random_state=SEED, n_jobs=1)),
    ])
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


def make_search() -> GridSearchCV:
    return GridSearchCV(
        make_rf_pipeline(), PARAM_GRID,
        cv=KFold(N_SPLITS, shuffle=True, random_state=SEED),
        scoring='neg_mean_absolute_error', refit=True, n_jobs=SEARCH_JOBS,
        pre_dispatch=SEARCH_JOBS, error_score='raise', return_train_score=False,
    )


def _cv_table(results: dict, best_index: int, model_key: str) -> pd.DataFrame:
    """Keep every native cv_results_ field and add explicit positive-unit MAEs."""
    table = pd.DataFrame(results)
    table['params'] = [json.dumps(p, sort_keys=True) for p in results['params']]
    table['model_key'] = model_key
    for fold in range(N_SPLITS):
        table[f'split{fold}_validation_mae'] = -table[f'split{fold}_test_score']
    table['cv_mae_mean'] = -table['mean_test_score']
    table['cv_mae_std'] = table['std_test_score']
    table['rank'] = table['rank_test_score']
    table['is_best'] = np.arange(len(table)) == best_index
    table['best_params'] = json.dumps(results['params'][best_index], sort_keys=True)
    return table


def _original_cv(x, y, cv):
    scores = cross_validate(make_rf_pipeline(), x, y, cv=cv,
                            scoring='neg_mean_absolute_error', n_jobs=1,
                            error_score='raise', return_train_score=False)
    params = {f'regressor__forest__{k}': v for k, v in
              dict(n_estimators=200, max_depth=None, min_samples_leaf=1, max_features=1.0).items()}
    result = {f'split{i}_test_score': [v] for i, v in enumerate(scores['test_score'])}
    result.update(params=[params], mean_test_score=[scores['test_score'].mean()],
                  std_test_score=[scores['test_score'].std()], rank_test_score=[1],
                  mean_fit_time=[scores['fit_time'].mean()], std_fit_time=[scores['fit_time'].std()],
                  mean_score_time=[scores['score_time'].mean()], std_score_time=[scores['score_time'].std()])
    result.update({f'param_{key}': [value] for key, value in params.items()})
    return _cv_table(result, 0, 'rf_original')


def _fold_diagnostics(y, cv, original, tuned):
    rows = []
    for i, (train, validation) in enumerate(cv.split(y)):
        row = {'fold': i + 1}
        for name, indices in [('train', train), ('validation', validation)]:
            prices = y.iloc[indices]
            row.update({f'{name}_n': len(prices), f'{name}_max_price': float(prices.max()),
                        f'{name}_n_over_500': int(prices.gt(500).sum())})
        row['original_validation_mae'] = float(original[f'split{i}_validation_mae'].iloc[0])
        row['tuned_validation_mae'] = float(tuned.loc[tuned.is_best, f'split{i}_validation_mae'].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_tuning(table, original_mae, path):
    """Marginal arithmetic means over equally weighted other-grid settings."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    best = table.loc[table.is_best].iloc[0]
    for ax, param in zip(axes, ['min_samples_leaf', 'max_features']):
        column = f'param_regressor__forest__{param}'
        marginal = table.groupby(column).cv_mae_mean.mean().sort_index()
        ax.plot(marginal.index, marginal.values, 'o-', label='Grid marginal mean')
        ax.axhline(original_mae, color='tab:orange', linestyle='--', label='Original RF CV')
        ax.scatter([best[column]], [best.cv_mae_mean], marker='*', s=150, color='tab:green', label='Selected tuned RF CV', zorder=5)
        ax.set(xlabel=param, ylabel='5-fold validation MAE (dataset units)')
        ax.legend(fontsize=8)
    fig.suptitle('Training-only RF tuning: means over all other grid settings\nStar = selected configuration (not a marginal mean)')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _write_diagnostics(results_dir, metrics, folds, y_train, y_test, search):
    saved = pd.read_csv(SPLIT_DIAGNOSTICS_PATH)
    distribution = []
    for name, y in [('train', y_train), ('test', y_test)]:
        row = {'split': name, 'n': len(y), 'median_price': float(y.median()),
               'max_price': float(y.max()), 'mean_price': float(y.mean()),
               'n_over_500': int(y.gt(500).sum())}
        old = saved.loc[saved.split.eq(name)].iloc[0]
        for key in ['n', 'median_price', 'max_price', 'mean_price', 'n_over_500']:
            if not np.isclose(row[key], old[key], rtol=1e-10):
                raise ValueError(f'Saved Task01 distribution mismatch: {name}/{key}')
        distribution.append(row)
    versions = {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'joblib', 'matplotlib', 'ftfy']}
    versions['python'] = platform.python_version()
    baseline_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [SPLITS_PATH, MODELING_TABLE_PATH, Path(__file__)]}
    original, tuned = metrics['rf_original'], metrics['rf_tuned']
    text = f'''# Random Forest tuning diagnostics

## Method and provenance
- Reproduce: `python -m src.tune_random_forest` from the repository root in an environment with `requirements.txt` installed.
- Dataset snapshot: {DATASET_SNAPSHOT}; baseline Git HEAD: `{baseline_hash}`.
- Seed {SEED}; immutable `results/splits.csv`; {len(y_train)} train / {len(y_test)} test. All valid positive prices retained, including extremes; no resplit or clipping of targets.
- Exactly the 17 ordered CORE_FEATURES; IDs, host IDs and neighbourhood metadata are excluded from predictors. All 16 numeric features, including binary flags, use fold-fitted median imputation. room_type uses OneHotEncoder(handle_unknown='ignore'). No scaling.
- Full preprocessor/forest Pipeline wrapped in TransformedTargetRegressor(np.log1p, np.expm1). Predictions are already inverse-transformed by predict; never inverted twice. Original-scale negative MAE scoring, 5 shuffled KFold splits seed 42, error_score='raise', refit=True.
- Original reference: 200 trees, leaf=1, max_depth=None, max_features=1.0, seed=42. The checked-in HW10 notebook currently has leaf=5; leaf=1 is the prescribed Task04 original comparator, not a byte-for-byte reproduction of that cell. Preprocessing and numeric feature order were checked against HW10.
- Grid: `{json.dumps(PARAM_GRID, sort_keys=True)}`. 24 configurations × 5 folds = 120 training-only search fits plus selected all-training refit. Original separately has 5 CV fits plus all-training fit.
- Resource policy: search n_jobs=2, pre_dispatch=2; forest n_jobs=1; native numerical thread pools limited to 1. Initial host inspection: 22 logical CPUs, about 13 GiB available memory. No grid reduction.
- Test prices/metadata are used only for validation/evaluation/diagnostics, never tuning. Each fitted original/tuned model generates one final test vector; later saved-model verification is an inference-only reproducibility check.
- Local metadata-only label normalization reuses Task02 `_labels` for prediction neighbourhood labels, including Beberbeķi and Šķirotava. No source table or model feature changes.
- Versions: `{json.dumps(versions, sort_keys=True)}`.
- SHA256 provenance: `{json.dumps(hashes, sort_keys=True)}`.

## Observed results (dataset price units)
| Model | CV MAE mean | CV MAE std (population) | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
'''
    for key, m in metrics.items():
        text += f"| {key} | {m['cv_mae_mean']:.6f} | {m['cv_mae_std']:.6f} | {m['test_mae']:.6f} | {m['test_rmse']:.6f} | {m['test_r2']:.6f} |\n"
    text += f'''
Selected parameters (training CV only): `{json.dumps(search.best_params_, sort_keys=True)}`.
Tuned minus original: CV MAE {tuned['cv_mae_mean'] - original['cv_mae_mean']:+.6f}; test MAE {tuned['test_mae'] - original['test_mae']:+.6f}. Negative differences favor tuned. Test improvement is not guaranteed by CV selection.

## Price distribution and fold evidence
Recomputed distributions agree with Task01 `results/split_diagnostics.csv` (checked numerically). Its stored `extreme_price_imbalance=False` flag is retained unchanged; it does not negate the observed maximum-price disparity.

```csv
{pd.DataFrame(distribution).to_csv(index=False).strip()}
```

```csv
{folds.to_csv(index=False, float_format='%.6f').strip()}
```

Historical HW10 reference CV MAE **51.73** and test MAE **24.53** are historical reported values, not the new measurements above. The observed training maximum {y_train.max():g} versus test maximum {y_test.max():g}, and fold-specific extreme counts/MAEs above, support tail imbalance as a contributor to CV/test divergence. In particular, the validation fold containing the training maximum receives an unusually large absolute-error contribution. Log-target fitting reduces the influence of extreme training targets relative to original-scale loss, while original-scale MAE still penalizes their validation errors heavily. This is an evidence-based interpretation, not proof of the entire cause or of equivalence to the historical run. Finite-sample variation, notebook configuration differences, and selecting among 24 candidates also matter. CV standard deviation is fold variability, not a confidence interval; selected CV scores are not an unbiased nested-CV estimate. Test was not used to select the winner.

## Artifacts and downstream handoff
- `results/metrics/rf_original.json`, `results/metrics/rf_tuned.json`: shared Task03 metrics schema.
- `results/predictions/rf_original.csv`, `results/predictions/rf_tuned.csv`: shared column order, sorted immutable held-out IDs. Task06 error analysis uses tuned predictions.
- `results/cv/rf_tuned.csv`: every native cv_results_ field (negative scores retained), parameter columns, explicit positive fold/mean/std MAEs, rank, is_best and best_params. `rf_original.csv` gives separate original CV evidence in the same wide format; cv_results_ test_score means training-CV validation, not held-out test.
- `results/cv/rf_fold_diagnostics.csv`: training/validation maximum prices and counts above 500 with both validation MAEs.
- `results/figures/random_forest_tuning.png`: validation MAE versus leaf size and max_features. Lines average equally over all combinations of the other three parameters (not minima or separate retuning). Original reference is dashed; selected tuned configuration is a star, not a marginal mean.
- `results/models/rf_tuned.joblib`: compressed fitted selected model for Tasks06/08, load with joblib in matching package versions. Serialization uses NumPy functions, not custom __main__ callables. Never load untrusted joblib files. File remains local/ignored by existing policy.
'''
    (results_dir / 'rf_diagnostics.md').write_text(text, encoding='utf-8')


def run_pipeline(results_dir: Path = RESULTS_DIR):
    results_dir = Path(results_dir)
    x_train, x_test, y_train, y_test, meta_train, meta_test = get_train_test()
    _validate_inputs(x_train, x_test, y_train, y_test, meta_train, meta_test)
    # Metadata-only display repair: never change the table or input features.
    meta_test = meta_test.copy()
    meta_test['neighbourhood_fixed'] = _labels(meta_test['neighbourhood_fixed'])
    cv = KFold(N_SPLITS, shuffle=True, random_state=SEED)
    with threadpool_limits(limits=1), joblib.parallel_config(inner_max_num_threads=1, backend='loky'):
        original_table = _original_cv(x_train, y_train, cv)
        original = make_rf_pipeline().fit(x_train, y_train)
        search = make_search()
        search.fit(x_train, y_train)
    tuned_table = _cv_table(search.cv_results_, search.best_index_, 'rf_tuned')
    metrics = {}
    for key, model, table in [('rf_original', original, original_table),
                               ('rf_tuned', search.best_estimator_, tuned_table)]:
        predictions = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
        if not np.isfinite(predictions).all() or (predictions < 0).any():
            raise ValueError('RF inverse-transformed predictions must be finite and nonnegative')
        frame = _prediction_frame(meta_test, x_test, y_test, predictions)
        if set(frame.id) != set(meta_test.id):
            raise AssertionError('Prediction IDs differ from held-out split')
        best = table.loc[table.is_best].iloc[0]
        forest = model.regressor_.named_steps['forest']
        params = {name: forest.get_params()[name] for name in
                  ['n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'random_state', 'n_jobs']}
        metrics[key] = dict(model_key=key, dataset_snapshot=DATASET_SNAPSHOT,
                            split_file='results/splits.csv', n_train=len(y_train), n_test=len(y_test),
                            cv_mae_mean=float(best.cv_mae_mean), cv_mae_std=float(best.cv_mae_std),
                            **_score_predictions(y_test, predictions),
                            params=dict(estimator='RandomForestRegressor', **params,
                                        target_transform='log1p; inverse expm1', features=CORE_FEATURES),
                            notes='Training-only 5-fold shuffled CV seed 42 on original-scale MAE; full pipeline refit on all training. '
                            'All numeric features median-imputed; room_type one-hot encoded. Final test evaluation; no test selection.')
        _write_model_outputs(key, metrics[key], frame, table, results_dir)
    model_dir = results_dir / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, model_dir / 'rf_tuned.joblib', compress=3)
    folds = _fold_diagnostics(y_train, cv, original_table, tuned_table)
    folds.to_csv(results_dir / 'cv/rf_fold_diagnostics.csv', index=False)
    LOGGER.info('Fold diagnostics:\n%s', folds.to_string(index=False))
    _plot_tuning(tuned_table, metrics['rf_original']['cv_mae_mean'], results_dir / 'figures/random_forest_tuning.png')
    _write_diagnostics(results_dir, metrics, folds, y_train, y_test, search)
    LOGGER.info('RF results: %s', json.dumps(metrics, sort_keys=True))
    return metrics


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    run_pipeline()


if __name__ == '__main__':
    main()
