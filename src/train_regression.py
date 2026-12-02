"""Train median baseline and Ridge regression on the shared Riga split.

Run from the repository root with: python -m src.train_regression
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_utils import get_train_test
from src.project_config import (
    CORE_FEATURES,
    DATASET_SNAPSHOT,
    RESULTS_DIR,
    SEED,
    SPLITS_PATH,
)

LOGGER = logging.getLogger("train_regression")
ALPHA_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
N_SPLITS = 5
CONTINUOUS_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "review_scores_rating",
]
CATEGORICAL_FEATURES = ["room_type"]
BINARY_FEATURES = [
    "is_superhost",
    "has_kitchen",
    "has_washer",
    "has_dishwasher",
    "has_air_conditioning",
    "has_free_parking",
    "has_balcony_or_patio",
    "has_elevator",
    "has_workspace",
    "has_sauna",
    "has_hot_tub",
]
PREDICTION_COLUMNS = [
    "id",
    "actual_price",
    "predicted_price",
    "signed_error",
    "absolute_error",
    "neighbourhood_fixed",
    "room_type",
    "bedrooms",
]
METRIC_FIELDS = {
    "model_key",
    "dataset_snapshot",
    "split_file",
    "n_train",
    "n_test",
    "cv_mae_mean",
    "cv_mae_std",
    "test_mae",
    "test_rmse",
    "test_r2",
    "params",
    "notes",
}


def _inverse_log_price(values: np.ndarray) -> np.ndarray:
    """Invert log1p target transform and enforce nonnegative predictions."""
    return np.maximum(np.expm1(np.asarray(values, dtype=float)), 0.0)


def make_regularized_pipeline() -> TransformedTargetRegressor:
    """Build fold-fitted preprocessing + Ridge with log-target inversion."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    room_type_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, CONTINUOUS_FEATURES),
            ("room_type", room_type_pipeline, CATEGORICAL_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
        ],
        remainder="drop",
    )
    regressor = Pipeline(
        steps=[("preprocessor", preprocessing), ("ridge", Ridge())]
    )
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=_inverse_log_price,
        check_inverse=True,
    )


def _validate_inputs(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    meta_train: pd.DataFrame,
    meta_test: pd.DataFrame,
) -> None:
    if list(X_train.columns) != CORE_FEATURES or list(X_test.columns) != CORE_FEATURES:
        raise ValueError("Training/test features do not match the 17-feature contract.")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Feature and target row counts are not aligned.")
    if not X_train.index.equals(y_train.index) or not X_test.index.equals(y_test.index):
        raise ValueError("Features and targets must share aligned row indices.")
    if not X_train.index.equals(meta_train.index) or not X_test.index.equals(meta_test.index):
        raise ValueError("Features and metadata must share aligned row indices.")
    if meta_train["id"].duplicated().any() or meta_test["id"].duplicated().any():
        raise ValueError("Train/test listing IDs must be unique.")
    if set(meta_train["id"]) & set(meta_test["id"]):
        raise ValueError("Training and test listing IDs overlap.")
    if not np.isfinite(y_train.to_numpy(dtype=float)).all() or (y_train <= 0).any():
        raise ValueError("Training targets must be finite and positive.")
    if not np.isfinite(y_test.to_numpy(dtype=float)).all() or (y_test <= 0).any():
        raise ValueError("Test targets must be finite and positive.")


def _score_predictions(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != len(y_true):
        raise ValueError("Prediction count does not match target count.")
    if not np.isfinite(values).all():
        raise ValueError("Model produced non-finite predictions.")
    values = np.maximum(values, 0.0)
    actual = y_true.to_numpy(dtype=float)
    return {
        "test_mae": float(mean_absolute_error(actual, values)),
        "test_rmse": float(np.sqrt(mean_squared_error(actual, values))),
        "test_r2": float(r2_score(actual, values)),
    }


def _prediction_frame(
    meta_test: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    predictions: np.ndarray,
) -> pd.DataFrame:
    if not meta_test.index.equals(X_test.index) or not meta_test.index.equals(y_test.index):
        raise ValueError("Cannot assemble predictions from misaligned test rows.")
    prediction_values = np.maximum(np.asarray(predictions, dtype=float).reshape(-1), 0.0)
    frame = meta_test[["id", "neighbourhood_fixed"]].copy()
    frame["actual_price"] = y_test.astype(float)
    frame["predicted_price"] = prediction_values
    frame = frame.join(X_test[["room_type", "bedrooms"]])
    frame["signed_error"] = frame["predicted_price"] - frame["actual_price"]
    frame["absolute_error"] = frame["signed_error"].abs()
    frame = frame[PREDICTION_COLUMNS].sort_values("id", kind="stable").reset_index(drop=True)
    if frame["id"].duplicated().any() or not np.isfinite(frame["predicted_price"]).all():
        raise AssertionError("Prediction output contains duplicate IDs or invalid predictions.")
    if (frame["predicted_price"] < 0).any():
        raise AssertionError("Prediction output must be nonnegative.")
    return frame


def _write_model_outputs(
    model_key: str,
    metrics: dict[str, Any],
    predictions: pd.DataFrame,
    cv_table: pd.DataFrame,
    results_dir: Path,
) -> None:
    metrics_dir = results_dir / "metrics"
    predictions_dir = results_dir / "predictions"
    cv_dir = results_dir / "cv"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    cv_dir.mkdir(parents=True, exist_ok=True)
    if set(metrics) != METRIC_FIELDS:
        raise ValueError(f"Metric JSON fields do not match contract: {sorted(metrics)}")
    (metrics_dir / f"{model_key}.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    predictions.to_csv(predictions_dir / f"{model_key}.csv", index=False)
    cv_table.to_csv(cv_dir / f"{model_key}.csv", index=False, float_format="%.12g")


def _baseline_cv(X_train: pd.DataFrame, y_train: pd.Series, cv: KFold) -> tuple[np.ndarray, pd.DataFrame]:
    estimator = DummyRegressor(strategy="median")
    fold_mae = -cross_val_score(
        estimator,
        X_train,
        y_train,
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=1,
    )
    mean_mae = float(fold_mae.mean())
    std_mae = float(fold_mae.std(ddof=0))
    table = pd.DataFrame(
        {
            "model_key": "baseline",
            "fold": np.arange(1, N_SPLITS + 1),
            "mae": fold_mae,
            "cv_mae_mean": mean_mae,
            "cv_mae_std": std_mae,
            "params": '{"strategy":"median"}',
        }
    )
    return fold_mae, table


def _regularized_cv(
    X_train: pd.DataFrame, y_train: pd.Series, cv: KFold
) -> tuple[GridSearchCV, pd.DataFrame]:
    search = GridSearchCV(
        estimator=make_regularized_pipeline(),
        param_grid={"regressor__ridge__alpha": ALPHA_VALUES},
        scoring="neg_mean_absolute_error",
        cv=cv,
        refit=True,
        n_jobs=1,
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    rows = []
    for candidate_index, params in enumerate(search.cv_results_["params"]):
        fold_scores = [
            -float(search.cv_results_[f"split{fold}_test_score"][candidate_index])
            for fold in range(N_SPLITS)
        ]
        for fold_index, fold_mae in enumerate(fold_scores, start=1):
            rows.append(
                {
                    "model_key": "regularized",
                    "alpha": float(params["regressor__ridge__alpha"]),
                    "fold": fold_index,
                    "mae": fold_mae,
                    "cv_mae_mean": float(search.cv_results_["mean_test_score"][candidate_index] * -1),
                    "cv_mae_std": float(search.cv_results_["std_test_score"][candidate_index]),
                    "rank": int(search.cv_results_["rank_test_score"][candidate_index]),
                }
            )
    return search, pd.DataFrame(rows)


def run_pipeline(results_dir: Path = RESULTS_DIR) -> dict[str, dict[str, Any]]:
    """Fit both models, save training-CV evidence and one final test evaluation."""
    results_dir = Path(results_dir)
    X_train, X_test, y_train, y_test, meta_train, meta_test = get_train_test()
    _validate_inputs(X_train, X_test, y_train, y_test, meta_train, meta_test)
    expected_test_ids = set(meta_test["id"])
    if len(expected_test_ids) != len(y_test):
        raise ValueError("Held-out test IDs are not unique.")

    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    baseline_fold_mae, baseline_cv = _baseline_cv(X_train, y_train, cv)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_scores = _score_predictions(y_test, baseline_predictions)
    baseline_frame = _prediction_frame(meta_test, X_test, y_test, baseline_predictions)
    if set(baseline_frame["id"]) != expected_test_ids:
        raise AssertionError("Baseline predictions do not match the saved held-out IDs.")
    baseline_metrics = {
        "model_key": "baseline",
        "dataset_snapshot": DATASET_SNAPSHOT,
        "split_file": "results/splits.csv",
        "n_train": len(y_train),
        "n_test": len(y_test),
        "cv_mae_mean": float(baseline_fold_mae.mean()),
        "cv_mae_std": float(baseline_fold_mae.std(ddof=0)),
        **baseline_scores,
        "params": {"strategy": "median"},
        "notes": "Median baseline; CV is training-only with 5 shuffled folds (seed 42). Test scores are final holdout results.",
    }
    _write_model_outputs("baseline", baseline_metrics, baseline_frame, baseline_cv, results_dir)

    regularized_search, regularized_cv = _regularized_cv(X_train, y_train, cv)
    regularized_predictions = regularized_search.best_estimator_.predict(X_test)
    regularized_scores = _score_predictions(y_test, regularized_predictions)
    regularized_frame = _prediction_frame(meta_test, X_test, y_test, regularized_predictions)
    if set(regularized_frame["id"]) != expected_test_ids:
        raise AssertionError("Regularized predictions do not match the saved held-out IDs.")
    best_index = int(regularized_search.best_index_)
    regularized_metrics = {
        "model_key": "regularized",
        "dataset_snapshot": DATASET_SNAPSHOT,
        "split_file": "results/splits.csv",
        "n_train": len(y_train),
        "n_test": len(y_test),
        "cv_mae_mean": float(-regularized_search.cv_results_["mean_test_score"][best_index]),
        "cv_mae_std": float(regularized_search.cv_results_["std_test_score"][best_index]),
        **regularized_scores,
        "params": {
            "estimator": "Ridge",
            "alpha": float(regularized_search.best_params_["regressor__ridge__alpha"]),
            "target_transform": "log1p; inverse expm1 clipped at zero",
            "features": CORE_FEATURES,
        },
        "notes": "Alpha selected by training-only 5-fold CV MAE on inverse-transformed original price scale. "
        "Continuous features are median-imputed and standardized; room_type is imputed and one-hot encoded; "
        "binary flags use most-frequent imputation without scaling. Test scores are final holdout results.",
    }
    _write_model_outputs("regularized", regularized_metrics, regularized_frame, regularized_cv, results_dir)

    LOGGER.info(
        "Regression complete: n_train=%d n_test=%d baseline_cv_mae=%.4f baseline_test_mae=%.4f "
        "ridge_alpha=%g ridge_cv_mae=%.4f ridge_test_mae=%.4f",
        len(y_train),
        len(y_test),
        baseline_metrics["cv_mae_mean"],
        baseline_metrics["test_mae"],
        regularized_metrics["params"]["alpha"],
        regularized_metrics["cv_mae_mean"],
        regularized_metrics["test_mae"],
    )
    return {"baseline": baseline_metrics, "regularized": regularized_metrics}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_pipeline()
    except Exception as exc:
        LOGGER.error("Regression training failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
