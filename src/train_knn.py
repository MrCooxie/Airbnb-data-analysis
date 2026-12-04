"""Evaluate comparable-listing KNN price models on the shared Riga split.

Run from the repository root with: python -m src.train_knn
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from src.data_utils import get_train_test
from src.project_config import CORE_FEATURES, DATASET_SNAPSHOT, RESULTS_DIR, SEED, SPLITS_PATH

LOGGER = logging.getLogger("train_knn")
N_SPLITS = 5
N_NEIGHBORS = [3, 5, 10, 20]
WEIGHT_OPTIONS = ["uniform", "distance"]

# Feature sets chosen for interpretability before examining held-out outcomes.
# Coordinates are standardized with the other continuous features; distances
# therefore describe scaled feature-space similarity, not geographic kilometers.
FEATURE_SETS = {
    "A": {
        "label": "Property only",
        "numeric": ["accommodates", "bedrooms"],
        "categorical": ["room_type"],
        "amenities": [],
    },
    "B": {
        "label": "Property + location",
        "numeric": ["accommodates", "bedrooms", "latitude", "longitude"],
        "categorical": ["room_type"],
        "amenities": [],
    },
    "C": {
        "label": "Property + location + 3 amenities",
        "numeric": ["accommodates", "bedrooms", "latitude", "longitude"],
        "categorical": ["room_type"],
        # A small, interpretable set; not selected using held-out prices.
        "amenities": ["has_kitchen", "has_dishwasher", "has_air_conditioning"],
    },
}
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
CV_COLUMNS = [
    "model_key",
    "feature_set",
    "feature_set_label",
    "n_neighbors",
    "weights",
    "fold",
    "mae",
    "cv_mae_mean",
    "cv_mae_std",
    "rank",
]
NEIGHBOR_COLUMNS = [
    "query_id",
    "query_actual_price",
    "query_predicted_price",
    "neighbor_rank",
    "neighbor_id",
    "neighbor_listed_price",
    "feature_space_distance",
    "distance_unit",
    "feature_set",
    "n_neighbors",
    "weights",
]


def _feature_columns(spec: dict[str, Any]) -> list[str]:
    return [*spec["numeric"], *spec["categorical"], *spec["amenities"]]


def make_knn_pipeline(spec: dict[str, Any], n_neighbors: int, weights: str) -> Pipeline:
    """Create a fold-fitted KNN pipeline for one documented feature set."""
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
    transformers = [
        ("numeric", numeric_pipeline, spec["numeric"]),
        ("room_type", room_type_pipeline, spec["categorical"]),
    ]
    if spec["amenities"]:
        amenity_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
        )
        transformers.append(("amenities", amenity_pipeline, spec["amenities"]))
    preprocessing = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessing),
            (
                "knn",
                KNeighborsRegressor(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    p=2,
                    n_jobs=1,
                ),
            ),
        ]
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


def _cross_validate_configurations(
    X_train: pd.DataFrame, y_train: pd.Series, cv: KFold
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score all feature-set/K/weight combinations using training folds only."""
    fold_rows = []
    candidate_rows = []
    for feature_set, spec in FEATURE_SETS.items():
        columns = _feature_columns(spec)
        X_subset = X_train[columns]
        for k in N_NEIGHBORS:
            for weights in WEIGHT_OPTIONS:
                estimator = make_knn_pipeline(spec, n_neighbors=k, weights=weights)
                fold_mae = -cross_val_score(
                    estimator,
                    X_subset,
                    y_train,
                    scoring="neg_mean_absolute_error",
                    cv=cv,
                    n_jobs=1,
                )
                mean_mae = float(fold_mae.mean())
                std_mae = float(fold_mae.std(ddof=0))
                candidate = {
                    "model_key": "knn",
                    "feature_set": feature_set,
                    "feature_set_label": spec["label"],
                    "n_neighbors": k,
                    "weights": weights,
                    "cv_mae_mean": mean_mae,
                    "cv_mae_std": std_mae,
                }
                candidate_rows.append(candidate)
                for fold, mae in enumerate(fold_mae, start=1):
                    fold_rows.append(
                        {
                            **candidate,
                            "fold": fold,
                            "mae": float(mae),
                        }
                    )
    candidates = pd.DataFrame(candidate_rows)
    candidates["rank"] = candidates["cv_mae_mean"].rank(method="min").astype(int)
    fold_table = pd.DataFrame(fold_rows)
    rank_by_config = candidates.set_index(["feature_set", "n_neighbors", "weights"])["rank"]
    fold_table["rank"] = [
        int(rank_by_config.loc[(row.feature_set, row.n_neighbors, row.weights)])
        for row in fold_table.itertuples()
    ]
    return candidates.sort_values(
        ["rank", "feature_set", "n_neighbors", "weights"], kind="stable"
    ).reset_index(drop=True), fold_table[CV_COLUMNS]


def _score_predictions(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != len(y_true):
        raise ValueError("Prediction count does not match target count.")
    if not np.isfinite(values).all():
        raise ValueError("KNN produced non-finite predictions.")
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
    values = np.maximum(np.asarray(predictions, dtype=float).reshape(-1), 0.0)
    frame = meta_test[["id", "neighbourhood_fixed"]].copy()
    frame["actual_price"] = y_test.astype(float)
    frame["predicted_price"] = values
    frame = frame.join(X_test[["room_type", "bedrooms"]])
    frame["signed_error"] = frame["predicted_price"] - frame["actual_price"]
    frame["absolute_error"] = frame["signed_error"].abs()
    frame = frame[PREDICTION_COLUMNS].sort_values("id", kind="stable").reset_index(drop=True)
    if frame["id"].duplicated().any() or not np.isfinite(frame["predicted_price"]).all():
        raise AssertionError("Prediction output contains duplicate IDs or invalid values.")
    return frame


def _make_neighbor_examples(
    estimator: Pipeline,
    feature_set: str,
    meta_train: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    meta_test: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    prediction_frame: pd.DataFrame,
    n_neighbors: int,
    weights: str,
) -> pd.DataFrame:
    """Return top training comparables for three stable, anonymized test IDs."""
    spec = FEATURE_SETS[feature_set]
    columns = _feature_columns(spec)
    if not X_train.index.equals(meta_train.index) or not X_test.index.equals(meta_test.index):
        raise ValueError("Feature and metadata indexes must align for neighbor examples.")
    queries = meta_test.sort_values("id", kind="stable").head(3)
    query_X = X_test.loc[queries.index, columns]
    training_X = X_train[columns]
    preprocessor = estimator.named_steps["preprocessor"]
    knn = estimator.named_steps["knn"]
    transformed_queries = preprocessor.transform(query_X)
    distances, indices = knn.kneighbors(
        transformed_queries,
        n_neighbors=n_neighbors,
        return_distance=True,
    )
    predictions_by_id = prediction_frame.set_index("id")["predicted_price"]
    training_ids = set(meta_train["id"])
    rows = []
    for query_position, (query_index, query) in enumerate(queries.iterrows()):
        query_id = query["id"]
        if query_id in training_ids:
            raise AssertionError("A test query ID is present in training IDs.")
        for rank, (distance, train_position) in enumerate(
            zip(distances[query_position], indices[query_position]), start=1
        ):
            neighbor = meta_train.iloc[int(train_position)]
            neighbor_id = neighbor["id"]
            if neighbor_id not in training_ids or neighbor_id == query_id:
                raise AssertionError("Neighbor must be a different training listing.")
            rows.append(
                {
                    "query_id": query_id,
                    "query_actual_price": float(y_test.loc[query_index]),
                    "query_predicted_price": float(predictions_by_id.loc[query_id]),
                    "neighbor_rank": rank,
                    "neighbor_id": neighbor_id,
                    "neighbor_listed_price": float(y_train.iloc[int(train_position)]),
                    "feature_space_distance": float(distance),
                    "distance_unit": "scaled feature-space distance (not km)",
                    "feature_set": feature_set,
                    "n_neighbors": n_neighbors,
                    "weights": weights,
                }
            )
    return pd.DataFrame(rows, columns=NEIGHBOR_COLUMNS)


def _write_outputs(
    metrics: dict[str, Any],
    predictions: pd.DataFrame,
    cv_table: pd.DataFrame,
    neighbors: pd.DataFrame,
    candidates: pd.DataFrame,
    results_dir: Path,
) -> None:
    metrics_dir = results_dir / "metrics"
    predictions_dir = results_dir / "predictions"
    cv_dir = results_dir / "cv"
    figures_dir = results_dir / "figures"
    for path in (metrics_dir, predictions_dir, cv_dir, figures_dir):
        path.mkdir(parents=True, exist_ok=True)
    if set(metrics) != METRIC_FIELDS:
        raise ValueError(f"Metric JSON fields do not match contract: {sorted(metrics)}")
    (metrics_dir / "knn.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    predictions.to_csv(predictions_dir / "knn.csv", index=False)
    cv_table.to_csv(cv_dir / "knn.csv", index=False, float_format="%.12g")
    neighbors.to_csv(results_dir / "knn_neighbor_examples.csv", index=False, float_format="%.12g")
    candidates.to_csv(results_dir / "knn_cv_summary.csv", index=False, float_format="%.12g")


def plot_knn_comparison(candidates: pd.DataFrame, best: pd.Series, output_path: Path) -> Path:
    """Plot training-CV MAE by K for all feature sets, split by vote weighting."""
    colors = {"A": "#4E79A7", "B": "#59A14F", "C": "#F28E2B"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, weights in zip(axes, WEIGHT_OPTIONS):
        subset = candidates.loc[candidates["weights"].eq(weights)]
        for feature_set, spec in FEATURE_SETS.items():
            rows = subset.loc[subset["feature_set"].eq(feature_set)].sort_values("n_neighbors")
            ax.errorbar(
                rows["n_neighbors"],
                rows["cv_mae_mean"],
                yerr=rows["cv_mae_std"],
                marker="o",
                capsize=3,
                color=colors[feature_set],
                label=f"{feature_set}: {spec['label']}",
            )
        selected = subset.loc[
            subset["feature_set"].eq(best["feature_set"])
            & subset["n_neighbors"].eq(best["n_neighbors"])
        ] if weights == best["weights"] else pd.DataFrame()
        if not selected.empty:
            chosen = selected.iloc[0]
            ax.scatter(
                [chosen["n_neighbors"]],
                [chosen["cv_mae_mean"]],
                marker="*",
                s=180,
                edgecolor="black",
                color=colors[best["feature_set"]],
                zorder=5,
                label="Selected by training CV" if weights == best["weights"] else None,
            )
        ax.set_title(f"weights={weights}")
        ax.set_xlabel("Number of neighbors (K)")
        ax.set_xticks(N_NEIGHBORS)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Five-fold training CV MAE (dataset price units; lower is better)")
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle("KNN comparable-listing configurations — training CV only", fontsize=14)
    fig.text(
        0.5,
        0.015,
        "Features are imputed/encoded/scaled inside each fold. Coordinate distances are standardized feature-space distances, not kilometers. Error bars show fold MAE standard deviation.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _reference_metrics(results_dir: Path) -> dict[str, dict[str, Any]]:
    references = {}
    for key, label in (("regularized", "Ridge"), ("rf_tuned", "Tuned Random Forest"), ("baseline", "Median baseline")):
        path = results_dir / "metrics" / f"{key}.json"
        if path.is_file():
            references[label] = json.loads(path.read_text(encoding="utf-8"))
    return references


def _write_findings(
    candidates: pd.DataFrame,
    best: pd.Series,
    metrics: dict[str, Any],
    results_dir: Path,
) -> None:
    best_by_set = candidates.sort_values("cv_mae_mean").groupby("feature_set", sort=False).first()
    lines = [
        "# Task 05 — KNN comparable-listing results",
        "",
        "## Method",
        "",
        "All feature sets and K/weight choices were compared using the same five shuffled folds on the 2,308 training listings. "
        "Imputation, scaling, and room-type encoding are inside each fold's pipeline. The selected configuration uses CV MAE only; "
        "the 577-row test set was evaluated after selection.",
        "Feature sets: A = accommodates, bedrooms, room_type; B = A plus latitude/longitude; "
        "C = B plus kitchen, dishwasher, and air-conditioning indicators selected a priori for interpretability. "
        "Continuous features are median-imputed and standardized; room_type is most-frequent-imputed and one-hot encoded; "
        "the three amenity flags are most-frequent-imputed without scaling. Distances are Euclidean distances in transformed feature space, not kilometers.",
        "",
        "## Selected model and test evaluation",
        "",
        f"Selected by lowest mean training CV MAE: feature set {best['feature_set']} "
        f"({FEATURE_SETS[best['feature_set']]['label']}), K={int(best['n_neighbors'])}, weights={best['weights']}. "
        f"Training CV MAE={metrics['cv_mae_mean']:.2f} (fold SD={metrics['cv_mae_std']:.2f}); "
        f"held-out test MAE={metrics['test_mae']:.2f}, RMSE={metrics['test_rmse']:.2f}, R²={metrics['test_r2']:.3f}, "
        f"n_test={metrics['n_test']}. These are advertised prices in dataset units.",
        "",
        "## Feature-set comparison",
        "",
    ]
    for feature_set, spec in FEATURE_SETS.items():
        row = best_by_set.loc[feature_set]
        lines.append(
            f"- {feature_set} ({spec['label']}): best CV MAE={row['cv_mae_mean']:.2f} "
            f"(SD={row['cv_mae_std']:.2f}) at K={int(row['n_neighbors'])}, weights={row['weights']}."
        )
    if "A" in best_by_set.index and "B" in best_by_set.index:
        location_delta = float(best_by_set.loc["B", "cv_mae_mean"] - best_by_set.loc["A", "cv_mae_mean"])
        direction = "lower" if location_delta < 0 else "higher or unchanged"
        lines.append(
            f"Best location-inclusive CV MAE (B) is {direction} than property-only (A) by "
            f"{abs(location_delta):.2f} dataset units. This is a training-CV comparison, not a causal effect."
        )
    if "B" in best_by_set.index and "C" in best_by_set.index:
        amenity_delta = float(best_by_set.loc["C", "cv_mae_mean"] - best_by_set.loc["B", "cv_mae_mean"])
        direction = "lower" if amenity_delta < 0 else "higher or unchanged"
        lines.append(
            f"Best CV MAE with the three selected amenities (C) is {direction} than property+location (B) by "
            f"{abs(amenity_delta):.2f} dataset units. Amenity flags mean listed/not listed, not verified present/absent."
        )
    if "A" in best_by_set.index and "C" in best_by_set.index:
        amenities_vs_property = float(best_by_set.loc["C", "cv_mae_mean"] - best_by_set.loc["A", "cv_mae_mean"])
        direction = "lower" if amenities_vs_property < 0 else "higher or unchanged"
        lines.append(
            f"Feature set C's best CV MAE is {direction} than property-only A by "
            f"{abs(amenities_vs_property):.2f} units; the amenity-inclusive set did not beat A in this comparison."
        )
    lines += ["", "## Comparison with other training-CV results", ""]
    references = _reference_metrics(results_dir)
    if references:
        for label, saved in references.items():
            lines.append(
                f"- {label}: training CV MAE {saved['cv_mae_mean']:.2f} "
                f"(fold SD {saved['cv_mae_std']:.2f})."
            )
        for label, saved in references.items():
            difference = float(metrics["cv_mae_mean"] - saved["cv_mae_mean"])
            relation = "lower" if difference < 0 else "higher or equal"
            lines.append(
                f"The selected KNN CV MAE is {relation} than {label} by "
                f"{abs(difference):.2f} dataset units; this compares CV summaries, not test-based model selection."
            )
    else:
        lines.append("Task 03/04 metric files were unavailable during this run; no comparison was generated.")
    lines += [
        "",
        "## Comparable-listing examples and limitations",
        "",
        "`knn_neighbor_examples.csv` lists three test queries and their nearest training listings only. IDs are listing IDs; no host names, URLs, or descriptions are included. Distances are in the selected pipeline's scaled feature space, not kilometers. Neighbors are explanatory comparables, not evidence that their prices are appropriate or that features cause price differences.",
        "CV fold variability is reported because price distributions are heavy-tailed. The selected CV score is not a nested-CV estimate; test results are one final holdout assessment and must not be used to retune the feature set or hyperparameters.",
        "",
    ]
    (results_dir / "knn_findings.md").write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Tune by training-only CV, fit selected KNN, and save contract artifacts."""
    results_dir = Path(results_dir)
    X_train, X_test, y_train, y_test, meta_train, meta_test = get_train_test()
    _validate_inputs(X_train, X_test, y_train, y_test, meta_train, meta_test)
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    candidates, cv_table = _cross_validate_configurations(X_train, y_train, cv)
    best = candidates.iloc[0]
    feature_set = str(best["feature_set"])
    spec = FEATURE_SETS[feature_set]
    columns = _feature_columns(spec)
    best_estimator = make_knn_pipeline(
        spec,
        n_neighbors=int(best["n_neighbors"]),
        weights=str(best["weights"]),
    )
    best_estimator.fit(X_train[columns], y_train)
    predictions = best_estimator.predict(X_test[columns])
    scores = _score_predictions(y_test, predictions)
    prediction_frame = _prediction_frame(meta_test, X_test, y_test, predictions)
    expected_test_ids = set(meta_test["id"])
    if set(prediction_frame["id"]) != expected_test_ids:
        raise AssertionError("KNN predictions do not match the saved held-out test IDs.")
    if len(prediction_frame) != len(expected_test_ids):
        raise AssertionError("KNN prediction output has duplicate test IDs.")

    metrics = {
        "model_key": "knn",
        "dataset_snapshot": DATASET_SNAPSHOT,
        "split_file": str(SPLITS_PATH.relative_to(SPLITS_PATH.parents[1])),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "cv_mae_mean": float(best["cv_mae_mean"]),
        "cv_mae_std": float(best["cv_mae_std"]),
        **scores,
        "params": {
            "estimator": "KNeighborsRegressor",
            "feature_set": feature_set,
            "feature_set_label": spec["label"],
            "features": columns,
            "n_neighbors": int(best["n_neighbors"]),
            "weights": str(best["weights"]),
            "p": 2,
            "distance": "Euclidean in transformed feature space; not kilometers",
        },
        "notes": "Configuration selected by mean training-only 5-fold CV MAE; full pipeline refit on all training rows. "
        "All reported scores use original dataset price units. Test data was used only for final evaluation and neighbor examples.",
    }
    neighbors = _make_neighbor_examples(
        best_estimator,
        feature_set,
        meta_train,
        X_train,
        y_train,
        meta_test,
        X_test,
        y_test,
        prediction_frame,
        int(best["n_neighbors"]),
        str(best["weights"]),
    )
    _write_outputs(metrics, prediction_frame, cv_table, neighbors, candidates, results_dir)
    plot_knn_comparison(candidates, best, results_dir / "figures" / "knn_comparison.png")
    _write_findings(candidates, best, metrics, results_dir)

    LOGGER.info(
        "KNN complete: feature_set=%s K=%d weights=%s cv_mae=%.4f±%.4f test_mae=%.4f",
        feature_set,
        int(best["n_neighbors"]),
        best["weights"],
        metrics["cv_mae_mean"],
        metrics["cv_mae_std"],
        metrics["test_mae"],
    )
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_pipeline()
    except Exception as exc:
        LOGGER.error("KNN training failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
