"""Evaluate geographic radius neighbors and an RF-fallback hybrid.

Run from the repository root with: python -m src.radius_neighbors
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from src.data_utils import get_train_test
from src.project_config import (
    CORE_FEATURES,
    DATASET_SNAPSHOT,
    RESULTS_DIR,
    SEED,
    SPLITS_PATH,
)
from src.tune_random_forest import make_rf_pipeline

LOGGER = logging.getLogger("radius_neighbors")
EARTH_RADIUS_KM = 6371.0
RADIUS_CANDIDATES_KM = [0.5, 1.0, 2.0]
MIN_NEIGHBOR_CANDIDATES = [3, 5]
COMPARABILITY_RULES = {
    "room_type": "same nonmissing room_type",
    "room_type_size": (
        "same nonmissing room_type; both bedrooms known and within ±1; "
        "both accommodates known and within ±2"
    ),
}
N_SPLITS = 5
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
CONFIG_COLUMNS = ["radius_km", "min_neighbors", "comparability"]
CV_COLUMNS = [
    "model_key",
    *CONFIG_COLUMNS,
    "fold",
    "validation_n",
    "radius_covered_n",
    "radius_uncovered_n",
    "radius_coverage",
    "radius_covered_mae",
    "hybrid_mae",
    "mean_neighbor_count",
    "median_neighbor_count",
    "hybrid_cv_mae_mean",
    "hybrid_cv_mae_std",
    "rank",
]
NEIGHBOR_EXAMPLE_COLUMNS = [
    "query_id",
    "query_actual_price",
    "query_hybrid_price",
    "query_radius_price",
    "neighbor_rank",
    "neighbor_id",
    "neighbor_listed_price",
    "distance_km",
    "radius_km",
    "total_qualifying_neighbors",
    "min_neighbors",
    "comparability",
    "room_type_match",
    "bedrooms_difference",
    "accommodates_difference",
]


def haversine_distance_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Return great-circle distance using latitude/longitude in degrees.

    Inputs broadcast like NumPy arrays. Invalid or out-of-range coordinates
    produce infinity, which safely excludes that pair from radius queries.
    """
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(
        np.asarray(lat1, dtype=float),
        np.asarray(lon1, dtype=float),
        np.asarray(lat2, dtype=float),
        np.asarray(lon2, dtype=float),
    )
    valid = (
        np.isfinite(lat1)
        & np.isfinite(lon1)
        & np.isfinite(lat2)
        & np.isfinite(lon2)
        & (np.abs(lat1) <= 90)
        & (np.abs(lat2) <= 90)
        & (np.abs(lon1) <= 180)
        & (np.abs(lon2) <= 180)
    )
    phi1 = np.radians(np.where(valid, lat1, 0.0))
    phi2 = np.radians(np.where(valid, lat2, 0.0))
    d_phi = phi2 - phi1
    d_lambda = np.radians(np.where(valid, lon2 - lon1, 0.0))
    a = np.sin(d_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(d_lambda / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    central_angle = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return np.where(valid, EARTH_RADIUS_KM * central_angle, np.inf)


def haversine_matrix(query: pd.DataFrame, training: pd.DataFrame) -> np.ndarray:
    """Build query-by-training geographic distances in kilometers."""
    query_lat = pd.to_numeric(query["latitude"], errors="coerce").to_numpy(dtype=float)
    query_lon = pd.to_numeric(query["longitude"], errors="coerce").to_numpy(dtype=float)
    train_lat = pd.to_numeric(training["latitude"], errors="coerce").to_numpy(dtype=float)
    train_lon = pd.to_numeric(training["longitude"], errors="coerce").to_numpy(dtype=float)
    return haversine_distance_km(
        query_lat[:, None], query_lon[:, None], train_lat[None, :], train_lon[None, :]
    )


def _numeric_array(frame: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def _room_array(frame: pd.DataFrame) -> np.ndarray:
    return frame["room_type"].astype("string").fillna("").astype(str).to_numpy()


def _eligible_neighbor_indices(
    query: pd.DataFrame,
    training: pd.DataFrame,
    distance_row: np.ndarray,
    radius_km: float,
    comparability: str,
) -> np.ndarray:
    if comparability not in COMPARABILITY_RULES:
        raise ValueError(f"Unknown comparability rule: {comparability}")
    mask = np.isfinite(distance_row) & (distance_row <= radius_km)
    query_room = str(query["room_type"]) if pd.notna(query["room_type"]) else ""
    train_room = _room_array(training)
    mask &= (train_room == query_room) & (query_room != "")
    if comparability == "room_type_size":
        query_bedrooms = pd.to_numeric(pd.Series([query["bedrooms"]]), errors="coerce").iloc[0]
        query_capacity = pd.to_numeric(pd.Series([query["accommodates"]]), errors="coerce").iloc[0]
        train_bedrooms = _numeric_array(training, "bedrooms")
        train_capacity = _numeric_array(training, "accommodates")
        # Missing size values do not qualify for the stricter room-size rule.
        if pd.isna(query_bedrooms) or pd.isna(query_capacity):
            return np.array([], dtype=int)
        mask &= np.isfinite(train_bedrooms) & (np.abs(train_bedrooms - float(query_bedrooms)) <= 1)
        mask &= np.isfinite(train_capacity) & (np.abs(train_capacity - float(query_capacity)) <= 2)
    indices = np.flatnonzero(mask)
    if len(indices):
        indices = indices[np.argsort(distance_row[indices], kind="stable")]
    return indices


def radius_estimates(
    distances: np.ndarray,
    query: pd.DataFrame,
    training: pd.DataFrame,
    training_prices: pd.Series,
    radius_km: float,
    min_neighbors: int,
    comparability: str,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Estimate covered queries by mean training-neighbor price; others NaN."""
    if distances.shape != (len(query), len(training)):
        raise ValueError("Distance matrix dimensions do not match query/training rows.")
    if len(training_prices) != len(training):
        raise ValueError("Training prices are not aligned with training listings.")
    estimates = np.full(len(query), np.nan, dtype=float)
    counts = np.zeros(len(query), dtype=int)
    neighbors: list[np.ndarray] = []
    prices = training_prices.to_numpy(dtype=float)
    for query_position in range(len(query)):
        indices = _eligible_neighbor_indices(
            query.iloc[query_position],
            training,
            distances[query_position],
            radius_km,
            comparability,
        )
        neighbors.append(indices)
        counts[query_position] = len(indices)
        if len(indices) >= min_neighbors:
            estimates[query_position] = float(prices[indices].mean())
    return estimates, counts, neighbors


def _fallback_parameters() -> dict[str, Any]:
    """Use Task 04's fixed original-RF reference settings for fallback."""
    path = RESULTS_DIR / "metrics" / "rf_original.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Task 07 hybrid needs results/metrics/rf_original.json to recover the "
            "pre-specified RF fallback settings. Pure radius diagnostics cannot continue without it."
        )
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if metrics.get("model_key") != "rf_original":
        raise ValueError("RF fallback metrics file does not describe rf_original.")
    params = metrics.get("params", {})
    keys = ["n_estimators", "max_depth", "min_samples_leaf", "max_features", "random_state", "n_jobs"]
    if any(key not in params for key in keys):
        raise ValueError("RF fallback metrics are missing required estimator parameters.")
    return {f"regressor__forest__{key}": params[key] for key in keys}


def make_fallback_estimator(parameters: dict[str, Any]):
    """Build Task 04's RF reference pipeline with its saved fixed parameters."""
    estimator = make_rf_pipeline()
    estimator.set_params(**parameters)
    return estimator


def _validate_inputs(X_train, X_test, y_train, y_test, meta_train, meta_test) -> None:
    if list(X_train.columns) != CORE_FEATURES or list(X_test.columns) != CORE_FEATURES:
        raise ValueError("Train/test features do not match Task 01's 17-feature contract.")
    for X, y, meta, name in (
        (X_train, y_train, meta_train, "train"),
        (X_test, y_test, meta_test, "test"),
    ):
        if not X.index.equals(y.index) or not X.index.equals(meta.index):
            raise ValueError(f"{name} features, targets, and metadata are misaligned.")
        if len(X) != len(y) or meta["id"].isna().any() or meta["id"].duplicated().any():
            raise ValueError(f"{name} row counts or IDs are invalid.")
        if not np.isfinite(y.to_numpy(dtype=float)).all() or (y <= 0).any():
            raise ValueError(f"{name} target prices must be finite and positive.")
    if set(meta_train["id"]) & set(meta_test["id"]):
        raise ValueError("Train/test IDs overlap.")
    for column in ("latitude", "longitude"):
        values = pd.to_numeric(X_train[column], errors="coerce")
        if column == "latitude" and (~values.dropna().between(-90, 90)).any():
            raise ValueError("Latitude values must be in [-90, 90].")
        if column == "longitude" and (~values.dropna().between(-180, 180)).any():
            raise ValueError("Longitude values must be in [-180, 180].")


def _fold_experiments(X_train, y_train, meta_train, fallback_parameters):
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    rows = []
    for fold, (fit_positions, validation_positions) in enumerate(cv.split(X_train), start=1):
        X_fit, X_validation = X_train.iloc[fit_positions], X_train.iloc[validation_positions]
        y_fit, y_validation = y_train.iloc[fit_positions], y_train.iloc[validation_positions]
        meta_fit = meta_train.iloc[fit_positions]
        meta_validation = meta_train.iloc[validation_positions]
        if set(meta_fit["id"]) & set(meta_validation["id"]):
            raise AssertionError("CV training and validation IDs overlap.")
        distances = haversine_matrix(X_validation, X_fit)
        fallback = make_fallback_estimator(fallback_parameters)
        fallback.fit(X_fit, y_fit)
        fallback_predictions = np.asarray(fallback.predict(X_validation), dtype=float).reshape(-1)
        if not np.isfinite(fallback_predictions).all() or (fallback_predictions < 0).any():
            raise ValueError("Fold-fitted RF fallback produced invalid predictions.")
        for radius_km in RADIUS_CANDIDATES_KM:
            for min_neighbors in MIN_NEIGHBOR_CANDIDATES:
                for comparability in COMPARABILITY_RULES:
                    radius_pred, counts, _ = radius_estimates(
                        distances,
                        X_validation,
                        X_fit,
                        y_fit,
                        radius_km,
                        min_neighbors,
                        comparability,
                    )
                    covered = np.isfinite(radius_pred)
                    hybrid_pred = fallback_predictions.copy()
                    hybrid_pred[covered] = radius_pred[covered]
                    signed_hybrid = hybrid_pred - y_validation.to_numpy(dtype=float)
                    signed_radius = radius_pred[covered] - y_validation.to_numpy(dtype=float)[covered]
                    rows.append(
                        {
                            "radius_km": radius_km,
                            "min_neighbors": min_neighbors,
                            "comparability": comparability,
                            "fold": fold,
                            "validation_n": len(y_validation),
                            "radius_covered_n": int(covered.sum()),
                            "radius_uncovered_n": int((~covered).sum()),
                            "radius_coverage": float(covered.mean()),
                            "radius_covered_mae": float(np.abs(signed_radius).mean()) if covered.any() else np.nan,
                            "radius_covered_abs_error_sum": float(np.abs(signed_radius).sum()),
                            "hybrid_mae": float(np.abs(signed_hybrid).mean()),
                            "mean_neighbor_count": float(counts.mean()),
                            "median_neighbor_count": float(np.median(counts)),
                        }
                    )
    fold_table = pd.DataFrame(rows)
    candidates = []
    config_keys = CONFIG_COLUMNS
    for config, group in fold_table.groupby(config_keys, sort=False, dropna=False):
        validation_n = int(group.validation_n.sum())
        covered_n = int(group.radius_covered_n.sum())
        hybrid_scores = group.hybrid_mae.to_numpy(dtype=float)
        candidates.append(
            {
                "radius_km": float(config[0]),
                "min_neighbors": int(config[1]),
                "comparability": str(config[2]),
                "cv_coverage": covered_n / validation_n,
                "cv_coverage_fold_sd": float(group.radius_coverage.std(ddof=0)),
                "cv_covered_n": covered_n,
                "cv_uncovered_n": validation_n - covered_n,
                "cv_radius_covered_mae": (
                    float(group.radius_covered_abs_error_sum.sum() / covered_n) if covered_n else np.nan
                ),
                "cv_hybrid_mae_mean": float(hybrid_scores.mean()),
                "cv_hybrid_mae_std": float(hybrid_scores.std(ddof=0)),
                "cv_mean_neighbor_count": float(
                    np.average(group.mean_neighbor_count, weights=group.validation_n)
                ),
                "cv_median_neighbor_count": float(group.median_neighbor_count.mean()),
            }
        )
    candidate_table = pd.DataFrame(candidates)
    candidate_table["rank"] = candidate_table["cv_hybrid_mae_mean"].rank(method="min").astype(int)
    candidate_table = candidate_table.sort_values(
        ["rank", "radius_km", "min_neighbors", "comparability"], kind="stable"
    ).reset_index(drop=True)
    rank_lookup = candidate_table.set_index(config_keys)["rank"]
    mean_lookup = candidate_table.set_index(config_keys)["cv_hybrid_mae_mean"]
    std_lookup = candidate_table.set_index(config_keys)["cv_hybrid_mae_std"]
    fold_table["model_key"] = "hybrid"
    keys = list(zip(fold_table.radius_km, fold_table.min_neighbors, fold_table.comparability))
    fold_table["rank"] = [int(rank_lookup.loc[key]) for key in keys]
    fold_table["hybrid_cv_mae_mean"] = [float(mean_lookup.loc[key]) for key in keys]
    fold_table["hybrid_cv_mae_std"] = [float(std_lookup.loc[key]) for key in keys]
    best = candidate_table.iloc[0]
    best_mask = (
        fold_table.radius_km.eq(best.radius_km)
        & fold_table.min_neighbors.eq(best.min_neighbors)
        & fold_table.comparability.eq(best.comparability)
    )
    best_fold = fold_table.loc[best_mask].copy()
    best["cv_radius_covered_mae_std"] = float(best_fold.radius_covered_mae.std(ddof=0))
    return candidate_table, fold_table, best, best_fold


def _score(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != len(y_true) or not np.isfinite(values).all():
        raise ValueError("Predictions must be finite and match target length.")
    values = np.maximum(values, 0.0)
    actual = y_true.to_numpy(dtype=float)
    return {
        "test_mae": float(mean_absolute_error(actual, values)),
        "test_rmse": float(np.sqrt(mean_squared_error(actual, values))),
        "test_r2": float(r2_score(actual, values)),
    }


def _prediction_frame(meta, X, y, predictions) -> pd.DataFrame:
    if not meta.index.equals(X.index) or not meta.index.equals(y.index):
        raise ValueError("Prediction features, targets, and metadata are misaligned.")
    values = np.maximum(np.asarray(predictions, dtype=float).reshape(-1), 0.0)
    frame = meta[["id", "neighbourhood_fixed"]].copy()
    frame["actual_price"] = y.astype(float)
    frame["predicted_price"] = values
    frame = frame.join(X[["room_type", "bedrooms"]])
    frame["signed_error"] = frame.predicted_price - frame.actual_price
    frame["absolute_error"] = frame.signed_error.abs()
    return frame[PREDICTION_COLUMNS].sort_values("id", kind="stable").reset_index(drop=True)


def _neighbor_examples(
    best,
    X_train,
    y_train,
    meta_train,
    X_test,
    y_test,
    meta_test,
    hybrid_frame,
    test_radius_predictions,
    test_neighbor_indices,
    test_neighbor_counts,
    test_distance_matrix,
) -> pd.DataFrame:
    covered_positions = np.flatnonzero(np.isfinite(test_radius_predictions))
    covered_positions = sorted(covered_positions, key=lambda i: str(meta_test.iloc[i]["id"]))[:3]
    hybrid_by_id = hybrid_frame.set_index("id").predicted_price
    rows = []
    for query_position in covered_positions:
        query = X_test.iloc[query_position]
        query_meta = meta_test.iloc[query_position]
        query_id = query_meta["id"]
        query_bedrooms = query.bedrooms
        query_capacity = query.accommodates
        ranked = test_neighbor_indices[query_position]
        for rank, neighbor_position in enumerate(ranked[:5], start=1):
            neighbor = X_train.iloc[int(neighbor_position)]
            neighbor_meta = meta_train.iloc[int(neighbor_position)]
            if neighbor_meta.id == query_id:
                raise AssertionError("Neighbor example contains its own query.")
            distance = float(test_distance_matrix[query_position, int(neighbor_position)])
            rows.append(
                {
                    "query_id": query_id,
                    "query_actual_price": float(y_test.iloc[query_position]),
                    "query_hybrid_price": float(hybrid_by_id.loc[query_id]),
                    "query_radius_mean_price": float(test_radius_predictions[query_position]),
                    "neighbor_rank": rank,
                    "neighbor_id": neighbor_meta.id,
                    "neighbor_listed_price": float(y_train.iloc[int(neighbor_position)]),
                    "distance_km": float(distance),
                    "radius_km": float(best.radius_km),
                    "total_qualifying_neighbors": int(test_neighbor_counts[query_position]),
                    "min_neighbors": int(best.min_neighbors),
                    "comparability": best.comparability,
                    "room_type_match": bool(query.room_type == neighbor.room_type),
                    "bedrooms_difference": (
                        abs(float(query_bedrooms) - float(neighbor.bedrooms))
                        if pd.notna(query_bedrooms) and pd.notna(neighbor.bedrooms) else np.nan
                    ),
                    "accommodates_difference": abs(float(query_capacity) - float(neighbor.accommodates)),
                }
            )
    return pd.DataFrame(rows, columns=NEIGHBOR_EXAMPLE_COLUMNS)


def _write_outputs(output_dir, hybrid_metrics, hybrid_predictions, hybrid_cv, fold_coverage,
                   coverage_summary, radius_covered_predictions, radius_covered_summary,
                   neighbor_examples, radius_metrics=None, radius_predictions=None, radius_cv=None):
    for subdir in ("metrics", "predictions", "cv", "figures"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics" / "hybrid.json").write_text(
        json.dumps(hybrid_metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    hybrid_predictions.to_csv(output_dir / "predictions" / "hybrid.csv", index=False)
    hybrid_cv.to_csv(output_dir / "cv" / "hybrid.csv", index=False, float_format="%.12g")
    fold_coverage.to_csv(output_dir / "hybrid_cv_folds.csv", index=False, float_format="%.12g")
    coverage_summary.to_csv(output_dir / "neighbor_coverage.csv", index=False, float_format="%.12g")
    radius_covered_predictions.to_csv(output_dir / "radius_covered_predictions.csv", index=False)
    radius_covered_summary.to_csv(output_dir / "radius_covered_summary.csv", index=False, float_format="%.12g")
    neighbor_examples.to_csv(output_dir / "radius_neighbor_examples.csv", index=False, float_format="%.12g")
    if radius_metrics is not None:
        (output_dir / "metrics" / "radius.json").write_text(
            json.dumps(radius_metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        radius_predictions.to_csv(output_dir / "predictions" / "radius.csv", index=False)
        radius_cv.to_csv(output_dir / "cv" / "radius.csv", index=False, float_format="%.12g")


def plot_neighbor_coverage(candidates, best, test_coverage, path: Path) -> None:
    colors = {3: "#2878B5", 5: "#F28E2B"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, comparability in zip(axes, COMPARABILITY_RULES):
        subset = candidates.loc[candidates.comparability.eq(comparability)]
        for min_neighbors in MIN_NEIGHBOR_CANDIDATES:
            rows = subset.loc[subset.min_neighbors.eq(min_neighbors)].sort_values("radius_km")
            ax.errorbar(
                rows.radius_km,
                rows.cv_coverage,
                yerr=rows.cv_coverage_fold_sd,
                marker="o",
                capsize=3,
                color=colors[min_neighbors],
                label=f"Minimum neighbors={min_neighbors}",
            )
        if comparability == best.comparability:
            ax.scatter(
                [best.radius_km], [best.cv_coverage], marker="*", s=180,
                color=colors[int(best.min_neighbors)], edgecolor="black", zorder=5,
                label="Selected hybrid setting (CV)",
            )
            ax.annotate(
                f"Selected: {best.radius_km:g} km, min={int(best.min_neighbors)}",
                xy=(best.radius_km, best.cv_coverage),
                xytext=(12, -24),
                textcoords="offset points",
                fontsize=8,
                arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.8},
            )
        ax.set_title(comparability.replace("_", " ").capitalize())
        ax.set_xlabel("Geographic radius (km; haversine)")
        ax.set_xticks(RADIUS_CANDIDATES_KM)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean 5-fold training validation coverage")
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle("Geographic radius coverage by CV configuration", fontsize=14)
    fig.text(
        0.5, 0.015,
        f"Selected hybrid setting test coverage={test_coverage:.1%} (post-selection); bars show CV fold variability.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _reference_metrics() -> dict[str, dict[str, Any]]:
    references = {}
    for key, label in (
        ("knn", "KNN"),
        ("regularized", "Ridge"),
        ("rf_tuned", "Tuned RF"),
        ("rf_original", "Original RF"),
        ("baseline", "Median baseline"),
    ):
        path = RESULTS_DIR / "metrics" / f"{key}.json"
        if path.is_file():
            references[label] = json.loads(path.read_text(encoding="utf-8"))
    return references


def _write_findings(output_dir, candidates, best, hybrid_metrics, radius_covered_summary,
                    radius_metrics, test_coverage):
    fallback_params = hybrid_metrics["params"]["fallback_params"]
    lines = [
        "# Task 07 — geographic radius neighbors and hybrid fallback",
        "",
        "## Method and selection",
        "",
        f"Radius neighbors use haversine great-circle distance with Earth radius {EARTH_RADIUS_KM:.0f} km. "
        "Every query uses only the current fold's training listings during CV, and only the fixed training split at test time. "
        "Same room type is required; the stricter size rule also requires known bedrooms within ±1 and capacity within ±2. "
        "Missing size values fail the stricter rule but remain usable under the same-room rule. Radius price estimates are simple means of qualifying training-listed prices; zero-distance neighbors are included with equal weight.",
        "",
        "The hybrid fallback is Task 04's pre-specified rf_original configuration, refitted inside every CV fold and on the full training split. "
        f"Its fixed forest settings are {json.dumps(fallback_params, sort_keys=True)}. "
        "Radius, minimum-neighbor, and comparability settings are selected by mean full-hybrid CV MAE, which uses the fallback for uncovered validation listings. "
        "The fallback's parameters are fixed from the original RF reference, not retuned by Task 07.",
        "",
        "## Selected configuration and results",
        "",
        f"Selected setting: radius={best.radius_km:g} km, minimum neighbors={int(best.min_neighbors)}, "
        f"comparability={best.comparability}. Hybrid CV MAE={hybrid_metrics['cv_mae_mean']:.2f} "
        f"(fold SD={hybrid_metrics['cv_mae_std']:.2f}) and complete held-out test MAE={hybrid_metrics['test_mae']:.2f}, "
        f"RMSE={hybrid_metrics['test_rmse']:.2f}, R²={hybrid_metrics['test_r2']:.3f} on {hybrid_metrics['n_test']} listings.",
        f"The pure-radius component covered {int(radius_covered_summary['n_covered'])}/{int(radius_covered_summary['n_test'])} test listings "
        f"({test_coverage:.1%}); its covered-only MAE is {radius_covered_summary['covered_test_mae']:.2f} dataset units. "
        "This is not comparable to whole-test MAE because uncovered listings are absent from the radius-only score.",
        "",
        "## Candidate coverage and prediction quality",
        "",
        "`neighbor_coverage.csv` records all radius/minimum/comparability candidates using training CV coverage, covered-only radius MAE, "
        "and complete-hybrid CV MAE. Test coverage is populated only for the CV-selected hybrid setting and was not used for selection.",
        "",
        "## Comparison and interpretation",
        "",
    ]
    references = _reference_metrics()
    for label, saved in references.items():
        lines.append(
            f"- {label}: training CV MAE {saved['cv_mae_mean']:.2f} (fold SD {saved['cv_mae_std']:.2f}); "
            f"held-out test MAE {saved['test_mae']:.2f}."
        )
    if references:
        for label, saved in references.items():
            delta = float(hybrid_metrics["cv_mae_mean"] - saved["cv_mae_mean"])
            relation = "lower" if delta < 0 else "higher or equal"
            lines.append(f"Hybrid CV MAE is {relation} than {label} by {abs(delta):.2f} dataset units.")
        comparable_test = ["KNN", "Ridge", "Tuned RF", "Original RF", "Median baseline"]
        for label in comparable_test:
            if label in references:
                saved = references[label]
                delta = float(hybrid_metrics["test_mae"] - saved["test_mae"])
                relation = "lower" if delta < 0 else "higher or equal"
                lines.append(
                    f"On the complete 577-row test set, hybrid MAE is {relation} than {label} "
                    f"by {abs(delta):.2f} dataset units; this is post-selection reporting, not tuning."
                )
    lines.append(
        f"Pure-radius covered-only MAE is {radius_covered_summary['covered_test_mae']:.2f} "
        f"on {int(radius_covered_summary['n_covered'])}/{int(radius_covered_summary['n_test'])} test listings; "
        "it is not a like-for-like comparison with complete-test KNN, hybrid, Ridge, RF or baseline MAE."
    )
    lines += [
        "",
        "A radius-only prediction compares a listing with nearby listings of the same room type (and, for the stricter rule, similar size). "
        "The hybrid trades some pure-neighbor simplicity for complete test coverage by using the original Random Forest fallback when too few comparables exist. "
        "A neighbor's listed price is an observed comparison, not proof of an appropriate price or a causal effect.",
        "Distances are genuine geographic kilometers from haversine calculations. Neighbor feature tables include listing IDs only, "
        "not host names, URLs, or descriptions. Prices remain in dataset units because currency is unverified.",
        "",
        "## Artifacts",
        "",
        "- `results/neighbor_coverage.csv`: CV candidate coverage and errors; selected-setting test coverage reported separately.",
        "- `results/hybrid_cv_folds.csv`, `results/cv/hybrid.csv`, `results/metrics/hybrid.json`, `results/predictions/hybrid.csv`.",
        "- `results/radius_covered_predictions.csv` and `results/radius_covered_summary.csv`: covered-only output.",
        "- `results/radius_neighbor_examples.csv`: selected test queries with top training comparables and true geographic distances.",
        "- A whole-test `radius.json`/`radius.csv` is written only if the selected pure-radius rule covers every test listing and every CV validation fold; otherwise no full-radius metric is fabricated.",
        "",
    ]
    (output_dir / "radius_findings.md").write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Tune radius/hybrid on training folds, then evaluate the fixed holdout."""
    output_dir = Path(output_dir)
    X_train, X_test, y_train, y_test, meta_train, meta_test = get_train_test()
    _validate_inputs(X_train, X_test, y_train, y_test, meta_train, meta_test)
    fallback_parameters = _fallback_parameters()
    candidate_table, fold_table, best, best_fold = _fold_experiments(
        X_train, y_train, meta_train, fallback_parameters
    )
    fallback = make_fallback_estimator(fallback_parameters)
    with threadpool_limits(limits=1):
        fallback.fit(X_train, y_train)
        fallback_test = np.maximum(np.asarray(fallback.predict(X_test), dtype=float).reshape(-1), 0.0)

    test_distances = haversine_matrix(X_test, X_train)
    radius_test, test_neighbor_counts, test_neighbor_indices = radius_estimates(
        test_distances,
        X_test,
        X_train,
        y_train,
        float(best.radius_km),
        int(best.min_neighbors),
        str(best.comparability),
    )
    covered = np.isfinite(radius_test)
    hybrid_test = fallback_test.copy()
    hybrid_test[covered] = radius_test[covered]
    hybrid_scores = _score(y_test, hybrid_test)
    hybrid_frame = _prediction_frame(meta_test, X_test, y_test, hybrid_test)
    expected_test_ids = set(meta_test["id"])
    if set(hybrid_frame.id) != expected_test_ids or len(hybrid_frame) != len(expected_test_ids):
        raise AssertionError("Hybrid predictions must contain every saved test ID exactly once.")
    hybrid_metrics = {
        "model_key": "hybrid",
        "dataset_snapshot": DATASET_SNAPSHOT,
        "split_file": str(SPLITS_PATH.relative_to(SPLITS_PATH.parents[1])),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "cv_mae_mean": float(best.cv_hybrid_mae_mean),
        "cv_mae_std": float(best.cv_hybrid_mae_std),
        **hybrid_scores,
        "params": {
            "estimator": "geographic radius mean with original Random Forest fallback",
            "radius_km": float(best.radius_km),
            "min_neighbors": int(best.min_neighbors),
            "comparability": str(best.comparability),
            "fallback_model": "rf_original",
            "fallback_params": fallback_parameters,
            "distance": "haversine great-circle kilometers",
            "neighbor_aggregation": "unweighted mean of qualifying training prices",
        },
        "notes": "Radius/comparability settings selected using training-only 5-fold complete-hybrid CV MAE. "
        "Uncovered rows use the fixed Task 04 original-RF configuration, refit on the permitted training data. "
        "All metrics are on original dataset price units; the test set was used only for final evaluation and examples.",
    }
    hybrid_cv = fold_table[CV_COLUMNS].copy()

    n_covered = int(covered.sum())
    test_coverage = float(covered.mean())
    if covered.any():
        radius_covered_frame = _prediction_frame(
            meta_test.loc[covered],
            X_test.loc[covered],
            y_test.loc[covered],
            radius_test[covered],
        )
        radius_covered_scores = _score(y_test.loc[covered], radius_test[covered])
        covered_test_mae = radius_covered_scores["test_mae"]
    else:
        radius_covered_frame = pd.DataFrame(columns=PREDICTION_COLUMNS)
        radius_covered_scores = {"test_mae": np.nan, "test_rmse": np.nan, "test_r2": np.nan}
        covered_test_mae = np.nan
    radius_covered_summary = {
        "model_key": "radius_covered_only",
        "radius_km": float(best.radius_km),
        "min_neighbors": int(best.min_neighbors),
        "comparability": str(best.comparability),
        "n_test": len(y_test),
        "n_covered": n_covered,
        "n_uncovered": len(y_test) - n_covered,
        "coverage": test_coverage,
        "covered_test_mae": covered_test_mae,
        "covered_test_rmse": radius_covered_scores["test_rmse"],
        "covered_test_r2": radius_covered_scores["test_r2"],
        "score_scope": "covered test listings only; not whole-test comparable",
    }
    coverage_summary = candidate_table.copy()
    coverage_summary["selected_for_hybrid"] = (
        coverage_summary.radius_km.eq(best.radius_km)
        & coverage_summary.min_neighbors.eq(best.min_neighbors)
        & coverage_summary.comparability.eq(best.comparability)
    )
    coverage_summary["selected_test_n_covered"] = np.nan
    coverage_summary["selected_test_coverage"] = np.nan
    selected_mask = coverage_summary.selected_for_hybrid
    coverage_summary.loc[selected_mask, "selected_test_n_covered"] = n_covered
    coverage_summary.loc[selected_mask, "selected_test_coverage"] = test_coverage

    neighbor_examples = _neighbor_examples(
        best,
        X_train,
        y_train,
        meta_train,
        X_test,
        y_test,
        meta_test,
        hybrid_frame,
        radius_test,
        test_neighbor_indices,
        test_neighbor_counts,
        test_distances,
    )
    radius_metrics = radius_predictions = radius_cv = None
    all_cv_covered = bool(best_fold.radius_coverage.eq(1.0).all())
    if test_coverage == 1.0 and all_cv_covered:
        radius_metrics = {
            "model_key": "radius",
            "dataset_snapshot": DATASET_SNAPSHOT,
            "split_file": str(SPLITS_PATH.relative_to(SPLITS_PATH.parents[1])),
            "n_train": len(y_train),
            "n_test": len(y_test),
            "cv_mae_mean": float(best_fold.radius_covered_mae.mean()),
            "cv_mae_std": float(best_fold.radius_covered_mae.std(ddof=0)),
            **_score(y_test, radius_test),
            "params": {
                "estimator": "haversine radius mean",
                "radius_km": float(best.radius_km),
                "min_neighbors": int(best.min_neighbors),
                "comparability": str(best.comparability),
                "distance": "haversine great-circle kilometers",
                "neighbor_aggregation": "unweighted mean of qualifying training prices",
            },
            "notes": "Full test and every CV validation fold are covered; score is full-row, on original dataset price units.",
        }
        radius_predictions = _prediction_frame(meta_test, X_test, y_test, radius_test)
        radius_cv = best_fold[CV_COLUMNS].copy()
        radius_cv["model_key"] = "radius"

    _write_outputs(
        output_dir,
        hybrid_metrics,
        hybrid_frame,
        hybrid_cv,
        fold_table,
        coverage_summary,
        radius_covered_frame,
        pd.DataFrame([radius_covered_summary]),
        neighbor_examples,
        radius_metrics,
        radius_predictions,
        radius_cv,
    )
    plot_neighbor_coverage(
        candidate_table,
        best,
        test_coverage,
        output_dir / "figures" / "neighbor_coverage.png",
    )
    _write_findings(
        output_dir,
        candidate_table,
        best,
        hybrid_metrics,
        radius_covered_summary,
        radius_metrics,
        test_coverage,
    )
    LOGGER.info(
        "Radius/hybrid complete: radius=%.1fkm min_n=%d rule=%s cv_hybrid_mae=%.4f test_hybrid_mae=%.4f "
        "radius_coverage=%d/%d (%.1f%%)",
        best.radius_km,
        int(best.min_neighbors),
        best.comparability,
        hybrid_metrics["cv_mae_mean"],
        hybrid_metrics["test_mae"],
        n_covered,
        len(y_test),
        100 * test_coverage,
    )
    return {"hybrid": hybrid_metrics, "radius_covered_only": radius_covered_summary}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_pipeline()
    except Exception as exc:
        LOGGER.error("Radius/hybrid experiment failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
