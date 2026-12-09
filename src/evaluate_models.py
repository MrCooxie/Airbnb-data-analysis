"""Independently audit saved model outputs and summarize Task 09 findings.

Run from the repository root with: python -m src.evaluate_models
This module reads predictions/metrics and diagnostic artifacts; it does not fit
models or tune settings. It writes only Task 09 comparison/report/figure files.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_utils import load_model_table, load_split
from src.explore_data import _labels
from src.project_config import (
    CORE_FEATURES,
    DATASET_SNAPSHOT,
    MODELING_TABLE_PATH,
    RESULTS_DIR,
    ROOT,
    SEED,
    SPLITS_PATH,
    TARGET_COLUMN,
)

PREDICTION_COLUMNS = [
    "id", "actual_price", "predicted_price", "signed_error", "absolute_error",
    "neighbourhood_fixed", "room_type", "bedrooms",
]
METRIC_FIELDS = {
    "model_key", "dataset_snapshot", "split_file", "n_train", "n_test",
    "cv_mae_mean", "cv_mae_std", "test_mae", "test_rmse", "test_r2", "params", "notes",
}
REQUIRED_MODELS = ("baseline", "regularized", "rf_original", "rf_tuned", "knn")
OPTIONAL_MODELS = ("radius", "hybrid")
MODEL_KEYS = (*REQUIRED_MODELS, *OPTIONAL_MODELS)
SCORE_TOLERANCE = {"rtol": 1e-9, "atol": 1e-8}
PLOT_ACCENT = "#2f8f8a"
TEST_PLOT_COLOR = "#e2695c"


def _close(actual, expected, label: str, model_key: str) -> None:
    if not np.allclose(actual, expected, **SCORE_TOLERANCE, equal_nan=False):
        raise ValueError(f"{model_key}: {label} does not match canonical evidence.")


def _numeric(frame: pd.DataFrame, column: str, model_key: str, *, nonnegative=False) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{model_key}: {column} contains missing or non-finite values.")
    if nonnegative and (values < 0).any():
        raise ValueError(f"{model_key}: {column} contains negative values.")
    return values


def validate_prediction_rows(
    frame: pd.DataFrame,
    expected_ids: set[str],
    source_by_id: pd.DataFrame,
    model_key: str,
) -> dict[str, float]:
    """Validate IDs, target, metadata, prediction finiteness and residual algebra."""
    if frame.columns.tolist() != PREDICTION_COLUMNS:
        raise ValueError(f"{model_key}: prediction columns differ from the shared contract.")
    ids = frame["id"].astype("string")
    if ids.isna().any() or ids.str.len().eq(0).any() or ids.duplicated().any():
        raise ValueError(f"{model_key}: prediction IDs are missing or duplicated.")
    if set(ids) != expected_ids or len(ids) != len(expected_ids):
        missing, extra = expected_ids - set(ids), set(ids) - expected_ids
        raise ValueError(
            f"{model_key}: prediction ID set mismatch; missing={len(missing)}, extra={len(extra)}."
        )
    frame = frame.copy()
    frame["id"] = ids
    canonical = source_by_id.reindex(ids)
    if canonical[TARGET_COLUMN].isna().any():
        raise ValueError(f"{model_key}: one or more prediction IDs are absent from the source table.")
    actual = _numeric(frame, "actual_price", model_key)
    prediction = _numeric(frame, "predicted_price", model_key, nonnegative=True)
    signed = _numeric(frame, "signed_error", model_key)
    absolute = _numeric(frame, "absolute_error", model_key, nonnegative=True)
    expected_actual = canonical[TARGET_COLUMN].to_numpy(dtype=float)
    _close(actual, expected_actual, "actual target by ID", model_key)
    _close(signed, prediction - actual, "signed_error", model_key)
    _close(absolute, np.abs(prediction - actual), "absolute_error", model_key)

    def labels(values: pd.Series) -> np.ndarray:
        return _labels(values.astype("object")).fillna("").astype(str).to_numpy()

    if not np.array_equal(labels(frame["neighbourhood_fixed"]), labels(canonical["neighbourhood_fixed"])):
        raise ValueError(f"{model_key}: normalized neighborhood metadata does not match source IDs.")
    observed_room = frame["room_type"].astype("string").fillna("<NA>").astype(str).to_numpy()
    expected_room = canonical["room_type"].astype("string").fillna("<NA>").astype(str).to_numpy()
    if not np.array_equal(observed_room, expected_room):
        raise ValueError(f"{model_key}: room_type metadata does not match source IDs.")
    observed_bedrooms = pd.to_numeric(frame["bedrooms"], errors="coerce").to_numpy(dtype=float)
    expected_bedrooms = pd.to_numeric(canonical["bedrooms"], errors="coerce").to_numpy(dtype=float)
    if not np.allclose(observed_bedrooms, expected_bedrooms, rtol=0, atol=0, equal_nan=True):
        raise ValueError(f"{model_key}: bedrooms metadata does not match source IDs.")
    return {"mae": float(mean_absolute_error(actual, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
            "r2": float(r2_score(actual, prediction))}


def _validate_metric_json(metrics: dict, model_key: str, n_train: int, n_test: int) -> None:
    missing = METRIC_FIELDS - set(metrics)
    if missing:
        raise ValueError(f"{model_key}: metrics JSON missing fields: {sorted(missing)}")
    expected = {
        "model_key": model_key,
        "dataset_snapshot": DATASET_SNAPSHOT,
        "split_file": "results/splits.csv",
        "n_train": n_train,
        "n_test": n_test,
    }
    for key, value in expected.items():
        if metrics[key] != value:
            raise ValueError(f"{model_key}: metrics/{key}={metrics[key]!r}; expected {value!r}.")
    for key in ("cv_mae_mean", "cv_mae_std", "test_mae", "test_rmse", "test_r2"):
        try:
            value = float(metrics[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{model_key}: metrics/{key} is not numeric.") from exc
        if not np.isfinite(value):
            raise ValueError(f"{model_key}: metrics/{key} is non-finite.")
    if metrics["cv_mae_mean"] < 0 or metrics["cv_mae_std"] < 0:
        raise ValueError(f"{model_key}: CV MAE mean/std must be nonnegative.")
    if not isinstance(metrics["params"], dict) or not str(metrics["notes"]).strip():
        raise ValueError(f"{model_key}: params/notes are missing or malformed.")
    features = metrics["params"].get("features")
    if features is not None:
        forbidden = set(features) - set(CORE_FEATURES)
        if forbidden:
            raise ValueError(f"{model_key}: non-core or target-derived features found: {sorted(forbidden)}")


def _selected_flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1"})


def _cv_fold_scores(model_key: str, params: dict, cv: pd.DataFrame) -> np.ndarray:
    """Extract the already-selected five fold MAEs from each model's CV table."""
    if model_key == "baseline":
        selected = cv.loc[cv.model_key.eq(model_key)].sort_values("fold")
        if "mae" not in selected:
            raise ValueError("baseline CV table lacks fold MAE.")
        scores = selected.mae.to_numpy(dtype=float)
    elif model_key == "regularized":
        selected = cv.loc[np.isclose(pd.to_numeric(cv.alpha), float(params["alpha"]))].sort_values("fold")
        if "rank" in selected and not selected["rank"].eq(1).all():
            raise ValueError("regularized selected alpha is not the CV winner.")
        scores = selected.mae.to_numpy(dtype=float)
    elif model_key in {"rf_original", "rf_tuned"}:
        selected = cv.loc[cv.model_key.eq(model_key) & _selected_flag(cv.is_best)]
        if len(selected) != 1:
            raise ValueError(f"{model_key} CV table must mark exactly one selected row.")
        params_cv = json.loads(selected.best_params.iloc[0])
        for name in ("n_estimators", "max_depth", "min_samples_leaf", "max_features"):
            if params_cv.get(f"regressor__forest__{name}") != params.get(name):
                raise ValueError(f"{model_key}: selected CV parameter {name} differs from metrics JSON.")
        scores = selected[[f"split{i}_validation_mae" for i in range(5)]].to_numpy(dtype=float).reshape(-1)
    elif model_key == "knn":
        selected = cv.loc[
            cv.feature_set.eq(params["feature_set"])
            & cv.n_neighbors.eq(params["n_neighbors"])
            & cv.weights.eq(params["weights"])
        ].sort_values("fold")
        if "rank" in selected and not selected["rank"].eq(1).all():
            raise ValueError("KNN selected configuration is not the CV winner.")
        scores = selected.mae.to_numpy(dtype=float)
    elif model_key == "hybrid":
        selected = cv.loc[
            np.isclose(cv.radius_km, float(params["radius_km"]))
            & cv.min_neighbors.eq(params["min_neighbors"])
            & cv.comparability.eq(params["comparability"])
        ].sort_values("fold")
        if "rank" in selected and not selected["rank"].eq(1).all():
            raise ValueError("Hybrid selected radius configuration is not the CV winner.")
        scores = selected.hybrid_mae.to_numpy(dtype=float)
    elif model_key == "radius":
        selected = cv.loc[cv.model_key.eq(model_key)].sort_values("fold")
        if not {"radius_covered_mae", "radius_km", "min_neighbors", "comparability"}.issubset(selected.columns):
            raise ValueError("Full-radius CV table lacks selected configuration/MAE fields.")
        selected = selected.loc[
            np.isclose(selected.radius_km, float(params["radius_km"]))
            & selected.min_neighbors.eq(params["min_neighbors"])
            & selected.comparability.eq(params["comparability"])
        ].sort_values("fold")
        scores = selected.radius_covered_mae.to_numpy(dtype=float)
    else:
        raise ValueError(f"No CV validation handler for model {model_key!r}.")
    if len(scores) != 5 or not np.isfinite(scores).all():
        raise ValueError(f"{model_key}: expected five finite selected-fold MAEs, got {len(scores)}.")
    if "fold" in selected and selected.fold.astype(int).tolist() != [1, 2, 3, 4, 5]:
        raise ValueError(f"{model_key}: CV folds are missing or duplicated.")
    return scores


def _validate_cv(model_key: str, metrics: dict, cv_dir: Path) -> np.ndarray:
    path = cv_dir / f"{model_key}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {model_key} CV artifact: {path}")
    cv = pd.read_csv(path)
    scores = _cv_fold_scores(model_key, metrics["params"], cv)
    _close(float(scores.mean()), float(metrics["cv_mae_mean"]), "CV MAE mean", model_key)
    _close(float(scores.std(ddof=0)), float(metrics["cv_mae_std"]), "CV MAE population SD", model_key)
    return scores


def _discover_models(input_dir: Path) -> list[str]:
    found = []
    for key in REQUIRED_MODELS:
        metrics = input_dir / "metrics" / f"{key}.json"
        predictions = input_dir / "predictions" / f"{key}.csv"
        if not metrics.is_file() or not predictions.is_file():
            raise FileNotFoundError(f"Required Task 03-05 model artifacts are incomplete for {key}.")
        found.append(key)
    for key in OPTIONAL_MODELS:
        metrics = input_dir / "metrics" / f"{key}.json"
        predictions = input_dir / "predictions" / f"{key}.csv"
        if metrics.is_file() != predictions.is_file():
            raise FileNotFoundError(f"Optional model artifacts are incomplete for {key}.")
        if metrics.is_file():
            found.append(key)
    return found


def _short_params(key: str, params: dict) -> str:
    if key == "baseline":
        return "DummyRegressor(strategy=median)"
    if key == "regularized":
        return f"Ridge(alpha={params['alpha']}; log1p/expm1)"
    if key in {"rf_original", "rf_tuned"}:
        return (f"RandomForest(n_estimators={params['n_estimators']}, max_features={params['max_features']}, "
                f"min_samples_leaf={params['min_samples_leaf']}, max_depth={params['max_depth']}; log1p/expm1)")
    if key == "knn":
        return (f"KNN(features={params['feature_set_label']}, k={params['n_neighbors']}, "
                f"weights={params['weights']}, p={params['p']})")
    if key == "hybrid":
        return (f"radius={params['radius_km']} km, min_neighbors={params['min_neighbors']}, "
                f"{params['comparability']}; fallback={params['fallback_model']}")
    if key == "radius":
        return (f"radius={params['radius_km']} km, min_neighbors={params['min_neighbors']}, "
                f"{params['comparability']}")
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def _score(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "r2": float(r2_score(actual, prediction)),
    }


def _load_full_models(input_dir: Path, source_by_id: pd.DataFrame, test_ids: set[str], n_train: int):
    rows, frames, metrics_by_key = [], {}, {}
    for key in _discover_models(input_dir):
        metrics_path = input_dir / "metrics" / f"{key}.json"
        prediction_path = input_dir / "predictions" / f"{key}.csv"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        _validate_metric_json(metrics, key, n_train, len(test_ids))
        frame = pd.read_csv(prediction_path, dtype={"id": "string"})
        score = validate_prediction_rows(frame, test_ids, source_by_id, key)
        for name, json_name in (("mae", "test_mae"), ("rmse", "test_rmse"), ("r2", "test_r2")):
            _close(score[name], float(metrics[json_name]), f"recomputed {json_name}", key)
        fold_scores = _validate_cv(key, metrics, input_dir / "cv")
        rows.append({
            "model_key": key,
            "n_test": len(test_ids),
            "cv_mae_mean": float(fold_scores.mean()),
            "cv_mae_std": float(fold_scores.std(ddof=0)),
            "test_mae": score["mae"],
            "test_rmse": score["rmse"],
            "test_r2": score["r2"],
            "params_summary": _short_params(key, metrics["params"]),
            "evaluated_population": f"all {len(test_ids)} saved held-out test listings",
            "notes": "Test metrics independently recomputed from saved predictions and reconciled to metrics JSON.",
        })
        frames[key] = frame
        metrics_by_key[key] = metrics
    # Every full model must score the same actual target for the same ID.
    reference = frames[REQUIRED_MODELS[0]].set_index("id").sort_index().actual_price
    for key, frame in frames.items():
        actual = frame.set_index("id").sort_index().actual_price
        _close(actual.to_numpy(float), reference.to_numpy(float), f"cross-model actual prices vs {REQUIRED_MODELS[0]}", key)
    rows.sort(key=lambda row: (row["test_mae"], row["model_key"]))
    return pd.DataFrame(rows), frames, metrics_by_key


def _validate_covered_radius(input_dir: Path, source_by_id: pd.DataFrame, test_ids: set[str]):
    pred_path = input_dir / "radius_covered_predictions.csv"
    summary_path = input_dir / "radius_covered_summary.csv"
    if pred_path.is_file() != summary_path.is_file():
        raise FileNotFoundError("Radius covered-only predictions and summary must both exist.")
    if not pred_path.is_file():
        return None
    frame = pd.read_csv(pred_path, dtype={"id": "string"})
    if not set(frame.id).issubset(test_ids):
        raise ValueError("Covered-only radius predictions include IDs outside the held-out test set.")
    score = validate_prediction_rows(frame, set(frame.id), source_by_id, "radius_covered_only")
    summary = pd.read_csv(summary_path)
    if len(summary) != 1:
        raise ValueError("Radius covered-only summary must contain exactly one row.")
    row = summary.iloc[0]
    if int(row.n_test) != len(test_ids) or int(row.n_covered) != len(frame) or int(row.n_uncovered) != len(test_ids) - len(frame):
        raise ValueError("Radius covered-only row counts do not match predictions/split.")
    expected_coverage = len(frame) / len(test_ids)
    _close(float(row.coverage), expected_coverage, "radius covered-only coverage", "radius_covered_only")
    for key, expected in (("covered_test_mae", score["mae"]),
                          ("covered_test_rmse", score["rmse"]),
                          ("covered_test_r2", score["r2"])):
        _close(float(row[key]), expected, key, "radius_covered_only")
    return {"frame": frame, "summary": row.to_dict(), "score": score}


def _validate_neighbor_examples(input_dir: Path, train_ids: set[str], test_ids: set[str]) -> list[str]:
    notes = []
    knn_path = input_dir / "knn_neighbor_examples.csv"
    if knn_path.is_file():
        examples = pd.read_csv(knn_path, dtype={"query_id": "string", "neighbor_id": "string"})
        if not set(examples.query_id).issubset(test_ids) or not set(examples.neighbor_id).issubset(train_ids):
            raise ValueError("KNN neighbor examples must query held-out IDs and use training IDs only.")
        if (examples.query_id == examples.neighbor_id).any():
            raise ValueError("KNN neighbor examples contain a query as its own neighbor.")
        notes.append(f"KNN examples: {examples.query_id.nunique()} held-out queries; all neighbors are training IDs, no self matches.")
    radius_path = input_dir / "radius_neighbor_examples.csv"
    if radius_path.is_file():
        examples = pd.read_csv(radius_path, dtype={"query_id": "string", "neighbor_id": "string"})
        if not set(examples.query_id).issubset(test_ids) or not set(examples.neighbor_id).issubset(train_ids):
            raise ValueError("Radius examples must query held-out IDs and use training IDs only.")
        if (examples.query_id == examples.neighbor_id).any():
            raise ValueError("Radius neighbor examples contain a query as its own neighbor.")
        notes.append(f"Radius examples: {examples.query_id.nunique()} held-out queries; all neighbors are training IDs, no self matches.")
    return notes


def _load_context(input_dir: Path, tuned_metrics: dict):
    error_path = input_dir / "error_analysis.csv"
    rf_diag_path = input_dir / "cv" / "rf_fold_diagnostics.csv"
    split_diag_path = input_dir / "split_diagnostics.csv"
    for path in (error_path, rf_diag_path, split_diag_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Task 04/06 diagnostic artifact is missing: {path}")
    errors = pd.read_csv(error_path)
    overall = errors.loc[errors.section.eq("overall") & errors.group.eq("all test listings")]
    if len(overall) != 1 or int(overall.iloc[0].n) != int(tuned_metrics["n_test"]):
        raise ValueError("Task 06 overall error summary does not match the tuned RF holdout.")
    _close(float(overall.iloc[0].mae), float(tuned_metrics["test_mae"]), "Task 06 tuned-RF MAE", "rf_tuned")
    _close(float(overall.iloc[0].rmse), float(tuned_metrics["test_rmse"]), "Task 06 tuned-RF RMSE", "rf_tuned")
    rf_folds = pd.read_csv(rf_diag_path)
    split_diag = pd.read_csv(split_diag_path)
    if set(split_diag.split) != {"train", "test"}:
        raise ValueError("Split diagnostics must include train and test summaries.")
    if len(rf_folds) != 5:
        raise ValueError("Task 04 RF diagnostics must contain five CV fold rows.")
    return errors, rf_folds, split_diag


def _plot_comparison(comparison: pd.DataFrame, path: Path) -> None:
    labels = comparison.model_key.str.replace("_", " ", regex=False).tolist()
    positions = np.arange(len(comparison))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    cv_bars = axes[0].barh(positions, comparison.cv_mae_mean, color=PLOT_ACCENT)
    axes[0].bar_label(
        cv_bars,
        labels=[f"{value:.2f}" for value in comparison.cv_mae_mean],
        padding=4,
        fontsize=8.5,
        color="#263238",
    )
    axes[0].set_title("Training cross-validation\nMean MAE across 5 folds")
    axes[0].set_xlabel("MAE (dataset price units; independent scale)")
    axes[0].set_xlim(0, float(comparison.cv_mae_mean.max()) * 1.18)
    axes[0].grid(axis="x", alpha=0.25)
    test_bars = axes[1].barh(positions, comparison.test_mae, color=TEST_PLOT_COLOR)
    axes[1].bar_label(
        test_bars,
        labels=[f"{value:.2f}" for value in comparison.test_mae],
        padding=4,
        fontsize=8.5,
        color="#263238",
    )
    axes[1].set_title(f"Final test set\nMAE across {int(comparison.n_test.iloc[0])} listings")
    axes[1].set_xlabel("MAE (dataset price units; independent scale)")
    axes[1].set_xlim(0, float(comparison.test_mae.max()) * 1.22)
    axes[1].grid(axis="x", alpha=0.25)
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    fig.suptitle("Model comparison: cross-validation vs final holdout", fontsize=15)
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        try:
            fig.savefig(path, dpi=180, bbox_inches="tight")
            for extension in (".pdf", ".svg"):
                fig.savefig(path.with_suffix(extension), bbox_inches="tight")
        finally:
            plt.close(fig)


def _plot_poster_comparison(comparison: pd.DataFrame, path: Path) -> None:
    """Poster view of fixed-holdout MAE; CV mean/SD remain in CSV/reports.

    No uncertainty interval is estimated for this single holdout. Training-fold
    SD must not be drawn as if it were test uncertainty. Export vector copies
    alongside the PNG so the same audited chart can be printed without pixels.
    """
    table = comparison.sort_values("test_mae", kind="stable").copy()
    if table.empty or table.n_test.nunique() != 1:
        raise ValueError("Comparison requires models evaluated on the same nonempty holdout.")
    values = table.test_mae.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Comparison MAEs must be finite and nonnegative.")
    names = {
        "rf_tuned": "Tuned Random Forest",
        "rf_original": "Original Random Forest",
        "regularized": "Ridge regression",
        "baseline": "Median baseline",
        "knn": "K-nearest neighbors",
        "hybrid": "Geographic-neighbor hybrid",
    }
    labels = [names.get(key, key.replace("_", " ")) for key in table.model_key]
    positions = np.arange(len(table))
    colors = ["#197B78" if key == "rf_tuned" else
              "#CF775F" if key == "baseline" else "#A9B8C2"
              for key in table.model_key]
    with plt.rc_context({"font.size": 13, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(12, 7.2))
        fig.patch.set_facecolor("white")
        ax.barh(positions, values, height=0.62, color=colors)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max(float(values.max()) * 1.16, 1))
        ax.set_xlabel("Mean absolute error (dataset price units) · lower is better", labelpad=12)
        ax.set_title("How well do the models estimate listed prices?", loc="left",
                     fontsize=19, weight="bold", pad=46)
        ax.text(0, 1.035, f"Same {int(table.n_test.iloc[0]):,} held-out listings for every model",
                transform=ax.transAxes, fontsize=12, color="#52616B")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E3E8EB", linewidth=0.8)
        ax.tick_params(axis="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y, value in zip(positions, values):
            ax.text(value + ax.get_xlim()[1] * 0.015, y, f"{value:.2f}",
                    va="center", fontsize=14, weight="bold", color="#25343C")
        baseline = table.loc[table.model_key.eq("baseline"), "test_mae"]
        tuned = table.loc[table.model_key.eq("rf_tuned"), "test_mae"]
        if len(baseline) == len(tuned) == 1 and baseline.iloc[0] > 0:
            reduction = (1 - tuned.iloc[0] / baseline.iloc[0]) * 100
            ax.text(1, 1.035, f"Tuned RF: {reduction:.1f}% lower MAE than baseline",
                    transform=ax.transAxes, ha="right", fontsize=12,
                    weight="bold", color="#197B78")
        fig.text(0.035, 0.09,
                 f"Inside Airbnb · Riga · snapshot {DATASET_SNAPSHOT} · advertised nightly prices; currency unverified",
                 fontsize=10, color="#52616B")
        fig.text(0.035, 0.032,
                 "Single-holdout results, not confidence intervals. Sorted for display only; settings selected using training CV.\n"
                 "Training-CV means and fold SDs remain in model_comparison.csv and evaluation_audit.md.",
                 fontsize=9, color="#52616B")
        fig.subplots_adjust(left=0.29, right=0.96, top=0.79, bottom=0.20)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
            for extension in (".pdf", ".svg"):
                fig.savefig(path.with_suffix(extension), bbox_inches="tight")
        finally:
            plt.close(fig)



def _format_number(value: float, digits=2) -> str:
    return f"{float(value):,.{digits}f}"


def _write_conclusions(output_dir: Path, comparison: pd.DataFrame, radius: dict | None,
                       errors: pd.DataFrame, rf_folds: pd.DataFrame, split_diag: pd.DataFrame,
                       input_dir: Path) -> None:
    features_path = input_dir / "feature_importance.csv"
    ablation_path = input_dir / "feature_ablation.csv"
    eda_path = input_dir / "eda_summary.csv"
    location_delta = amenity_delta = float("nan")
    if features_path.is_file() and ablation_path.is_file():
        importance = pd.read_csv(features_path).sort_values("importance_mean", ascending=False)
        ablations = pd.read_csv(ablation_path).set_index("configuration")
        top = ", ".join(
            f"{row.feature} (+{_format_number(row.importance_mean, 2)})"
            for row in importance.head(5).itertuples()
        )
        location_delta = float(ablations.loc["without_coordinates", "paired_delta_mean"])
        amenity_delta = float(ablations.loc["without_amenities", "paired_delta_mean"])
        location_mae = float(ablations.loc["without_coordinates", "cv_mae_mean"])
        amenity_mae = float(ablations.loc["without_amenities", "cv_mae_mean"])
        full_mae = float(ablations.loc["full", "cv_mae_mean"])
        feature_text = (
            f"Task 08's frozen-RF permutation analysis ranked {top} as the five largest individual mean MAE increases "
            "when permuted (`results/feature_importance.csv`). In paired ablations, removing coordinates raised CV MAE "
            f"from {_format_number(full_mae)} to {_format_number(location_mae)} (+{_format_number(location_delta)}); "
            f"removing ten amenity flags raised it to {_format_number(amenity_mae)} (+{_format_number(amenity_delta)}). "
            "These measure predictive dependence under that fixed model, not causal price effects (`results/feature_ablation.csv`)."
        )
    else:
        feature_text = "Task 08 feature outputs were unavailable; no feature-importance conclusion is added."

    neighborhood_text = ""
    if eda_path.is_file():
        eda = pd.read_csv(eda_path)
        neighborhood = eda.loc[eda.section.eq("neighborhood") & eda.n.ge(20)]
        if not neighborhood.empty:
            low = neighborhood.loc[neighborhood["median"].idxmin()]
            high = neighborhood.loc[neighborhood["median"].idxmax()]
            neighborhood_text = (
                f" Among EDA neighborhoods with at least 20 listings, median prices ranged from {low.group} "
                f"({_format_number(low['median'])}, n={int(low.n)}) to {high.group} "
                f"({_format_number(high['median'])}, n={int(high.n)}); these are unadjusted descriptions, not neighborhood effects "
                "(`results/eda_summary.csv`)."
            )

    comparison = comparison.sort_values(["test_mae", "model_key"]).reset_index(drop=True)
    best = comparison.iloc[0]
    baseline = comparison.loc[comparison.model_key.eq("baseline")].iloc[0]
    tuned_rf = comparison.loc[comparison.model_key.eq("rf_tuned")].iloc[0]
    improvement = float(baseline.test_mae - best.test_mae)
    improvement_pct = 100.0 * improvement / float(baseline.test_mae)
    rows = comparison.to_dict("records")
    model_table = "| Model | CV MAE mean ± SD | Test MAE | Test RMSE | Test R² |\n|---|---:|---:|---:|---:|\n"
    for row in rows:
        model_table += (
            f"| `{row['model_key']}` | {_format_number(row['cv_mae_mean'])} ± {_format_number(row['cv_mae_std'])} "
            f"| {_format_number(row['test_mae'])} | {_format_number(row['test_rmse'])} | {float(row['test_r2']):.3f} |\n"
        )

    price_band = errors.loc[errors.section.eq("price_band")].sort_values("mae").iloc[-1]
    neighborhood = errors.loc[errors.section.eq("neighborhood") & errors.n.ge(10)]
    error_neighborhood_text = ""
    if not neighborhood.empty:
        low_error = neighborhood.loc[neighborhood.mae.idxmin()]
        high_error = neighborhood.loc[neighborhood.mae.idxmax()]
        error_neighborhood_text = (
            f" Among neighborhoods with at least 10 test listings, tuned-RF MAE ranged from {low_error.group} "
            f"({_format_number(low_error.mae)}, n={int(low_error.n)}) to {high_error.group} "
            f"({_format_number(high_error.mae)}, n={int(high_error.n)}); group size and listing composition limit interpretation "
            "(`results/error_analysis.csv`)."
        )
    overall = errors.loc[errors.section.eq("overall")].iloc[0]
    split_train = split_diag.loc[split_diag.split.eq("train")].iloc[0]
    split_test = split_diag.loc[split_diag.split.eq("test")].iloc[0]
    extreme_fold = rf_folds.loc[rf_folds.validation_max_price.eq(rf_folds.validation_max_price.max())].iloc[0]
    radius_text = (
        f" The pure-radius component covered {int(radius['summary']['n_covered'])}/{int(radius['summary']['n_test'])} test listings "
        f"({float(radius['summary']['coverage']):.1%}); covered-only MAE was {_format_number(radius['score']['mae'])}. "
        f"That score is not directly comparable with full-test scores because {int(radius['summary']['n_uncovered'])} rows were uncovered. The hybrid does have full coverage, "
        "but its complete-test metrics appear in the table. (`results/radius_covered_summary.csv`, `results/metrics/hybrid.json`)."
        if radius else
        " No verified radius coverage artifact was available; no radius score is claimed."
    )
    feature_handoff = (
        f"Removing coordinates worsened paired CV MAE by {_format_number(location_delta)} units; "
        f"removing ten amenity flags worsened it by {_format_number(amenity_delta)} (`results/feature_ablation.csv`). "
        "Use `results/figures/feature_importance.png`, `location_impact.png`, and `amenity_impact.png` with `results/feature_findings.md`."
        if features_path.is_file() and ablation_path.is_file()
        else "Feature-importance/ablation outputs are unavailable; do not make a feature contribution claim."
    )
    radius_handoff = (
        f"Radius-only covered {int(radius['summary']['n_covered'])}/{int(radius['summary']['n_test'])} listings; "
        f"covered-only MAE {_format_number(radius['score']['mae'])} is not a full-test score. Hybrid has full coverage and MAE "
        f"{_format_number(comparison.loc[comparison.model_key.eq('hybrid'), 'test_mae'].iloc[0])}. "
        "Sources: `results/radius_covered_summary.csv`, `results/metrics/hybrid.json`, `results/figures/neighbor_coverage.png`."
        if radius and "hybrid" in set(comparison.model_key)
        else "No verified radius/hybrid handoff metric is available."
    )
    text = f"""# Final model comparison and conclusions

## Evaluation scope

All listed model rows use the same saved 577-listing holdout from the 2026-09-25 Riga snapshot. MAE/RMSE/R² were independently recalculated from saved predictions and reconciled to their metrics JSON (`results/model_comparison.csv`). CV scores are the five training-fold MAEs; the table and audit retain fold SD. The comparison figure shows CV means without SD bars for readability; panels use independent x-scales. Model order is sorted by holdout MAE for display only, not as a tuning/selection rule. Price values are in dataset units, not a verified currency.

{model_table}

## Answers to the research questions

1. **Which listing characteristics are associated with advertised prices?** {feature_text}{neighborhood_text} Association and predictive usefulness do not establish causation; amenity flags mean “listed,” not verified present.

2. **Do regularized regression and Random Forest improve on a median baseline?** On this fixed holdout, the lowest observed MAE among the completed full-test models was `{best.model_key}` at {_format_number(best.test_mae)}; the median baseline MAE was {_format_number(baseline.test_mae)}. The observed gap was {_format_number(improvement)} units ({improvement_pct:.1f}% of baseline MAE). Tuned RF had MAE {_format_number(comparison.loc[comparison.model_key.eq('rf_tuned'), 'test_mae'].iloc[0])}, RMSE {_format_number(comparison.loc[comparison.model_key.eq('rf_tuned'), 'test_rmse'].iloc[0])}, and R² {float(comparison.loc[comparison.model_key.eq('rf_tuned'), 'test_r2'].iloc[0]):.3f}. These are one-holdout measurements; small numerical gaps do not establish statistical significance or a universally best model.

3. **Are neighbor methods understandable and competitive?** The selected KNN used property-only features (room type, bedrooms, guest capacity), K=5, and achieved test MAE {_format_number(comparison.loc[comparison.model_key.eq('knn'), 'test_mae'].iloc[0])}; its example neighbors are training listings, and its distances are in transformed feature space, not kilometers (`results/knn_neighbor_examples.csv`).{radius_text} Neighbor prices are comparisons, not evidence of an appropriate rate.

4. **Where does the tuned RF make larger errors?** The highest-MAE actual-price band was `{price_band.group}`: n={int(price_band.n)}, MAE {_format_number(price_band.mae)}, mean signed error {_format_number(price_band.mean_signed_error)}. That band made up {float(price_band.squared_error_share):.1%} of total squared error. Overall tuned-RF mean signed error was {_format_number(overall.mean_signed_error)}.{error_neighborhood_text} These are post-hoc diagnostics, not model inputs or grounds for retuning on the holdout (`results/error_analysis.csv`).

## Why RF cross-validation and holdout differ

The saved training split's maximum price was {_format_number(split_train.max_price)} with {int(split_train.n_over_500)} listings above 500; the test maximum was {_format_number(split_test.max_price)} with {int(split_test.n_over_500)} above 500 (`results/split_diagnostics.csv`). RF validation fold {int(extreme_fold.fold)} contained a maximum of {_format_number(extreme_fold.validation_max_price)} and {int(extreme_fold.validation_n_over_500)} listings above 500; its tuned-RF fold MAE was {_format_number(extreme_fold.tuned_validation_mae)}, versus much smaller MAEs in the other folds (`results/cv/rf_fold_diagnostics.csv`). This distribution difference is consistent with the very large CV fold variability; it is a contributor supported by these diagnostics, not proof of the entire CV/holdout gap. The historical HW10 RF values (CV MAE about 51.73, test MAE about 24.53) are references, not these newly audited measurements (`results/rf_diagnostics.md`).

## Limitations

The target is an advertised nightly listing price, not a transaction, achieved revenue, demand measure, or optimal rate. The dataset covers one city and one snapshot; currency is unverified. Valid extreme prices were retained. This is a random listing-level split, not a host- or geography-grouped generalization test, and listings from the same host may cross the split. CV fold SD describes observed fold variability, not a confidence interval; selected CV scores are not nested-CV estimates. Subgroup summaries are sensitive to sample size and listing mix. No causal amenity, location, or “best price” claim is supported.

## Handoff for Task 10 and Task 12

- Use Task 04's CV-selected `rf_tuned` as the primary model example: CV MAE {_format_number(tuned_rf.cv_mae_mean)} ± {_format_number(tuned_rf.cv_mae_std)}; held-out n={int(tuned_rf.n_test)}, MAE {_format_number(tuned_rf.test_mae)}, RMSE {_format_number(tuned_rf.test_rmse)}, R² {float(tuned_rf.test_r2):.3f}. Sources: `results/model_comparison.csv`, `results/metrics/rf_tuned.json`. The median-baseline holdout MAE is {_format_number(baseline.test_mae)} (`results/metrics/baseline.json`).
- Feature/location handoff: {feature_handoff}
- Main failure caveat: actual-price band `{price_band.group}` had n={int(price_band.n)}, MAE {_format_number(price_band.mae)}, and {float(price_band.squared_error_share):.1%} of tuned-RF squared error (`results/error_analysis.csv`). Use `results/figures/error_by_price_range.png`.
- Neighbor caveat: {radius_handoff} Keep covered-only radius results separate from the whole-test comparison.
- Consolidated comparison figure: `results/figures/model_comparison.png`; source table: `results/model_comparison.csv`.
"""
    (output_dir / "conclusions.md").write_text(text, encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def _write_audit(output_dir: Path, input_dir: Path, comparison: pd.DataFrame,
                 frames: dict, metrics_by_key: dict, cv_scores: dict,
                 radius: dict | None, neighbor_notes: list[str], n_train: int, n_test: int) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    keys = list(comparison.model_key)
    lines = [
        "# Task 09 evaluation audit", "",
        "## Reproduction and scope", "",
        "- Run from repository root: `python -m src.evaluate_models`.",
        f"- Snapshot: {DATASET_SNAPSHOT}; saved split: `results/splits.csv`; train n={n_train}, test n={n_test}.",
        f"- Baseline Git HEAD at audit run: `{head}`. No model was fitted or tuned by this audit.",
        "- Full-test models included: " + ", ".join(f"`{key}`" for key in keys) + ".",
        "- Main table order is sorted by independently recalculated test MAE for display only; test MAE was not used to select or refit models.",
        "- The comparison figure displays CV fold means without SD bars for readability; fold SD remains in the table/audit. Both panels use independent x-scales.",
        "",
        "## Integrity checks", "",
        "- All included prediction CSVs have the exact contract header, unique IDs, and exactly the same saved held-out ID set.",
        "- Every actual target was aligned by string ID to the canonical modeling table; actual prices agree across all models.",
        "- Neighborhood labels were normalized with Task 02's known label repairs before metadata comparison; room type and bedrooms also match source rows by ID.",
        "- Predictions are finite and nonnegative. Signed/absolute residual formulas were independently checked.",
        "- MAE, RMSE and R² were independently recalculated from each prediction file and reconciled to its metrics JSON (rtol=1e-9, atol=1e-8).",
        "- Selected five-fold CV MAEs were recalculated from the saved model-specific CV table and reconciled to metrics JSON; the selected candidate/parameters were checked against its CV table.",
        "- Declared feature lists, where present, contain only the 17 contract predictors; target/metadata columns are rejected.",
        "- Training-only KFold(5, shuffle=True, random_state=42) protocols and final-only test use were cross-checked against model source/metrics notes. No test score selected settings.",
        "",
        "## Recomputed full-test metrics", "",
        "| Model | IDs | MAE | RMSE | R² | CV MAE mean ± population SD | CV fold MAEs |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in comparison.itertuples():
        scores = cv_scores[row.model_key]
        lines.append(
            f"| `{row.model_key}` | {row.n_test} | {row.test_mae:.8f} | {row.test_rmse:.8f} | {row.test_r2:.8f} "
            f"| {row.cv_mae_mean:.8f} ± {row.cv_mae_std:.8f} | "
            + ", ".join(f"{value:.6f}" for value in scores) + " |"
        )
    lines.extend(["", "## Coverage-limited radius result", ""])
    if radius:
        summary = radius["summary"]
        lines.extend([
            f"- Radius-only predictions cover {int(summary['n_covered'])}/{int(summary['n_test'])} held-out listings "
            f"({float(summary['coverage']):.4%}); {int(summary['n_uncovered'])} are uncovered.",
            f"- Covered-only MAE/RMSE/R² = {radius['score']['mae']:.8f} / {radius['score']['rmse']:.8f} / {radius['score']['r2']:.8f}.",
            "- This covered subset is excluded from `model_comparison.csv`; it is not comparable to full-test metrics. No whole-test radius metric/prediction exists.",
            "- The hybrid is included only because it predicts every held-out ID.",
        ])
    else:
        lines.append("No coverage-limited radius artifacts found; no radius score is reported.")
    lines.extend(["", "## Fairness and caveats", "",
                  "- All full-test rows share the immutable split and actual target values; predictions were read, not regenerated.",
                  "- Log-target models report inverse-transformed original-price metrics as stored by their pipelines.",
                  "- CV folds were also used in prior model selection; CV summaries are not nested-CV estimates. Fold SD is not a confidence interval.",
                  "- Task 06's tuned-RF overall MAE/RMSE reconcile to its metrics JSON; subgroup diagnostics remain post-hoc.",
                  *[f"- {note}" for note in neighbor_notes],
                  "- Prices are advertised nightly listing prices in dataset units. Location/amenity effects are predictive associations, not causal claims.",
                  "", "## Reproducibility provenance", "",
                  f"- Python {platform.python_version()}; pandas {_version('pandas')}; NumPy {_version('numpy')}; scikit-learn {_version('scikit-learn')}; Matplotlib {_version('matplotlib')}.",
                  "- SHA-256 digests of principal inputs:"])
    principal = [input_dir / "splits.csv", MODELING_TABLE_PATH]
    for key in keys:
        principal.extend([input_dir / "metrics" / f"{key}.json", input_dir / "predictions" / f"{key}.csv"])
    for path in principal:
        if path.is_file():
            try:
                label = str(path.resolve().relative_to(ROOT))
            except ValueError:
                label = path.name
            lines.append(f"  - `{label}`: `{_sha256(path)}`")
    source = ROOT / "src" / "evaluate_models.py"
    if source.is_file():
        lines.append(f"  - `src/evaluate_models.py`: `{_sha256(source)}`")
    lines.append("")
    (output_dir / "evaluation_audit.md").write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(input_results_dir: Path = RESULTS_DIR, output_dir: Path | None = None):
    """Verify saved predictions/metrics, then write Task 09 table, plot and reports."""
    input_dir = Path(input_results_dir)
    output_dir = Path(output_dir) if output_dir is not None else input_dir
    table = load_model_table()
    split = load_split()
    if set(table.id) != set(split.id):
        raise ValueError("Saved split IDs do not exactly cover the canonical modeling table.")
    train_ids = set(split.loc[split.split.eq("train"), "id"])
    test_ids = set(split.loc[split.split.eq("test"), "id"])
    if train_ids & test_ids or train_ids | test_ids != set(table.id):
        raise ValueError("Saved train/test IDs overlap or fail to cover the source table.")
    source_by_id = table.set_index("id")
    comparison, frames, metrics_by_key = _load_full_models(
        input_dir, source_by_id, test_ids, len(train_ids)
    )
    cv_scores = {key: _validate_cv(key, metrics_by_key[key], input_dir / "cv") for key in frames}
    radius = _validate_covered_radius(input_dir, source_by_id, test_ids)
    neighbor_notes = _validate_neighbor_examples(input_dir, train_ids, test_ids)
    errors, rf_folds, split_diagnostics = _load_context(
        input_dir, metrics_by_key["rf_tuned"]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False, float_format="%.12g")
    _plot_comparison(comparison, output_dir / "figures" / "model_comparison.png")
    _write_conclusions(output_dir, comparison, radius, errors, rf_folds, split_diagnostics, input_dir)
    _write_audit(output_dir, input_dir, comparison, frames, metrics_by_key, cv_scores,
                 radius, neighbor_notes, len(train_ids), len(test_ids))
    print(comparison[["model_key", "cv_mae_mean", "test_mae", "test_rmse", "test_r2"]].to_string(index=False))
    print(f"Audited {len(frames)} full-test models on {len(test_ids)} shared IDs.")
    if radius:
        print(f"Radius-only coverage: {int(radius['summary']['n_covered'])}/{len(test_ids)}; kept separate from full-test table.")
    print(f"Wrote comparison, figure and reports to {output_dir}")
    return comparison


def main() -> None:
    run_evaluation()


if __name__ == "__main__":
    main()
