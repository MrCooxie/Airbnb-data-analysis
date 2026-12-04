"""Read-only post-hoc diagnostics of saved rf_tuned holdout predictions.

Reproduce from the repository root: ``python -m src.analyze_errors``.
No model fitting, prediction generation, resplitting, or input repair is done.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_utils import load_model_table, load_split
from src.explore_data import MISSING, _labels
from src.prepare_data import parse_price
from src.project_config import (
    DATASET_SNAPSHOT, LEGACY_RAW_LISTINGS_PATH, MODELING_TABLE_PATH,
    RAW_LISTINGS_PATH, RESULTS_DIR, ROOT,
)

MODEL = "rf_tuned"
MIN_NEIGHBORHOOD_N = 10
RTOL, ATOL = 1e-9, 1e-8
BAND_LABELS = ["(0,50]", "(50,100]", "(100,200]", "(200,infinity)"]
FIGURE_NAMES = ("actual_vs_predicted", "error_by_neighborhood", "error_by_price_range", "error_by_room_type")
META_COLUMNS = ["id", "price_numeric", "room_type", "neighbourhood_fixed", "bedrooms", "accommodates"]
PRED_COLUMNS = ["id", "actual_price", "predicted_price", "signed_error", "absolute_error",
                "neighbourhood_fixed", "room_type", "bedrooms"]


def _require_columns(frame: pd.DataFrame, required: list[str], name: str) -> None:
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def _validate_ids(frame: pd.DataFrame, name: str) -> None:
    _require_columns(frame, ["id"], name)
    if (frame.id.isna().any() or frame.id.duplicated().any()
            or not frame.id.map(lambda x: isinstance(x, str) and bool(x.strip())).all()):
        raise ValueError(f"{name} IDs must be nonempty unique strings; read CSV IDs as strings.")


def _numeric(series: pd.Series, name: str, allow_missing: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    invalid = ~np.isfinite(values)
    if allow_missing:
        invalid = (series.notna() & values.isna()) | np.isinf(values)
    if invalid.any():
        raise ValueError(f"{name} must be numeric and finite" + (" or missing." if allow_missing else "."))
    return values


def _close(actual, expected, message: str, equal_nan: bool = False) -> None:
    try:
        valid = np.allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=equal_nan)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(message)


def load_metadata(processed_path: Path = MODELING_TABLE_PATH, raw_path: Path = RAW_LISTINGS_PATH,
                  legacy_path: Path = LEGACY_RAW_LISTINGS_PATH) -> tuple[pd.DataFrame, Path]:
    """Use processed metadata, or parse only necessary raw columns in memory."""
    processed_path, raw_path, legacy_path = map(Path, (processed_path, raw_path, legacy_path))
    if processed_path.is_file():
        frame = load_model_table(processed_path)
        return frame[META_COLUMNS].copy(), processed_path
    source = next((p for p in (raw_path, legacy_path) if p.is_file()), None)
    if source is None:
        raise FileNotFoundError("Missing metadata prerequisite: provide data/processed/modeling_table.csv.gz "
                                "or data/raw/listings.csv.gz (legacy listings.csv.gz also supported). "
                                "This analysis will not run preparation or regenerate splits/predictions.")
    columns = {"id", "price", "room_type", "neighbourhood_cleansed", "bedrooms", "accommodates"}
    frame = pd.read_csv(source, dtype={"id": "string"}, usecols=lambda c: c in columns, low_memory=False)
    _require_columns(frame, sorted(columns), "raw metadata")
    _validate_ids(frame, "raw metadata")
    frame["price_numeric"] = frame.price.map(parse_price)
    frame = frame.rename(columns={"neighbourhood_cleansed": "neighbourhood_fixed"})
    return frame[META_COLUMNS].copy(), source


def validate_predictions(pred: pd.DataFrame, split: pd.DataFrame, metrics: dict,
                         metadata: pd.DataFrame) -> pd.DataFrame:
    """Validate complete held-out membership, saved errors/metrics and ID joins.

    Return a deterministic string-ID-sorted in-memory table. Never rewrite the
    saved predictions or substitute recomputed predictions for corrupt input.
    """
    pred, split, metadata = pred.copy(), split.copy(), metadata.copy()
    for frame, columns, name in ((pred, PRED_COLUMNS, "predictions"),
                                 (split, ["id", "split"], "splits"),
                                 (metadata, META_COLUMNS, "metadata")):
        _require_columns(frame, columns, name)
        _validate_ids(frame, name)
    if split.split.isna().any() or set(split.split) != {"train", "test"}:
        raise ValueError("Split labels must contain only train and test, both present.")
    test_ids = set(split.loc[split.split.eq("test"), "id"])
    if not test_ids or set(pred.id) != test_ids:
        raise ValueError("Predictions must contain exactly the saved test IDs once; no missing or non-test IDs.")
    if not test_ids.issubset(set(metadata.id)):
        raise ValueError("Missing test IDs in metadata; restore the matching source artifact.")
    if (metrics.get("model_key") != MODEL or metrics.get("dataset_snapshot") != DATASET_SNAPSHOT
            or metrics.get("split_file") != "results/splits.csv"):
        raise ValueError("Metrics model/snapshot/split_file must match rf_tuned and the shared contract.")
    if metrics.get("n_test") != len(pred) or metrics.get("n_train") != int(split.split.eq("train").sum()):
        raise ValueError("Metrics n_test/n_train do not match saved membership counts.")
    for column in ("actual_price", "predicted_price", "signed_error", "absolute_error"):
        pred[column] = _numeric(pred[column], column)
    if pred.actual_price.le(0).any() or pred.predicted_price.lt(0).any():
        raise ValueError("Actual prices must be positive; predictions must be nonnegative original-scale prices.")
    signed = pred.predicted_price - pred.actual_price
    _close(pred.signed_error, signed, "Saved signed_error differs from predicted - actual.")
    _close(pred.absolute_error, signed.abs(), "Saved absolute_error differs from abs(predicted - actual).")
    # Use the definition after validating the serialized error columns.
    pred["signed_error"], pred["absolute_error"] = signed, signed.abs()
    for label, expected in (("test_mae", signed.abs().mean()), ("test_rmse", np.sqrt(np.mean(signed**2)))):
        _close(metrics.get(label), expected, f"Metrics {label} does not reconcile with original-scale predictions.")
    if metrics.get("test_mean_signed_error") is not None:
        _close(metrics["test_mean_signed_error"], signed.mean(), "Metrics bias does not reconcile.")
    aligned = pred.merge(metadata, on="id", how="left", suffixes=("", "_source"), validate="one_to_one")
    source_price = _numeric(aligned.price_numeric, "metadata price_numeric")
    _close(aligned.actual_price, source_price, "Actual prices do not match metadata by ID.")
    for column in ("room_type", "neighbourhood_fixed"):
        left, right = _labels(aligned[column]), _labels(aligned[column + "_source"])
        if not left.equals(right):
            raise ValueError(f"Prediction {column} differs from source metadata by ID after label normalization.")
        aligned[column] = left
    bedrooms = _numeric(aligned.bedrooms, "prediction bedrooms", allow_missing=True)
    source_bedrooms = _numeric(aligned.bedrooms_source, "metadata bedrooms", allow_missing=True)
    _close(bedrooms, source_bedrooms, "Bedrooms differ from source metadata by ID.", equal_nan=True)
    capacity = _numeric(aligned.accommodates, "metadata accommodates", allow_missing=True)
    if capacity.dropna().le(0).any() or bedrooms.dropna().lt(0).any():
        raise ValueError("Metadata accommodates must be positive and bedrooms nonnegative when known.")
    aligned["bedrooms"], aligned["accommodates"] = bedrooms, capacity
    return aligned[PRED_COLUMNS + ["accommodates"]].sort_values("id", kind="stable").reset_index(drop=True)


def price_bands(actual: pd.Series) -> pd.Series:
    values = _numeric(actual, "actual price band values")
    if values.le(0).any():
        raise ValueError("Actual price band values must be positive.")
    return pd.cut(values, bins=[0, 50, 100, 200, np.inf], labels=BAND_LABELS, right=True)


def error_statistics(frame: pd.DataFrame, total_squared_error: float) -> dict:
    n = len(frame)
    sse = float(np.sum(frame.signed_error.to_numpy() ** 2))
    return {"n": n, "mae": float(frame.absolute_error.mean()) if n else np.nan,
            "median_abs_error": float(frame.absolute_error.median()) if n else np.nan,
            "mean_signed_error": float(frame.signed_error.mean()) if n else np.nan,
            "rmse": float(np.sqrt(sse/n)) if n else np.nan,
            "median_actual_price": float(frame.actual_price.median()) if n else np.nan,
            "sum_squared_error": sse,
            "squared_error_share": sse/total_squared_error if total_squared_error else 0.}


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Tidy full-sample summaries; empty bands have n=0, undefined stats blank."""
    total_sse = float(np.sum(frame.signed_error.to_numpy() ** 2))
    rows = [{"section": "overall", "group": "all test listings", "plot_eligible": True,
             **error_statistics(frame, total_sse)}]
    bands = price_bands(frame.actual_price)
    for label in BAND_LABELS:
        group = frame.loc[bands.eq(label)]
        rows.append({"section": "price_band", "group": label, "plot_eligible": len(group) > 0,
                     **error_statistics(group, total_sse)})
    for column, section in (("neighbourhood_fixed", "neighborhood"), ("room_type", "room_type")):
        for name, group in frame.groupby(column, sort=True, dropna=False):
            eligible = len(group) >= MIN_NEIGHBORHOOD_N and name != MISSING if section == "neighborhood" else True
            rows.append({"section": section, "group": name, "plot_eligible": eligible,
                         **error_statistics(group, total_sse)})
    return pd.DataFrame(rows)


def anonymized_cases(frame: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Case labels reveal neither raw IDs nor an ID-to-case mapping."""
    cases = frame.sort_values(["absolute_error", "id"], ascending=[False, True], kind="stable").head(n)
    cases = cases[["actual_price", "predicted_price", "absolute_error", "room_type",
                   "neighbourhood_fixed", "bedrooms", "accommodates"]].copy().reset_index(drop=True)
    cases.insert(0, "case", [f"Case{i:02d}" for i in range(1, len(cases)+1)])
    return cases


def _save(fig, path: Path, n: int, note: str) -> None:
    fig.text(.5, .012, f"Inside Airbnb Riga · rf_tuned · snapshot {DATASET_SNAPSHOT} · held-out n={n}\n{note}",
             ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, .105, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", metadata={"Software": "src.analyze_errors"})
    plt.close(fig)


def plot_actual(frame: pd.DataFrame, path: Path) -> None:
    upper = float(max(frame.actual_price.max(), frame.predicted_price.max()) * 1.04)
    zoom = float(frame.actual_price.quantile(.95))
    visible = frame.actual_price.le(zoom) & frame.predicted_price.le(zoom)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, limit, title in ((axes[0], upper, f"Full held-out sample · n={len(frame)}"),
                             (axes[1], zoom, f"Visual zoom: both axes ≤{zoom:.2f}\nn={int(visible.sum())}; {int((~visible).sum())} hidden here only")):
        ax.scatter(frame.actual_price, frame.predicted_price, s=17, alpha=.55, color="#2878B5")
        ax.plot([0, limit], [0, limit], "--", color="#333333", label="Perfect prediction")
        ax.set(xlim=(0, limit), ylim=(0, limit), title=title,
               xlabel="Actual advertised nightly price (dataset units)",
               ylabel="Predicted advertised nightly price (dataset units)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("rf_tuned: actual vs predicted listed prices", fontsize=13)
    _save(fig, path, len(frame), "Right limit = 95th percentile of actual prices; visualization only. All extremes retained in evaluation.")


def plot_groups(summary: pd.DataFrame, section: str, path: Path, n: int) -> None:
    groups = summary.loc[summary.section.eq(section)].copy()
    if section == "neighborhood":
        groups = groups.loc[groups.plot_eligible].sort_values(["mae", "group"], kind="stable")
        note = f"Named neighborhoods n≥{MIN_NEIGHBORHOOD_N} only; {int(groups.n.sum())}/{n} listings shown. All groups exported; no evaluation exclusions."
        title = "Neighborhood errors (named groups with n≥10)"
    elif section == "price_band":
        note = "All actual-price bands shown (dataset units); post-hoc diagnostics only, never model inputs. No evaluation exclusions."
        title = "Errors by actual advertised nightly price band"
    else:
        note = "All room types shown; singleton/small samples are uncertain, not reliable rankings. No evaluation exclusions."
        title = "Errors by room type (all observed categories)"
    fig, ax = plt.subplots(figsize=(11, max(5.5, len(groups)*.45 + 2)))
    if groups.empty:
        ax.text(.5, .5, "No named neighborhood meets n≥10", transform=ax.transAxes, ha="center")
    else:
        positions = np.arange(len(groups))
        ax.barh(positions-.16, groups.mae, height=.3, label="MAE", color="#2878B5")
        ax.barh(positions+.16, groups.rmse, height=.3, label="RMSE", color="#F28E2B")
        ax.set_yticks(positions, [f"{r.group} (n={int(r.n)})" for r in groups.itertuples()])
        if section != "neighborhood":
            ax.invert_yaxis()
        for y, row in enumerate(groups.itertuples()):
            if row.n == 0:
                ax.text(0, y, " no observations", va="center", fontsize=9)
        ax.legend()
    ax.set(title=f"rf_tuned: {title}", xlabel="Absolute prediction error (dataset price units)",
           ylabel="Actual price band" if section == "price_band" else section.replace("_", " ").capitalize())
    ax.grid(axis="x", alpha=.2)
    _save(fig, path, n, note)


def _fmt(value) -> str:
    return "—" if pd.isna(value) else f"{value:,.2f}"


def _markdown_table(frame: pd.DataFrame) -> list[str]:
    # Avoid an optional tabulate dependency; escape metadata table delimiters.
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "|".join(["---"]*len(frame.columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        cells = [(_fmt(v) if isinstance(v, (float, np.floating)) else str(v)).replace("|", "\\|").replace("\n", " ") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def generate_findings(frame: pd.DataFrame, summary: pd.DataFrame, sources: list[Path], metrics: dict) -> str:
    overall = summary.loc[summary.section.eq("overall")].iloc[0]
    bands = summary.loc[summary.section.eq("price_band")]
    neighborhoods = summary.loc[summary.section.eq("neighborhood")]
    eligible = neighborhoods.loc[neighborhoods.plot_eligible].sort_values(["mae", "group"], kind="stable")
    rooms = summary.loc[summary.section.eq("room_type")].sort_values(["n", "group"], ascending=[False, True], kind="stable")
    expensive = bands.iloc[-1]
    cases = anonymized_cases(frame)
    top_sse = float(np.sum(cases.absolute_error**2))
    total_sse = float(overall.sum_squared_error)
    direction = "overestimation" if overall.mean_signed_error > 0 else "underestimation" if overall.mean_signed_error < 0 else "no net bias"
    lines = ["# Prediction error analysis — rf_tuned", "", "## Methodology and reproduction", "",
             f"Inside Airbnb Riga snapshot label {DATASET_SNAPSHOT} (notebook-observed last_scraped may be 2026-09-28). "
             f"Frozen rf_tuned predictions, held-out n={len(frame)}, train n={metrics['n_train']}. One observation is one listing.",
             "Run from the repository root: `python -m src.analyze_errors` after Task 04. "
             "Only this module's CSV, Markdown and four PNG files are written. No retraining, model selection, new predictions, "
             "preparation pipeline, resplitting, clipping, target imputation or outlier removal occurs.",
             "IDs are loaded as unique nonempty strings, and prediction membership must exactly equal the saved test IDs. "
             "Metadata/capacity is joined one-to-one by ID (not row order); actual prices, room types, normalized neighborhoods "
             "and bedrooms must agree with the source. Processed metadata is preferred; a read-only raw-column fallback is available. "
             "Unicode repair reuses src.explore_data._labels (ftfy plus two known spelling corrections), in memory only.",
             "Saved signed_error is checked against predicted minus actual; absolute_error against its absolute value. "
             "Actuals must be positive finite and predictions nonnegative finite, on the original target scale, "
             "validated against source targets and Task 04 original-scale metrics. No inverse transformation is applied here. "
             f"Reconciliation tolerance: rtol={RTOL:g}, atol={ATOL:g}. Bias is recomputed; Task 04 JSON does not require a bias field.",
             f"Recomputed MAE={overall.mae:.12f}, JSON={metrics['test_mae']:.12f}; "
             f"recomputed RMSE={overall.rmse:.12f}, JSON={metrics['test_rmse']:.12f}; "
             f"mean signed error={overall.mean_signed_error:.12f} dataset price units.",
             "`error_analysis.csv` is tidy by section/group: overall, price_band, neighborhood, room_type. "
             "n is the group count; mae, median_abs_error, mean_signed_error, rmse and median_actual_price use dataset price units. "
             "sum_squared_error uses squared units; squared_error_share divides group SSE by overall SSE (0 when all errors are zero). "
             "plot_eligible marks chart inclusion; all groups remain exported. Empty bands have n=0, SSE/share=0 and undefined statistics blank. "
             "Actual-price bands are (0,50], (50,100], (100,200], (200,infinity), right-closed at finite boundaries, "
             "strictly post-hoc and never model inputs or a reason to tune on this holdout.", "",
             "## Evidence-based findings", "",
             f"1. **Overall bias:** mean signed error {overall.mean_signed_error:+.2f} indicates net {direction}; "
             f"MAE {overall.mae:.2f}, median absolute error {overall.median_abs_error:.2f} and RMSE {overall.rmse:.2f}. "
             "The difference between MAE and RMSE reflects the greater weight of large residuals, not an uncertainty interval.",
             "2. **Actual-price bands:** " + "; ".join(
                 f"{r.group}: n={int(r.n)}, MAE {_fmt(r.mae)}, bias {_fmt(r.mean_signed_error)}, RMSE {_fmt(r.rmse)}" for r in bands.itertuples()) +
             ". These outcome-defined comparisons are diagnostic, not prospective performance guarantees.",
             f"3. **Costly listings and squared error:** actual price >200 accounts for {int(expensive.n)}/{len(frame)} listings "
             f"({100*expensive.n/len(frame):.2f}%) but {100*expensive.squared_error_share:.2f}% of total squared error. "
             f"The largest {len(cases)} absolute-error cases contribute {100*top_sse/total_sse if total_sse else 0:.2f}% of total squared error. "
             "These valid extremes remain in every evaluation metric."]
    if len(eligible):
        low, high = eligible.iloc[0], eligible.iloc[-1]
        lines.append(f"4. **Neighborhoods with n≥10:** {len(eligible)}/{len(neighborhoods)} named/observed groups are chart-eligible, "
                     f"covering {int(eligible.n.sum())}/{len(frame)} test listings. Eligible-group MAE ranges from {low.group} "
                     f"({_fmt(low.mae)}, n={int(low.n)}, bias {_fmt(low.mean_signed_error)}, median actual {_fmt(low.median_actual_price)}) "
                     f"to {high.group} ({_fmt(high.mae)}, n={int(high.n)}, bias {_fmt(high.mean_signed_error)}, "
                     f"median actual {_fmt(high.median_actual_price)}). Differences may reflect listing composition; even n≥10 is uncertain. "
                     "Smaller or missing-name groups are exported but not ranked in the chart.")
    else:
        lines.append("4. **Neighborhood uncertainty:** no named neighborhood reaches n≥10; all groups are exported, none ranked.")
    lines.append("5. **Room types:** " + "; ".join(
        f"{r.group}: n={int(r.n)}, MAE {_fmt(r.mae)}, bias {_fmt(r.mean_signed_error)}, RMSE {_fmt(r.rmse)}, "
        f"{100*r.squared_error_share:.2f}% of total squared error" for r in rooms.itertuples()) +
        ". Squared-error shares measure contribution, not per-listing difficulty; common groups have greater exposure. "
        "Singleton and other small categories cannot establish stable differences or a reliable room-type ranking.")
    lines += ["", "## Full actual-price-band statistics", ""]
    lines += _markdown_table(bands[["group", "n", "mae", "median_abs_error", "mean_signed_error", "rmse"]])
    lines += ["", "## Largest absolute-error cases (anonymized)", "",
              "Case labels are local diagnostic aliases, with no raw listing/host IDs, URLs, names or addresses. "
              "Sorted by descending absolute error, ties resolved deterministically by internal string ID. "
              "Bedrooms/capacity are source values, not imputed; — denotes missing. Unmeasured characteristics, unusual "
              "advertised offers or data quality could explain residuals; this analysis cannot establish why a specific listing differs.", ""]
    lines += _markdown_table(cases)
    lines += ["", "## Figure captions", ""]
    zoom = float(frame.actual_price.quantile(.95))
    hidden = int((frame.actual_price.gt(zoom) | frame.predicted_price.gt(zoom)).sum())
    prefix = f"rf_tuned · snapshot {DATASET_SNAPSHOT} · held-out n={len(frame)}. "
    lines += [f"- `figures/actual_vs_predicted.png`: {prefix}Left: all test listings, equal axes and perfect-prediction line. "
              f"Right: clearly labeled visual zoom, both axes 0–{zoom:.2f} (95th percentile actual), {hidden} points outside view only; "
              "all extremes retained in evaluation. Axes show actual/predicted advertised nightly listed prices in dataset units.",
              f"- `figures/error_by_price_range.png`: {prefix}All four actual-price bands with MAE, RMSE and n; "
              "empty bands explicitly identified. No evaluation exclusions; outcome grouping is post-hoc only.",
              f"- `figures/error_by_neighborhood.png`: {prefix}Only named groups with n≥10, sorted by MAE with counts; "
              f"{len(neighborhoods)-len(eligible)} groups / {len(frame)-int(eligible.n.sum())} listings hidden in this chart, "
              "not removed from evaluation or CSV. Unicode labels normalized; no ranking of tiny groups.",
              f"- `figures/error_by_room_type.png`: {prefix}All observed room types with MAE, RMSE and counts; "
              "no evaluation exclusions. A singleton bar is descriptive of one listing, not an estimated population effect.",
              "", "## Limits and scientific interpretation", "",
              "Dataset price units are not asserted to be EUR or another verified currency. The target is advertised nightly "
              "listing price, not achieved revenue, transactions, demand, or an optimal rate. Comparisons are predictive/descriptive "
              "associations, not causal effects. This single random listing-level holdout is not an uncertainty estimate and may share "
              "hosts with training. Small groups, composition differences and expensive outliers limit generalization. "
              "No confidence intervals, statistical significance, or evidence that these diagnostics warrant retuning is claimed.",
              "", "## Provenance", "",
              f"Runtime: Python {platform.python_version()}; " + "; ".join(
                  f"{pkg} {version(pkg)}" for pkg in ("numpy", "pandas", "scikit-learn", "matplotlib", "ftfy")) + ".",
              "SHA-256 digests of read inputs and analysis dependencies (relative paths, no local home paths). "
              "Task 04 metrics record the frozen model parameters; split seed remains 42. The code hash identifies the exact "
              "analysis implementation independently of an uncommitted branch state.", "", "| Path | SHA-256 |", "|---|---|"]
    for source in sources:
        try:
            label = str(source.resolve().relative_to(ROOT))
        except ValueError:
            label = source.name
        lines.append(f"| `{label}` | `{hashlib.sha256(source.read_bytes()).hexdigest()}` |")
    return "\n".join(lines) + "\n"


def run_pipeline(output_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    prediction_path = RESULTS_DIR / "predictions" / f"{MODEL}.csv"
    metrics_path = RESULTS_DIR / "metrics" / f"{MODEL}.json"
    split_path = RESULTS_DIR / "splits.csv"
    for path in (prediction_path, metrics_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Task 04 prerequisite: {path.relative_to(ROOT)}. "
                                    "Restore the matching saved artifacts; analysis never retrains or resplits.")
    pred = pd.read_csv(prediction_path, dtype={"id": "string"})
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    split = load_split(split_path)
    metadata, source = load_metadata()
    frame = validate_predictions(pred, split, metrics, metadata)
    summary = summarize(frame)
    sources = [prediction_path, metrics_path, split_path, source]
    sources += [ROOT / "src" / filename for filename in
                ("analyze_errors.py", "project_config.py", "data_utils.py", "explore_data.py", "prepare_data.py")]
    findings = generate_findings(frame, summary, sources, metrics)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_actual(frame, output_dir / "figures" / "actual_vs_predicted.png")
    for section, name in (("neighborhood", "error_by_neighborhood"), ("price_band", "error_by_price_range"),
                          ("room_type", "error_by_room_type")):
        plot_groups(summary, section, output_dir / "figures" / f"{name}.png", len(frame))
    summary.to_csv(output_dir / "error_analysis.csv", index=False, float_format="%.15g")
    (output_dir / "error_analysis.md").write_text(findings, encoding="utf-8")
    return summary


def main() -> None:
    summary = run_pipeline()
    overall = summary.loc[summary.section.eq("overall")].iloc[0]
    print(f"rf_tuned: n={int(overall.n)}; MAE={overall.mae:.12f}; RMSE={overall.rmse:.12f}; "
          f"mean signed error={overall.mean_signed_error:.12f}; wrote CSV, Markdown and four figures.")


if __name__ == "__main__":
    main()
