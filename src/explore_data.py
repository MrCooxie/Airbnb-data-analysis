"""Descriptive Task 02 EDA; reproduce with ``python -m src.explore_data``.

Prefer Task 01's modeling table. The read-only raw fallback reuses its price
parser, amenity parser and HW10 patterns solely for temporary plotting data.
No splits, cleaned/modeling tables, or existing overview figures are written.
"""
from __future__ import annotations

from importlib.metadata import version
import logging
from pathlib import Path
import platform
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ftfy import fix_text

from src.data_utils import load_model_table
from src.prepare_data import AMENITY_PATTERNS, _amenity_list, parse_price
from src.project_config import (
    DATASET_SNAPSHOT, LEGACY_RAW_LISTINGS_PATH, MODELING_TABLE_PATH,
    RAW_LISTINGS_PATH, RESULTS_DIR, ROOT, TARGET_COLUMN,
)

LOGGER = logging.getLogger(__name__)
PRICE_LABEL = "Advertised nightly price (dataset units)"
MIN_NEIGHBORHOOD_N = 20
AMENITIES = list(AMENITY_PATTERNS)
MISSING = "(missing)"
STAT_COLUMNS = ["n", "mean", "median", "min", "q01", "q25", "q75", "q95", "q99", "max"]


def _path_label(path: Path) -> str:
    """Use repository-relative provenance without publishing local home paths."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def _price_audit(price: pd.Series) -> dict:
    return {
        "original_rows": len(price),
        "missing_or_invalid_price_rows": int(price.isna().sum()),
        "nonpositive_price_rows": int((price.notna() & (price <= 0)).sum()),
    }


# Exact observed Riga labels left unchanged by ftfy 6.3.1. Keep this EDA-local:
# no blanket encoding guesses, predictive feature changes, or source-table edits.
KNOWN_LABEL_REPAIRS = {
    "BeberbeÄ·i": "Beberbeķi",
    "Å\u00a0Ä·irotava": "Šķirotava",  # U+00A0, not an ordinary space
}


def _labels(series: pd.Series) -> pd.Series:
    """Repair text, then normalize only the two known residual label spellings."""
    repaired = series.map(lambda x: fix_text(str(x)) if pd.notna(x) else MISSING)
    return repaired.replace(KNOWN_LABEL_REPAIRS)


def load_eda_data(
    processed_path: Path = MODELING_TABLE_PATH,
    raw_path: Path = RAW_LISTINGS_PATH,
    legacy_path: Path = LEGACY_RAW_LISTINGS_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Load authoritative processed rows, or minimally prepare raw in memory.

    Raw target counts are separately read even in processed mode, because the
    modeling table cannot reveal the original excluded/missing-price counts.
    If raw is absent those audit quantities remain explicitly unknown.
    """
    processed_path, raw_path, legacy_path = map(Path, (processed_path, raw_path, legacy_path))
    source_raw = next((p for p in (raw_path, legacy_path) if p.is_file()), None)
    audit: dict = {"original_rows": None, "missing_or_invalid_price_rows": None,
             "nonpositive_price_rows": None, "malformed_amenities_retained": None,
             "missing_amenities_retained": None, "raw_source": None}
    if processed_path.is_file():
        model = load_model_table(processed_path)
        audit.update(source_kind="Task 01 processed modeling table", source=_path_label(processed_path))
        if source_raw is not None:
            raw_price = pd.read_csv(source_raw, usecols=["price"])["price"].map(parse_price)
            audit.update(_price_audit(raw_price), raw_source=_path_label(source_raw))
    else:
        if source_raw is None:
            raise FileNotFoundError(
                "No modeling table or raw listings found; provide data/raw/listings.csv.gz "
                "(or legacy listings.csv.gz), or run Task 01 preparation."
            )
        columns = {"price", "room_type", "neighbourhood_cleansed", "amenities"}
        raw = pd.read_csv(source_raw, usecols=lambda c: c in columns, low_memory=False)
        missing = columns - set(raw.columns)
        if missing:
            raise ValueError(f"Raw listings missing EDA columns: {sorted(missing)}")
        price = raw["price"].map(parse_price)
        audit.update(_price_audit(price), source_kind="read-only raw fallback",
                     source=_path_label(source_raw), raw_source=_path_label(source_raw))
        valid = price.notna() & np.isfinite(price) & price.gt(0)
        retained = raw.loc[valid]
        model = retained[["room_type"]].copy()
        model[TARGET_COLUMN] = price.loc[valid]
        model["neighbourhood_fixed"] = retained["neighbourhood_cleansed"]
        parsed = [_amenity_list(value) for value in retained["amenities"]]
        audit["malformed_amenities_retained"] = sum(issue == "malformed" for _, issue in parsed)
        audit["missing_amenities_retained"] = int(retained["amenities"].fillna("").str.strip().eq("").sum())
        for column, pattern in AMENITY_PATTERNS.items():
            regex = re.compile(pattern, flags=re.IGNORECASE)
            model[column] = [int(any(regex.search(item.strip()) for item in items)) for items, _ in parsed]
    if model.empty:
        raise ValueError("No valid positive finite prices available for EDA.")
    for column in AMENITIES:
        if not model[column].isin([0, 1]).all():
            raise ValueError(f"Amenity {column} must contain only 0/1 listed flags.")
    model = model.copy().reset_index(drop=True)
    model["neighbourhood_fixed"] = _labels(model["neighbourhood_fixed"])
    model["room_type"] = _labels(model["room_type"])
    audit["retained_rows"] = len(model)
    return model, audit


def price_statistics(prices: pd.Series) -> dict:
    """Full-sample statistics; no percentile trimming or winsorization."""
    return {
        "n": len(prices), "mean": prices.mean(), "median": prices.median(),
        "min": prices.min(), "q01": prices.quantile(.01), "q25": prices.quantile(.25),
        "q75": prices.quantile(.75), "q95": prices.quantile(.95),
        "q99": prices.quantile(.99), "max": prices.max(),
    }


def group_prices(model: pd.DataFrame, column: str) -> pd.DataFrame:
    """Group all valid-price rows, including missing and rare group labels."""
    grouped = model.assign(_group=_labels(model[column])).groupby("_group", sort=True)[TARGET_COLUMN]
    return pd.DataFrame([{"group": name, **price_statistics(prices)} for name, prices in grouped]).set_index("group")


def neighborhood_prices(model: pd.DataFrame, min_n: int = MIN_NEIGHBORHOOD_N) -> pd.DataFrame:
    groups = group_prices(model, "neighbourhood_fixed")
    return groups.loc[(groups.n >= min_n) & (groups.index != MISSING)].sort_values("median", kind="stable")


def amenity_prices(model: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in AMENITIES:
        for flag, status in ((1, "listed"), (0, "not_listed")):
            prices = model.loc[model[column].eq(flag), TARGET_COLUMN]
            rows.append({"section": f"amenity_{status}", "group": column,
                         **price_statistics(prices), "share": len(prices) / len(model)})
    return pd.DataFrame(rows)


def compute_summary(model: pd.DataFrame, audit: dict) -> pd.DataFrame:
    """Tidy numeric export: audit, full prices, all group frequencies, amenities.

    ``n`` is a row count, ``share`` uses the retained-row denominator, and price
    columns use dataset units. Audit ``n`` is blank when raw is unavailable.
    """
    rows = [{"section": "audit", "group": key, "n": audit.get(key)} for key in (
        "original_rows", "retained_rows", "missing_or_invalid_price_rows", "nonpositive_price_rows",
        "malformed_amenities_retained", "missing_amenities_retained",
    )]
    rows.append({"section": "price", "group": "all valid positive prices",
                 **price_statistics(model[TARGET_COLUMN]), "share": 1.0})
    for column, section in (("room_type", "room_type"), ("neighbourhood_fixed", "neighborhood")):
        for name, stats in group_prices(model, column).iterrows():
            rows.append({"section": section, "group": name, **stats.to_dict(), "share": stats.n / len(model)})
    return pd.concat([pd.DataFrame(rows), amenity_prices(model)], ignore_index=True)[
        ["section", "group", *STAT_COLUMNS, "share"]
    ]


def _save(fig, output_path: Path, note: str) -> Path:
    fig.text(.5, .012, f"Inside Airbnb Riga · snapshot label {DATASET_SNAPSHOT}\n{note}",
             ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, 1))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_price_distribution(model: pd.DataFrame, output_path: Path) -> Path:
    prices = model[TARGET_COLUMN]
    cutoff = prices.quantile(.99)
    zoom = prices.loc[prices <= cutoff]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    lo, hi = prices.min(), prices.max()
    bins = np.geomspace(lo, hi, 45) if hi > lo else [lo * .95, hi * 1.05]
    axes[0].hist(prices, bins=bins, color="#2878B5", edgecolor="white")
    axes[0].set_xscale("log")
    axes[0].set_title(f"All valid prices · n={len(prices):,}")
    axes[0].set_xlabel(PRICE_LABEL + "\n(log axis)")
    axes[0].text(.97, .95, f"Mean {prices.mean():,.2f}\nMedian {prices.median():,.2f}\nMax {hi:,.2f}",
                 transform=axes[0].transAxes, ha="right", va="top",
                 bbox={"facecolor": "white", "alpha": .9, "edgecolor": "#cccccc"})
    axes[1].hist(zoom, bins=40, color="#59A14F", edgecolor="white")
    axes[1].set_title(f"Visual zoom ≤99th percentile ({cutoff:,.2f})\nn={len(zoom):,}; {len(prices)-len(zoom):,} hidden here only")
    axes[1].set_xlabel(PRICE_LABEL)
    for ax in axes:
        ax.set_ylabel("Listings")
        ax.grid(axis="y", alpha=.2)
    return _save(fig, output_path, "Extremes hidden in right panel for plotting only; retained in all statistics and the modeling dataset.")


def plot_room_type_prices(model: pd.DataFrame, output_path: Path) -> Path:
    groups = group_prices(model, "room_type").sort_values("n", ascending=False, kind="stable")
    labels = _labels(model.room_type)
    values = [model.loc[labels.eq(name), TARGET_COLUMN].to_numpy() for name in groups.index]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot(values, showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1), [f"{name}\n(n={int(stats.n):,})" for name, stats in groups.iterrows()])
    ax.set_title(f"Prices by room type · all {len(model):,} valid-price listings")
    ax.set_ylabel(PRICE_LABEL)
    ax.set_xlabel("Room type (all categories retained)")
    ax.grid(axis="y", alpha=.2)
    return _save(fig, output_path, "Tukey box plots; outlier markers hidden (showfliers=False), not removed from group statistics.")


def plot_neighborhood_prices(model: pd.DataFrame, output_path: Path) -> Path:
    groups = neighborhood_prices(model)
    fig, ax = plt.subplots(figsize=(11, max(5.5, len(groups) * .38 + 2)))
    if groups.empty:
        ax.text(.5, .5, "No named neighborhoods meet n ≥ 20", transform=ax.transAxes, ha="center")
    else:
        ax.barh(groups.index, groups['median'], color="#2878B5")
        for y, stats in enumerate(groups.itertuples()):
            ax.text(stats.median, y, f"  n={int(stats.n):,}", va="center", fontsize=9)
        ax.set_xlim(0, groups['median'].max() * 1.24)
    ax.set_title(f"Neighborhood median prices · n ≥ {MIN_NEIGHBORHOOD_N}\n{len(groups)} groups, {int(groups.n.sum()):,} of {len(model):,} valid-price listings")
    ax.set_xlabel("Median " + PRICE_LABEL[0].lower() + PRICE_LABEL[1:])
    ax.set_ylabel("Neighborhood (Unicode repaired)")
    ax.grid(axis="x", alpha=.2)
    return _save(fig, output_path, "Only named neighborhoods with ≥20 listings shown; all neighborhood counts remain in eda_summary.csv.")


def plot_amenity_prices(model: pd.DataFrame, output_path: Path) -> Path:
    groups = amenity_prices(model)
    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(AMENITIES))
    for status, offset, color, label in (("listed", -.17, "#2878B5", "Listed"),
                                         ("not_listed", .17, "#F28E2B", "Not listed")):
        stats = groups.loc[groups.section.eq(f"amenity_{status}")]
        # Empty subgroups have no median; annotate n=0 at the origin instead.
        ax.barh(y + offset, stats['median'], height=.3, color=color, label=label)
        for pos, entry in zip(y + offset, stats.itertuples()):
            ax.text(entry.median if entry.n else 0, pos, f"  n={int(entry.n):,}", va="center", fontsize=8)
    ax.set_yticks(y, [c.removeprefix("has_").replace("_", " ").capitalize() for c in AMENITIES])
    ax.invert_yaxis()
    max_median = groups['median'].max()
    ax.set_xlim(0, max_median * 1.25)
    ax.set_xlabel("Median " + PRICE_LABEL[0].lower() + PRICE_LABEL[1:])
    ax.set_ylabel("Amenity (HW10 / Task 01 definitions)")
    ax.set_title(f"Listed amenities and median prices · n={len(model):,} valid-price listings")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.2)
    return _save(fig, output_path, "Not listed ≠ verified absent. Unadjusted associations, not causal effects; subgroup sizes differ.")


def _count(value) -> str:
    return "unknown (raw source unavailable)" if value is None else f"{int(value):,}"


def generate_findings(model: pd.DataFrame, audit: dict) -> str:
    """Generate every claim from the same untrimmed rows used in the figures."""
    p = price_statistics(model[TARGET_COLUMN])
    rooms = group_prices(model, "room_type").sort_values("n", ascending=False, kind="stable")
    neighborhoods = neighborhood_prices(model)
    amenities = amenity_prices(model)
    listed = amenities.loc[amenities.section.eq("amenity_listed")].sort_values("n", kind="stable")
    rare, common = listed.iloc[0], listed.iloc[-1]
    cutoff = p["q99"]
    hidden = int(model[TARGET_COLUMN].gt(cutoff).sum())
    lines = [
        "# Task 02 — descriptive EDA findings", "",
        "## Provenance and reproduction", "",
        f"Inside Airbnb Riga detailed listings, snapshot label {DATASET_SNAPSHOT}; project notebook notes last_scraped may be 2026-09-28. "
        f"Analysis source: `{audit['source']}` ({audit['source_kind']}). "
        f"Original-price audit source: `{audit['raw_source']}`." if audit['raw_source'] else
        f"Analysis source: `{audit['source']}` ({audit['source_kind']}); raw audit unavailable.",
        "Run from the repository root: `python -m src.explore_data` (dependencies: `requirements.txt`). "
        "Paths are resolved from shared project configuration, not the working directory.",
        f"Runtime: Python {platform.python_version()}; " + "; ".join(
            f"{package} {version(package)}" for package in ("numpy", "pandas", "scikit-learn", "ftfy", "matplotlib", "pytest")
        ) + ". No random sampling or fitting is performed.",
        "Task 01's processed table is preferred when present; otherwise only price parsing, Unicode repair, and the ten "
        "HW10 amenity indicators are computed in memory using Task 01's parsers/patterns. No prepared data or splits are written.",
        "EDA-local label normalization applies ftfy.fix_text, then an exact known-label mapping for two residual spellings "
        "that ftfy 6.3.1 leaves unchanged: escaped source `Beberbe\\u00c4\\u00b7i` → Beberbeķi "
        "(source UTF-8 hex `42656265726265c384c2b769`), and `\\u00c5\\u00a0\\u00c4\\u00b7irotava` → Šķirotava "
        "(source UTF-8 hex `c385c2a0c384c2b769726f74617661`; U+00A0 is a nonbreaking space). "
        "These are semantic label corrections before descriptive aggregation in either source mode, not blanket encoding conversion. "
        "Clean names are unchanged and normalization is idempotent. No predictive features, targets, schemas, shared code, "
        "Task 01 artifacts, or source data are changed.", "",
        f"Original listings: {_count(audit['original_rows'])}; retained valid positive finite prices: {len(model):,}; "
        f"missing or unparseable prices: {_count(audit['missing_or_invalid_price_rows'])}; "
        f"nonpositive prices: {_count(audit['nonpositive_price_rows'])}. "
        "Original counts refer to raw input; subgroup frequencies and all price statistics refer to the analysis source's retained rows.",
        "In `eda_summary.csv`, `section`/`group` identify rows; `n` is frequency and `share` uses all retained listings as denominator. "
        "Audit counts are separate, blank when unknown; q01/q25/q75/q95/q99 use pandas' linear-interpolated quantiles. "
        "Empty amenity groups have n=0 and no price statistics; all named and missing neighborhood/room groups are exported.", "",
        "## Plot captions and observations", "",
        "### Price distribution — `figures/price_distribution.png`",
        f"Across all {int(p['n']):,} valid-price listings, mean advertised nightly price is {p['mean']:,.2f}, median {p['median']:,.2f}, "
        f"and maximum {p['max']:,.2f} dataset units (25th/75th percentiles {p['q25']:,.2f}/{p['q75']:,.2f}). "
        f"The right-hand ≤99th-percentile visual zoom ends at {cutoff:,.2f} and hides {hidden:,} extremes for plotting only; "
        "the left log-scale histogram and all descriptive statistics retain every positive finite target, and no model dataset is filtered.", "",
        "### Room types — `figures/room_type_prices.png`",
        "; ".join(f"{name}: n={int(stats.n):,}, median {stats['median']:,.2f}" for name, stats in rooms.iterrows()) +
        " dataset units. All categories, including rare or missing ones, remain; outlier markers are hidden in the box plot only, "
        "and small groups should not be over-interpreted.", "",
        "### Neighborhoods — `figures/neighborhood_prices.png`",
    ]
    if neighborhoods.empty:
        lines.append("No named neighborhood meets n ≥ 20; all frequencies and medians remain in the CSV, without asserting a neighborhood ranking.")
    else:
        low, high = neighborhoods.iloc[0], neighborhoods.iloc[-1]
        lines.append(f"Among {len(neighborhoods)} named neighborhoods meeting n ≥ 20 ({int(neighborhoods.n.sum()):,} listings), "
                     f"medians range from {neighborhoods.index[0]} ({low['median']:,.2f}, n={int(low.n):,}) "
                     f"to {neighborhoods.index[-1]} ({high['median']:,.2f}, n={int(high.n):,}) dataset units. "
                     "Unicode names are repaired before aggregation; smaller and missing-name groups remain in the CSV but not this chart, "
                     "and differing listing composition may explain differences.")
    lines += ["", "### Amenities — `figures/amenity_prices.png`",
              f"Listed counts range from {rare['group']} (n={int(rare.n):,}) to {common['group']} (n={int(common.n):,}); "
              "each of the ten flags is compared with its not listed complement using valid-target rows only. "
              "The following complete table supplies the chart's median/count values; these unadjusted differences are not causal "
              "and may reflect room type, size or location rather than amenities themselves.", "",
              "| Amenity flag | Listed n | Listed median | Not listed n | Not listed median |",
              "|---|---:|---:|---:|---:|"]
    for column in AMENITIES:
        yes = amenities.loc[amenities.section.eq("amenity_listed") & amenities.group.eq(column)].iloc[0]
        no = amenities.loc[amenities.section.eq("amenity_not_listed") & amenities.group.eq(column)].iloc[0]
        fmt = lambda x: "—" if pd.isna(x) else f"{x:,.2f}"
        lines.append(f"| {column} | {int(yes.n):,} | {fmt(yes['median'])} | {int(no.n):,} | {fmt(no['median'])} |")
    lines += ["", "## Scientific limitations", "",
              "Prices are advertised nightly listing prices in dataset units, not verified currency, realized revenue, demand, "
              "or optimal rates. One observation is one listing, not a booked night. Missing targets are not imputed; no positive-price "
              "outliers are dropped or winsorized. Counts/medians are descriptive, without uncertainty intervals or adjustment for confounding.",
              "Amenity 0 means not listed, not verified unavailable. Missing or malformed amenity arrays are interpreted by Task 01's parser "
              f"as no listed amenities; in raw fallback, missing arrays={_count(audit['missing_amenities_retained'])}, "
              f"malformed arrays={_count(audit['malformed_amenities_retained'])}. "
              "Processed tables do not retain parsing diagnostics, so these audit counts are unknown in processed mode.",
              "EDA covers all retained rows for description only. It does not choose features, thresholds, or models from the holdout; "
              "future feature/model selection must use training-only cross-validation and preserve Task 01's split and all valid targets.", ""]
    return "\n".join(lines)


def run_pipeline(
    results_dir: Path = RESULTS_DIR,
    processed_path: Path = MODELING_TABLE_PATH,
    raw_path: Path = RAW_LISTINGS_PATH,
    legacy_path: Path = LEGACY_RAW_LISTINGS_PATH,
) -> pd.DataFrame:
    model, audit = load_eda_data(processed_path, raw_path, legacy_path)
    summary = compute_summary(model, audit)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, plot in (("price_distribution", plot_price_distribution), ("room_type_prices", plot_room_type_prices),
                       ("neighborhood_prices", plot_neighborhood_prices), ("amenity_prices", plot_amenity_prices)):
        plot(model, results_dir / "figures" / f"{name}.png")
    summary.to_csv(results_dir / "eda_summary.csv", index=False, float_format="%.12g")
    (results_dir / "eda_findings.md").write_text(generate_findings(model, audit), encoding="utf-8")
    LOGGER.info("EDA complete: source=%s; original=%s; retained=%s; max=%.2f; four figures plus summary/findings saved.",
                audit['source'], _count(audit['original_rows']), len(model), model[TARGET_COLUMN].max())
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_pipeline()


if __name__ == "__main__":
    main()
