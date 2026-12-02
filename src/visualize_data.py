"""Create descriptive overview plots from Task 01's modeling table.

Run from the repository root with: python -m src.visualize_data
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_utils import load_model_table, load_split
from src.project_config import RESULTS_DIR, TARGET_COLUMN

LOGGER = logging.getLogger("visualize_data")
OUTPUT_PATH = RESULTS_DIR / "figures" / "data_overview.png"


def make_overview(model: pd.DataFrame, split: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> Path:
    """Save a 4-panel overview; all valid prices remain present in each plot."""
    if model.empty:
        raise ValueError("Modeling table is empty; run python -m src.prepare_data first.")
    joined = model.merge(split, on="id", how="left", validate="one_to_one")
    if joined["split"].isna().any():
        raise ValueError("Split membership is incomplete; regenerate Task 01 outputs.")

    prices = joined[TARGET_COLUMN]
    room_types = joined["room_type"].fillna("Unknown")
    room_order = room_types.value_counts().index.tolist()
    neighborhoods = (
        joined.dropna(subset=["neighbourhood_fixed"])
        .groupby("neighbourhood_fixed")[TARGET_COLUMN]
        .agg(median="median", n="size")
        .query("n >= 20")
        .sort_values("median")
    )
    split_order = [x for x in ("train", "test") if x in set(joined["split"])]

    fig = plt.figure(figsize=(14, 13))
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.7])
    axes = np.array([
        [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
        [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])],
    ])
    table_ax = fig.add_subplot(grid[2, :])
    fig.suptitle(
        f"Riga Airbnb advertised nightly prices — {len(joined):,} listings",
        fontsize=16,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.hist(prices, bins=np.geomspace(prices.min(), prices.max(), 45), color="#2878B5", edgecolor="white")
    ax.set_xscale("log")
    ax.set_title("Price distribution (all valid prices)")
    ax.set_xlabel("Advertised nightly price (dataset units; log scale)")
    ax.set_ylabel("Listings")
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.98,
        0.95,
        f"Median: {prices.median():,.2f}\nMaximum: {prices.max():,.2f}\nOver 500: {(prices > 500).sum():,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )

    ax = axes[0, 1]
    grouped = [prices.loc[room_types.eq(name)].to_numpy() for name in room_order]
    ax.boxplot(grouped, tick_labels=room_order, showfliers=True)
    ax.set_yscale("log")
    ax.set_title("Prices by room type (all valid prices)")
    ax.set_ylabel("Advertised nightly price (dataset units; log scale)")
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    if neighborhoods.empty:
        ax.text(0.5, 0.5, "No neighborhoods meet n ≥ 20", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.barh(neighborhoods.index, neighborhoods["median"], color="#59A14F")
        ax.set_title("Neighborhood median price (at least 20 listings)")
        ax.set_xlabel("Median advertised nightly price (dataset units)")
        ax.set_ylabel("Neighborhood")
        ax.grid(axis="x", alpha=0.25)
        for y, row in enumerate(neighborhoods.itertuples()):
            ax.text(row.median, y, f"  n={row.n}", va="center", fontsize=8)

    ax = axes[1, 1]
    by_split = [prices.loc[joined["split"].eq(name)].to_numpy() for name in split_order]
    ax.boxplot(by_split, tick_labels=split_order, showfliers=True)
    ax.set_yscale("log")
    ax.set_title("Price distribution across saved split")
    ax.set_ylabel("Advertised nightly price (dataset units; log scale)")
    ax.grid(axis="y", alpha=0.25)

    table_ax.set_axis_off()
    table_columns = [
        "id", "neighbourhood_fixed", TARGET_COLUMN, "room_type", "accommodates",
        "bedrooms", "review_scores_rating", "is_superhost",
    ]
    preview = joined[table_columns].head(5).copy()
    table_rows = []
    for row in preview.itertuples(index=False, name=None):
        values = []
        for column, value in zip(table_columns, row):
            if pd.isna(value):
                values.append("—")
            elif column == TARGET_COLUMN:
                values.append(f"{float(value):,.2f}")
            elif column == "review_scores_rating":
                values.append(f"{float(value):.2f}")
            elif column in {"accommodates", "bedrooms", "is_superhost"}:
                values.append(str(int(value)))
            else:
                values.append(str(value))
        table_rows.append(values)
    column_labels = [
        "Listing ID", "Neighborhood", "Price", "Room type", "Guests",
        "Bedrooms", "Rating", "Superhost",
    ]
    table_ax.set_title(
        "Modeling table preview — first 5 source-order rows, 8 of 21 columns",
        loc="left",
        fontsize=11,
        pad=8,
    )
    table = table_ax.table(
        cellText=table_rows,
        colLabels=column_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row_index, _), cell in table.get_celld().items():
        if row_index == 0:
            cell.set_facecolor("#DCEAF7")
            cell.set_text_props(weight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#F4F7FA")

    fig.text(
        0.5,
        0.008,
        "Inside Airbnb Riga snapshot labeled 2026-09-25. Prices are dataset units, not currency-verified. "
        "Log axes show the full positive-price range; neighborhood chart uses n ≥ 20.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved overview figure: %s", output_path)
    return output_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    model = load_model_table()
    split = load_split()
    make_overview(model, split)


if __name__ == "__main__":
    main()
