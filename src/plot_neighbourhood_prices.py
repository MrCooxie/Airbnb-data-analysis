"""Map Riga neighborhood median advertised prices from existing project data.

Run from the repository root with: python -m src.plot_neighbourhood_prices
Uses the Task 01 modeling table and Inside Airbnb neighborhood GeoJSON; it does
not train models or write to the raw/processed source data.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Polygon
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd

from src.data_utils import load_model_table
from src.explore_data import _labels
from src.project_config import DATASET_SNAPSHOT, RESULTS_DIR, ROOT, TARGET_COLUMN

MIN_LISTINGS = 20
MAP_CMAP = LinearSegmentedColormap.from_list("riga_price_teal", ["#e6f4f3", "#2f8f8a"])
GEOJSON_CANDIDATES = (
    ROOT / "data" / "raw" / "neighbourhoods.geojson",
    ROOT / "data" / "raw" / "neighbourhoods(2).geojson",
)


def _find_geojson(path: Path | None = None) -> Path:
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Neighborhood GeoJSON not found: {path}")
        return path
    for candidate in GEOJSON_CANDIDATES:
        if candidate.is_file():
            return candidate
    expected = " or ".join(str(path.relative_to(ROOT)) for path in GEOJSON_CANDIDATES)
    raise FileNotFoundError(
        f"Missing Riga neighborhood boundaries. Add the Inside Airbnb GeoJSON at {expected}."
    )


def _normalized_name(value) -> str:
    if value is None or pd.isna(value):
        raise ValueError("Every neighborhood boundary must have a neighborhood name.")
    return str(_labels(pd.Series([value], dtype="object")).iloc[0])


def _polygons(feature: dict):
    geometry = feature.get("geometry") or {}
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if geometry_type == "Polygon":
        yield coordinates
    elif geometry_type == "MultiPolygon":
        yield from coordinates
    else:
        raise ValueError(f"Unsupported neighborhood geometry type: {geometry_type!r}")


def _validated_rings(polygon_coordinates, name: str):
    if not isinstance(polygon_coordinates, list) or not polygon_coordinates:
        raise ValueError(f"Neighborhood {name!r} has no polygon rings.")
    for ring in polygon_coordinates:
        points = np.asarray(ring, dtype=float)
        if points.ndim != 2 or points.shape[1] < 2 or len(points) < 4:
            raise ValueError(f"Neighborhood {name!r} contains a malformed polygon ring.")
        points = points[:, :2]
        if not np.isfinite(points).all():
            raise ValueError(f"Neighborhood {name!r} contains non-finite coordinates.")
        if ((points[:, 0] < -180) | (points[:, 0] > 180)).any() or ((points[:, 1] < -90) | (points[:, 1] > 90)).any():
            raise ValueError(f"Neighborhood {name!r} contains out-of-range lon/lat coordinates.")
        yield points


def _ring_centroid(ring: np.ndarray) -> tuple[np.ndarray, float]:
    """Return planar lon/lat centroid and area of one closed exterior ring."""
    x, y = ring[:, 0], ring[:, 1]
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    cross = x * next_y - next_x * y
    twice_area = float(cross.sum())
    if abs(twice_area) < 1e-14:
        return ring.mean(axis=0), 0.0
    centroid = np.array([
        ((x + next_x) * cross).sum() / (3.0 * twice_area),
        ((y + next_y) * cross).sum() / (3.0 * twice_area),
    ])
    return centroid, abs(twice_area) / 2.0


def _feature_anchor(feature: dict, name: str) -> tuple[float, float]:
    """Use centroid of largest polygon part as a stable rank-marker anchor."""
    parts = []
    for polygon in _polygons(feature):
        rings = list(_validated_rings(polygon, name))
        if rings:
            centroid, area = _ring_centroid(rings[0])
            parts.append((area, centroid))
    if not parts:
        raise ValueError(f"Neighborhood {name!r} has no exterior polygon for its rank marker.")
    anchor = max(parts, key=lambda item: item[0])[1]
    return float(anchor[0]), float(anchor[1])


def load_neighborhood_summary(geojson_path: Path | None = None) -> tuple[dict, pd.DataFrame, Path]:
    """Join normalized GeoJSON neighborhood labels to median prices and counts."""
    path = _find_geojson(geojson_path)
    try:
        geojson = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read valid GeoJSON from {path}: {exc}") from exc
    features = geojson.get("features")
    if geojson.get("type") != "FeatureCollection" or not isinstance(features, list) or not features:
        raise ValueError("Neighborhood boundary file must be a nonempty GeoJSON FeatureCollection.")

    feature_names = []
    coordinate_pairs = []
    for feature in features:
        properties = feature.get("properties") or {}
        name = _normalized_name(properties.get("neighbourhood"))
        feature_names.append(name)
        for polygon in _polygons(feature):
            for ring in _validated_rings(polygon, name):
                coordinate_pairs.append(ring)
    unique_names = list(dict.fromkeys(feature_names))

    table = load_model_table()
    model_names = _labels(table["neighbourhood_fixed"].astype("object")).astype(str)
    unmatched = set(model_names) - set(unique_names)
    if unmatched:
        raise ValueError(
            "Some modeling-table neighborhoods have no GeoJSON boundary after label normalization: "
            + ", ".join(sorted(unmatched)[:10])
        )
    prices = pd.to_numeric(table[TARGET_COLUMN], errors="coerce")
    if prices.isna().any() or not np.isfinite(prices.to_numpy(dtype=float)).all() or (prices <= 0).any():
        raise ValueError("Neighborhood medians require finite, positive advertised prices.")
    grouped = pd.DataFrame({"neighbourhood": model_names, "price_numeric": prices}).groupby(
        "neighbourhood", sort=False
    )["price_numeric"].agg(n="size", median_price="median")
    summary = pd.DataFrame({"neighbourhood": unique_names}).merge(
        grouped, left_on="neighbourhood", right_index=True, how="left", validate="one_to_one"
    )
    summary["n"] = summary["n"].fillna(0).astype(int)
    summary["eligible_for_map"] = summary["n"].ge(MIN_LISTINGS)
    summary["median_price"] = pd.to_numeric(summary["median_price"], errors="coerce")
    if not summary["eligible_for_map"].any():
        raise ValueError(f"No neighborhood meets the minimum listing count n>={MIN_LISTINGS}.")
    summary["map_rank"] = pd.Series(pd.NA, index=summary.index, dtype="Int64")
    ranked_indices = summary.loc[summary["eligible_for_map"]].sort_values(
        ["median_price", "neighbourhood"], ascending=[False, True], kind="stable"
    ).index
    summary.loc[ranked_indices, "map_rank"] = np.arange(1, len(ranked_indices) + 1)
    summary = summary.sort_values(
        ["eligible_for_map", "median_price", "neighbourhood"],
        ascending=[False, True, True],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)
    geojson["_normalized_feature_names"] = feature_names
    geojson["_coordinate_pairs"] = coordinate_pairs
    return geojson, summary, path


def plot_neighborhood_prices(geojson: dict, summary: pd.DataFrame, path: Path) -> None:
    """Render polygon choropleth with a named median-price ranking beside it."""
    eligible = summary.loc[summary["eligible_for_map"]].copy()
    low, high = float(eligible["median_price"].min()), float(eligible["median_price"].max())
    if low == high:
        high = low + 1.0
    norm = Normalize(vmin=low, vmax=high)
    cmap = MAP_CMAP
    price_by_name = summary.set_index("neighbourhood").to_dict(orient="index")
    feature_names = geojson["_normalized_feature_names"]
    all_points = np.concatenate(geojson["_coordinate_pairs"], axis=0)
    center_latitude = float(all_points[:, 1].mean())

    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.3), wspace=0.38)
    ax_map = fig.add_subplot(grid[0, 0])
    ax_rank = fig.add_subplot(grid[0, 1])
    for feature, name in zip(geojson["features"], feature_names):
        row = price_by_name[name]
        color = cmap(norm(float(row["median_price"]))) if row["eligible_for_map"] else "#E5E7EB"
        for polygon in _polygons(feature):
            rings = list(_validated_rings(polygon, name))
            if not rings:
                continue
            ax_map.add_patch(Polygon(
                rings[0], closed=True, facecolor=color, edgecolor="white",
                linewidth=0.45, joinstyle="round", zorder=1,
            ))
            # Render any interior rings as unfilled areas rather than price-colored listings.
            for hole in rings[1:]:
                ax_map.add_patch(Polygon(
                    hole, closed=True, facecolor="white", edgecolor="white",
                    linewidth=0.25, zorder=2,
                ))
        if row["eligible_for_map"]:
            marker_lon, marker_lat = _feature_anchor(feature, name)
            rank_text = f"{int(row['map_rank']):02d}"
            ax_map.annotate(
                rank_text,
                xy=(marker_lon, marker_lat),
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold",
                color="#1D2939",
                bbox={
                    "boxstyle": "circle,pad=0.22",
                    "facecolor": "white",
                    "edgecolor": "#344054",
                    "linewidth": 0.7,
                    "alpha": 0.96,
                },
                zorder=5,
            )
    longitude_padding = (all_points[:, 0].max() - all_points[:, 0].min()) * 0.025
    latitude_padding = (all_points[:, 1].max() - all_points[:, 1].min()) * 0.025
    ax_map.set_xlim(all_points[:, 0].min() - longitude_padding, all_points[:, 0].max() + longitude_padding)
    ax_map.set_ylim(all_points[:, 1].min() - latitude_padding, all_points[:, 1].max() + latitude_padding)
    ax_map.set_aspect(1.0 / np.cos(np.radians(center_latitude)), adjustable="box")
    ax_map.set_xlabel("Longitude (°E)")
    ax_map.set_ylabel("Latitude (°N)")
    ax_map.set_title("Map ranks match numbered list", fontsize=12)
    ax_map.tick_params(labelsize=8)
    ax_map.grid(alpha=0.15, linewidth=0.5)
    ax_map.legend(
        handles=[Patch(facecolor="#E5E7EB", edgecolor="white", label=f"Fewer than {MIN_LISTINGS} listings or no listings")],
        loc="lower left",
        fontsize=8,
        frameon=True,
    )
    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=ax_map,
        orientation="horizontal",
        fraction=0.075,
        pad=0.09,
    )
    colorbar.set_label("Median advertised price (dataset units)", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)

    # barh places its first row at the bottom, so reverse rank here; visual top-to-bottom is rank 01 onward.
    ranked = eligible.sort_values("map_rank", ascending=False, kind="stable").reset_index(drop=True)
    positions = np.arange(len(ranked))
    bar_colors = [cmap(norm(value)) for value in ranked["median_price"]]
    ax_rank.barh(positions, ranked["median_price"], color=bar_colors, height=0.72)
    ax_rank.set_yticks(
        positions,
        [f"{int(rank):02d}. {name}" for rank, name in zip(ranked["map_rank"], ranked["neighbourhood"])],
    )
    ax_rank.tick_params(axis="y", labelsize=8.5)
    ax_rank.tick_params(axis="x", labelsize=8.5)
    ax_rank.set_xlim(0, float(ranked["median_price"].max()) * 1.4)
    for position, row in enumerate(ranked.itertuples(index=False)):
        ax_rank.text(
            float(row.median_price) + 1.0,
            position,
            f"{row.median_price:.1f}  (n={row.n})",
            va="center",
            fontsize=8.5,
        )
    ax_rank.set_xlabel("Median advertised nightly price\n(dataset price units)", fontsize=9)
    ax_rank.set_title(f"Median prices by rank (n≥{MIN_LISTINGS})", fontsize=12)
    ax_rank.grid(axis="x", alpha=0.2)
    ax_rank.set_axisbelow(True)

    fig.suptitle("Median advertised nightly prices by Riga neighborhood", fontsize=15)
    fig.text(
        0.05,
        0.015,
        f"01 = highest median among neighborhoods with n≥{MIN_LISTINGS}; map ranks match bars · "
        f"gray = n<{MIN_LISTINGS} or no listings · Inside Airbnb Riga, snapshot {DATASET_SNAPSHOT} · "
        "unadjusted medians; currency is unverified.",
        ha="left",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def create_neighborhood_map(output_dir: Path = RESULTS_DIR, geojson_path: Path | None = None):
    """Build and save the map and its small aggregate source table."""
    geojson, summary, source_path = load_neighborhood_summary(geojson_path)
    output_dir = Path(output_dir)
    figure_path = output_dir / "figures" / "neighbourhood_price_choropleth.png"
    summary_path = output_dir / "neighbourhood_price_map_summary.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, float_format="%.12g")
    plot_neighborhood_prices(geojson, summary, figure_path)
    eligible = summary.loc[summary["eligible_for_map"]]
    lowest = eligible.loc[eligible["median_price"].idxmin()]
    highest = eligible.loc[eligible["median_price"].idxmax()]
    try:
        source_label = str(source_path.resolve().relative_to(ROOT))
    except ValueError:
        source_label = str(source_path)
    try:
        figure_label = str(figure_path.resolve().relative_to(ROOT))
        summary_label = str(summary_path.resolve().relative_to(ROOT))
    except ValueError:
        figure_label, summary_label = str(figure_path), str(summary_path)
    print(f"Boundary source: {source_label}")
    print(f"Mapped {len(eligible)} neighborhoods with n>={MIN_LISTINGS} from {summary.n.sum()} listings.")
    print(
        f"Median range among mapped neighborhoods: {lowest.neighbourhood} "
        f"({lowest.median_price:.2f}, n={lowest.n}) to {highest.neighbourhood} "
        f"({highest.median_price:.2f}, n={highest.n}) dataset units."
    )
    print(f"Wrote {figure_label} and {summary_label}")
    return summary, figure_path, summary_path


def main() -> None:
    create_neighborhood_map()


if __name__ == "__main__":
    main()
