"""Build prepared datasets. Run from repository root: python -m src.prepare_data."""

from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ftfy import fix_text
from sklearn.model_selection import train_test_split

from src.project_config import (
    CLEANED_LISTINGS_PATH,
    CORE_FEATURES,
    DIAGNOSTIC_COLUMNS,
    MODELING_COLUMNS,
    MODELING_TABLE_PATH,
    RAW_LISTINGS_PATH,
    LEGACY_RAW_LISTINGS_PATH,
    RESULTS_DIR,
    SEED,
    SPLIT_DIAGNOSTICS_PATH,
    SPLIT_COLUMNS,
    SPLITS_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)

LOGGER = logging.getLogger("prepare_data")
EXPECTED_RAW_SHAPE = (3420, 90)
EXPECTED_RETAINED = 2885

AMENITY_PATTERNS = {
    "has_kitchen": r"^(kitchen|kitchenette)$",
    "has_washer": r"\bwasher\b",
    "has_dishwasher": r"\bdishwasher\b",
    "has_air_conditioning": r"\bair conditioning\b",
    "has_free_parking": r"^free\b.*\bparking\b",
    "has_balcony_or_patio": r"\b(balcony|patio)\b",
    "has_elevator": r"\belevator\b",
    "has_workspace": r"\bworkspace\b",
    "has_sauna": r"\bsauna\b",
    "has_hot_tub": r"\bhot tub\b",
}


def locate_raw_file() -> Path:
    """Return canonical raw file, or supported legacy root-level copy."""
    for path in (RAW_LISTINGS_PATH, LEGACY_RAW_LISTINGS_PATH):
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Riga detailed listings snapshot not found. Expected "
        f"{RAW_LISTINGS_PATH} (or legacy {LEGACY_RAW_LISTINGS_PATH})."
    )


def parse_price(value: Any) -> float:
    """Parse a displayed price without converting or assuming currency."""
    if value is None or pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    # Source uses currency-marked decimal values; commas are grouping separators.
    normalized = text.replace(",", "")
    normalized = re.sub(r"[^0-9.\-+]", "", normalized)
    if not normalized or normalized in {".", "-", "+"}:
        return np.nan
    try:
        number = float(normalized)
    except ValueError:
        return np.nan
    return number if np.isfinite(number) else np.nan


def _amenity_list(value: Any) -> tuple[list[str], str | None]:
    if value is None or pd.isna(value) or not str(value).strip():
        return [], None
    text = str(value)
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return [], "malformed"
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        return [], "malformed"
    return parsed, None


def _fix_neighbourhood(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    text = str(value)
    return fix_text(text) if text else text


def _prepare_numeric_columns(frame: pd.DataFrame) -> None:
    for column in ("latitude", "longitude", "accommodates", "bedrooms", "review_scores_rating"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")


def prepare_frames(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return valid-price cleaned source, 21-column modeling table and audit."""
    required = {
        "id", "host_id", "price", "neighbourhood_cleansed", "latitude", "longitude",
        "room_type", "accommodates", "bedrooms", "review_scores_rating", "amenities",
        "host_is_superhost", "bathrooms",
    }
    missing_columns = sorted(required - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Raw listings missing required columns: {missing_columns}")

    raw_column_count = len(raw.columns)
    raw = raw.copy()
    raw["id"] = raw["id"].astype("string")
    raw["host_id"] = raw["host_id"].astype("string")
    raw[TARGET_COLUMN] = raw["price"].map(parse_price).astype("float64")
    price = raw[TARGET_COLUMN]
    valid_target = price.notna() & np.isfinite(price) & (price > 0)
    removed_target = int((~valid_target).sum())
    cleaned_source = raw.loc[valid_target].copy()  # preserves source order
    if cleaned_source.empty:
        raise ValueError("No valid positive finite prices found in source listings.")

    duplicate_ids = int(cleaned_source["id"].duplicated(keep=False).sum())
    if duplicate_ids:
        examples = cleaned_source.loc[cleaned_source["id"].duplicated(keep=False), "id"].head(5).tolist()
        raise ValueError(f"Duplicate IDs among retained listings ({duplicate_ids} rows); examples: {examples}")

    cleaned_source["neighbourhood_fixed"] = cleaned_source["neighbourhood_cleansed"].map(_fix_neighbourhood)
    cleaned = cleaned_source.copy()
    amenities: list[list[str]] = []
    malformed_amenities = 0
    for value in cleaned["amenities"]:
        parsed, issue = _amenity_list(value)
        amenities.append(parsed)
        malformed_amenities += issue == "malformed"
    if malformed_amenities:
        LOGGER.warning("Found %d malformed amenity values; treating flags as not listed.", malformed_amenities)

    for column, pattern in AMENITY_PATTERNS.items():
        regex = re.compile(pattern, flags=re.IGNORECASE)
        cleaned[column] = [
            int(any(regex.search(item.strip()) for item in items)) for items in amenities
        ]
    cleaned["is_superhost"] = cleaned["host_is_superhost"].map({"t": 1, "f": 0}).astype("Int64")
    _prepare_numeric_columns(cleaned)
    cleaned["accommodates"] = cleaned["accommodates"].astype("Int64")

    # Diagnostics are reports, not filters. Preserve questionable locations/values.
    location_outside_riga = int((
        ~cleaned["latitude"].between(56.7, 57.2) |
        ~cleaned["longitude"].between(23.7, 24.5)
    ).fillna(True).sum())
    rating_out_of_range = int((
        cleaned["review_scores_rating"].notna() &
        ~cleaned["review_scores_rating"].between(0, 5)
    ).sum())
    invalid_accommodates = int((cleaned["accommodates"].notna() & (cleaned["accommodates"] <= 0)).sum())
    audit: dict[str, Any] = {
        "raw_rows": len(raw),
        "raw_columns": raw_column_count,
        "missing_or_invalid_price_rows_removed": removed_target,
        "missing_price_rows": int(price.isna().sum()),
        "nonfinite_price_rows": int((price.notna() & ~np.isfinite(price)).sum()),
        "nonpositive_price_rows": int((price.notna() & (price <= 0)).sum()),
        "retained_rows": len(cleaned),
        "duplicate_id_rows_raw": int(raw["id"].duplicated(keep=False).sum()),
        "duplicate_id_rows_retained": duplicate_ids,
        "missing_bedrooms_retained": int(cleaned["bedrooms"].isna().sum()),
        "missing_ratings_retained": int(cleaned["review_scores_rating"].isna().sum()),
        "missing_bathrooms_raw": int(raw["bathrooms"].isna().sum()),
        "malformed_amenities_retained": int(malformed_amenities),
        "unexpected_superhost_codes_retained": int(cleaned["is_superhost"].isna().sum()),
        "location_outside_riga_bounds_retained": location_outside_riga,
        "rating_out_of_range_retained": rating_out_of_range,
        "nonpositive_accommodates_retained": invalid_accommodates,
        "n_over_500": int((cleaned[TARGET_COLUMN] > 500).sum()),
        "maximum_price": float(cleaned[TARGET_COLUMN].max()),
    }

    model = cleaned[MODELING_COLUMNS].copy()
    assert list(model.columns) == MODELING_COLUMNS
    assert len(model.columns) == 21
    assert model["id"].is_unique
    assert np.isfinite(model[TARGET_COLUMN]).all() and (model[TARGET_COLUMN] > 0).all()
    for column in ["is_superhost", *[x for x in CORE_FEATURES if x.startswith("has_")]]:
        if column == "is_superhost":
            assert model[column].dropna().isin([0, 1]).all()
        else:
            assert model[column].isin([0, 1]).all()
    return cleaned_source, model, audit


def build_split(model: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = model["id"].to_numpy()
    train_ids, test_ids = train_test_split(ids, test_size=TEST_SIZE, random_state=SEED)
    membership = dict.fromkeys(train_ids, "train")
    membership.update(dict.fromkeys(test_ids, "test"))
    split = pd.DataFrame({"id": model["id"], "split": model["id"].map(membership)})
    if split.columns.tolist() != SPLIT_COLUMNS or split["id"].duplicated().any():
        raise AssertionError("Invalid split membership schema or duplicate IDs.")
    if split["split"].isna().any() or set(split["split"]) != {"train", "test"}:
        raise AssertionError("Split does not cover every listing exactly once.")

    joined = model[["id", TARGET_COLUMN]].merge(split, on="id", validate="one_to_one")
    rows = []
    high_counts = {}
    for name in ("train", "test"):
        prices = joined.loc[joined["split"].eq(name), TARGET_COLUMN]
        high_counts[name] = int((prices > 500).sum())
        rows.append({
            "split": name,
            "n": int(prices.size),
            "median_price": float(prices.median()),
            "max_price": float(prices.max()),
            "mean_price": float(prices.mean()),
            "n_over_500": high_counts[name],
        })
    rates = {
        name: high_counts[name] / int((joined["split"] == name).sum())
        for name in ("train", "test")
    }
    extreme_imbalance = not np.isclose(rates["train"], rates["test"])
    diagnostics = pd.DataFrame(rows)
    diagnostics["extreme_price_imbalance"] = extreme_imbalance
    diagnostics = diagnostics[DIAGNOSTIC_COLUMNS]
    return split, diagnostics


def run_pipeline() -> dict[str, Any]:
    raw_path = locate_raw_file()
    LOGGER.info("Reading source: %s (%s bytes)", raw_path, raw_path.stat().st_size)
    raw = pd.read_csv(raw_path, dtype={"id": "string", "host_id": "string"}, low_memory=False)
    if raw.shape != EXPECTED_RAW_SHAPE:
        LOGGER.warning("Expected raw shape %s; observed %s. Proceeding with observed snapshot.", EXPECTED_RAW_SHAPE, raw.shape)
    cleaned, model, audit = prepare_frames(raw)
    if len(model) != EXPECTED_RETAINED:
        LOGGER.warning("Expected %d retained rows; observed %d.", EXPECTED_RETAINED, len(model))

    splits, diagnostics = build_split(model)
    CLEANED_LISTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gzip_options = {"method": "gzip", "mtime": 0}
    cleaned.to_csv(CLEANED_LISTINGS_PATH, index=False, compression=gzip_options)
    model.to_csv(MODELING_TABLE_PATH, index=False, compression=gzip_options)
    splits.to_csv(SPLITS_PATH, index=False)
    diagnostics.to_csv(SPLIT_DIAGNOSTICS_PATH, index=False)

    summary = {
        **audit,
        "source_path": str(raw_path),
        "cleaned_path": str(CLEANED_LISTINGS_PATH.relative_to(CLEANED_LISTINGS_PATH.parents[2])),
        "modeling_path": str(MODELING_TABLE_PATH.relative_to(MODELING_TABLE_PATH.parents[2])),
        "split_path": str(SPLITS_PATH.relative_to(SPLITS_PATH.parents[1])),
        "split_counts": splits["split"].value_counts().to_dict(),
        "raw_shape_expected": list(EXPECTED_RAW_SHAPE),
        "raw_shape_observed": list(raw.shape),
    }
    LOGGER.info("Preparation complete: %s", json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_pipeline()
    except Exception as exc:
        LOGGER.error("Data preparation failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
