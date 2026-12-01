"""Shared paths and data-contract constants for the Riga analysis."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_LISTINGS_PATH = ROOT / "data" / "raw" / "listings.csv.gz"
LEGACY_RAW_LISTINGS_PATH = ROOT / "listings.csv.gz"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEANED_LISTINGS_PATH = PROCESSED_DIR / "listings_cleaned.csv.gz"
MODELING_TABLE_PATH = PROCESSED_DIR / "modeling_table.csv.gz"
RESULTS_DIR = ROOT / "results"
SPLITS_PATH = RESULTS_DIR / "splits.csv"
SPLIT_DIAGNOSTICS_PATH = RESULTS_DIR / "split_diagnostics.csv"

SEED = 42
TEST_SIZE = 0.2
DATASET_SNAPSHOT = "2026-09-25"

METADATA_COLUMNS = ["id", "host_id", "neighbourhood_fixed"]
TARGET_COLUMN = "price_numeric"
CORE_FEATURES = [
    "latitude",
    "longitude",
    "room_type",
    "accommodates",
    "bedrooms",
    "review_scores_rating",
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
MODELING_COLUMNS = METADATA_COLUMNS + [TARGET_COLUMN] + CORE_FEATURES
SPLIT_COLUMNS = ["id", "split"]
DIAGNOSTIC_COLUMNS = [
    "split",
    "n",
    "median_price",
    "max_price",
    "mean_price",
    "n_over_500",
    "extreme_price_imbalance",
]
