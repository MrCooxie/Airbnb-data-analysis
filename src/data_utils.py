"""Contract-aware data loading helpers for downstream analysis tasks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.project_config import (
    CORE_FEATURES,
    MODELING_COLUMNS,
    MODELING_TABLE_PATH,
    SPLIT_COLUMNS,
    SPLITS_PATH,
    TARGET_COLUMN,
)


def get_core_features() -> list[str]:
    return list(CORE_FEATURES)


def load_model_table(path=MODELING_TABLE_PATH) -> pd.DataFrame:
    """Load modeling table and enforce the shared 21-column contract."""
    frame = pd.read_csv(path, dtype={"id": "string", "host_id": "string"})
    if frame.columns.tolist() != MODELING_COLUMNS:
        raise ValueError(
            "Model table columns do not match contract. Expected "
            f"{MODELING_COLUMNS}; got {frame.columns.tolist()}"
        )
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError("Model table must have nonmissing, unique listing IDs.")
    price = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    if price.isna().any() or not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("Model table target must be finite and strictly positive.")
    frame[TARGET_COLUMN] = price.astype(float)
    return frame


def load_split(path=SPLITS_PATH) -> pd.DataFrame:
    """Load and validate unique train/test membership."""
    split = pd.read_csv(path, dtype={"id": "string"})
    if split.columns.tolist() != SPLIT_COLUMNS:
        raise ValueError(f"Split columns must be exactly {SPLIT_COLUMNS}.")
    if split["id"].isna().any() or split["id"].duplicated().any():
        raise ValueError("Split IDs must be nonmissing and unique.")
    if split["split"].isna().any() or not set(split["split"]).issubset({"train", "test"}):
        raise ValueError("Split labels must be train or test.")
    if set(split["split"]) != {"train", "test"}:
        raise ValueError("Split must contain both train and test rows.")
    return split


def get_train_test(model_table=None, split=None):
    """Return X/y and metadata aligned by ID, preserving model-table order."""
    model_table = load_model_table() if model_table is None else model_table.copy()
    split = load_split() if split is None else split.copy()
    if model_table["id"].duplicated().any() or split["id"].duplicated().any():
        raise ValueError("Cannot align tables with duplicate IDs.")
    table_ids, split_ids = set(model_table["id"]), set(split["id"])
    if table_ids != split_ids:
        raise ValueError(
            f"Split/model ID mismatch: {len(table_ids - split_ids)} missing split IDs, "
            f"{len(split_ids - table_ids)} unexpected split IDs."
        )
    aligned = model_table.merge(split, on="id", how="left", validate="one_to_one", sort=False)
    if aligned["split"].isna().any():
        raise ValueError("Some model rows have no split membership.")
    train = aligned.loc[aligned["split"].eq("train")]
    test = aligned.loc[aligned["split"].eq("test")]
    metadata_columns = ["id", "host_id", "neighbourhood_fixed"]
    return (
        train[CORE_FEATURES].copy(),
        test[CORE_FEATURES].copy(),
        train[TARGET_COLUMN].copy(),
        test[TARGET_COLUMN].copy(),
        train[metadata_columns].copy(),
        test[metadata_columns].copy(),
    )
