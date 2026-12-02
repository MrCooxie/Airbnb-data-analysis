from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_utils import get_train_test, load_model_table, load_split
from src.prepare_data import (
    AMENITY_PATTERNS,
    build_split,
    parse_price,
    prepare_frames,
    run_pipeline,
)
from src.project_config import (
    CORE_FEATURES,
    DIAGNOSTIC_COLUMNS,
    MODELING_COLUMNS,
    MODELING_TABLE_PATH,
    SPLIT_COLUMNS,
    SPLIT_DIAGNOSTICS_PATH,
    SPLITS_PATH,
)


def _sample_raw() -> pd.DataFrame:
    rows = [
        {
            "id": str(i),
            "host_id": str(100 + i),
            "price": price,
            "neighbourhood_cleansed": "R\u012bgas centrs",
            "latitude": "56.95",
            "longitude": "24.10",
            "room_type": "Entire home/apt",
            "accommodates": "2",
            "bedrooms": "1" if i else "",
            "review_scores_rating": "4.8" if i else "",
            "amenities": amenities,
            "host_is_superhost": host,
            "bathrooms": "",
        }
        for i, (price, amenities, host) in enumerate([
            ("$35.00", '["Kitchen", "Free parking on premises", "Hot tub"]', "t"),
            ("$1,234.50", '["Washer", "Dishwasher", "Balcony", "Elevator"]', "f"),
            ("$70.00", "not json", "unknown"),
            ("$0.00", "[]", "f"),
            ("$58,412.00", '["Air conditioning", "Dedicated workspace", "Sauna"]', "t"),
        ])
    ]
    return pd.DataFrame(rows)


def test_parse_price_is_numeric_without_currency_conversion():
    assert parse_price("$1,234.50") == 1234.5
    assert parse_price("35.00") == 35.0
    assert np.isnan(parse_price(""))
    assert np.isnan(parse_price("not available"))


def test_prepare_frames_filters_only_invalid_targets_and_preserves_feature_missingness():
    cleaned, model, audit = prepare_frames(_sample_raw())
    assert model.columns.tolist() == MODELING_COLUMNS
    assert model["id"].tolist() == ["0", "1", "2", "4"]
    assert model["bedrooms"].isna().sum() == 1
    assert model["review_scores_rating"].isna().sum() == 1
    assert model.loc[0, "has_kitchen"] == 1
    assert model.loc[0, "has_free_parking"] == 1
    assert model.loc[0, "has_hot_tub"] == 1
    assert model.loc[1, "has_washer"] == model.loc[1, "has_dishwasher"] == 1
    assert model.loc[1, "has_balcony_or_patio"] == model.loc[1, "has_elevator"] == 1
    assert model.iloc[2][[c for c in CORE_FEATURES if c.startswith("has_")]].sum() == 0
    assert model.iloc[3]["has_air_conditioning"] == 1
    assert model.iloc[3]["has_workspace"] == model.iloc[3]["has_sauna"] == 1
    assert model["is_superhost"].isna().sum() == 1
    assert model["is_superhost"].dropna().tolist() == [1, 0, 1]
    assert audit["missing_or_invalid_price_rows_removed"] == 1
    assert audit["malformed_amenities_retained"] == 1
    assert set(AMENITY_PATTERNS).issubset(model.columns)


def test_build_split_is_repeatable_complete_and_diagnostic():
    _, model, _ = prepare_frames(_sample_raw())
    first, diagnostics = build_split(model)
    second, _ = build_split(model)
    pd.testing.assert_frame_equal(first, second)
    assert first.columns.tolist() == SPLIT_COLUMNS
    assert first["id"].is_unique and len(first) == len(model)
    assert diagnostics.columns.tolist() == DIAGNOSTIC_COLUMNS
    assert diagnostics["n"].sum() == len(model)


def test_real_source_pipeline_and_saved_artifacts_reload_correctly():
    summary = run_pipeline()
    assert summary["raw_shape_observed"] == [3420, 90]
    assert summary["retained_rows"] == 2885

    model = load_model_table()
    split = load_split()
    raw = pd.read_csv(
        "data/raw/listings.csv.gz", dtype={"id": "string", "host_id": "string"}, low_memory=False
    )
    expected_cleaned, expected_model, _ = prepare_frames(raw)
    assert model.columns.tolist() == MODELING_COLUMNS
    assert model.shape == (2885, 21)
    assert model["id"].dtype.name.startswith("string")
    assert model["id"].is_unique
    assert np.isfinite(model["price_numeric"]).all()
    assert (model["price_numeric"] > 0).all()
    assert model["bedrooms"].isna().sum() == 3
    assert model["review_scores_rating"].isna().sum() == 182
    for col in [c for c in CORE_FEATURES if c.startswith("has_")]:
        assert set(model[col].dropna().unique()).issubset({0, 1})
    assert set(model["is_superhost"].dropna().unique()).issubset({0, 1})
    assert split.columns.tolist() == SPLIT_COLUMNS
    assert len(split) == 2885 and split["id"].is_unique
    assert split["split"].value_counts().to_dict() == {"train": 2308, "test": 577}
    assert set(split["id"]) == set(model["id"])

    train_x, test_x, train_y, test_y, train_meta, test_meta = get_train_test(model, split)
    assert list(train_x.columns) == CORE_FEATURES
    assert train_x.shape[0] == train_y.size == train_meta.shape[0] == 2308
    assert test_x.shape[0] == test_y.size == test_meta.shape[0] == 577
    assert not {"id", "host_id", "price_numeric"}.intersection(train_x.columns)

    cleaned = pd.read_csv("data/processed/listings_cleaned.csv.gz", dtype={"id": "string", "host_id": "string"})
    reread = pd.read_csv(MODELING_TABLE_PATH, dtype={"id": "string", "host_id": "string"})
    diagnostics = pd.read_csv(SPLIT_DIAGNOSTICS_PATH)
    saved_split = pd.read_csv(SPLITS_PATH, dtype={"id": "string"})
    assert cleaned.shape == (2885, 92)
    assert cleaned["id"].tolist() == expected_cleaned["id"].tolist()
    assert cleaned["id"].dtype.name.startswith("string")
    assert np.allclose(cleaned["price_numeric"], expected_cleaned["price_numeric"])
    assert reread.shape == model.shape
    assert reread["id"].tolist() == model["id"].tolist()
    assert reread["id"].tolist() == expected_model["id"].tolist()
    assert np.allclose(reread["price_numeric"], model["price_numeric"])
    assert np.allclose(reread["price_numeric"], expected_model["price_numeric"])
    assert saved_split["id"].tolist() == model["id"].tolist()
    assert diagnostics.columns.tolist() == DIAGNOSTIC_COLUMNS
    assert diagnostics["max_price"].max() == 58412.0


def test_loader_rejects_bad_schema(tmp_path: Path):
    path = tmp_path / "bad.csv.gz"
    pd.DataFrame({"id": ["1"], "price_numeric": [3.0]}).to_csv(path, index=False, compression="gzip")
    with pytest.raises(ValueError, match="columns do not match contract"):
        load_model_table(path)
