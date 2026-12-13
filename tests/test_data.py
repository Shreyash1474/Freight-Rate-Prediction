import numpy as np
import pandas as pd
import pytest

from src.data import clean_data, load_data


@pytest.fixture
def shipments():
    return pd.DataFrame(
        {
            "load_id": ["A", "B", "C", "D"],
            "pickup": ["Lexington"] * 4,
            "delivery": ["Fort Wayne"] * 4,
            "distance": [360.0] * 4,
            "equipment": ["Dry Van"] * 4,
            "weight": [32000.0, -28000.0, np.nan, 0.0],
            "date": ["2025-01-01"] * 4,
            "posted_rate": [800.0, 790.0, 820.0, 810.0],
        }
    )


def test_load_valid_data(tmp_path, shipments):
    path = tmp_path / "shipments.csv"
    shipments.to_csv(path, index=False)

    loaded = load_data(path)

    assert len(loaded) == 4
    assert pd.api.types.is_datetime64_any_dtype(loaded["date"])


def test_missing_required_column(tmp_path, shipments):
    path = tmp_path / "shipments.csv"
    shipments.drop(columns="distance").to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_data(path)


def test_duplicate_load_ids(tmp_path, shipments):
    path = tmp_path / "shipments.csv"
    shipments["load_id"] = ["A", "A", "C", "D"]
    shipments.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_data(path)


def test_missing_load_id(tmp_path, shipments):
    path = tmp_path / "shipments.csv"
    shipments.loc[0, "load_id"] = None
    shipments.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_data(path)


@pytest.mark.parametrize("value", [0, -100, np.nan, np.inf])
def test_invalid_target(tmp_path, shipments, value):
    path = tmp_path / "shipments.csv"
    shipments.loc[0, "posted_rate"] = value
    shipments.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_data(path)


def test_invalid_date(tmp_path, shipments):
    path = tmp_path / "shipments.csv"
    shipments.loc[0, "date"] = "invalid-date"
    shipments.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_data(path)


def test_empty_dataset(tmp_path, shipments):
    path = tmp_path / "shipments.csv"
    shipments.iloc[:0].to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_data(path)


def test_negative_weight_repair(shipments):
    cleaned = clean_data(shipments)

    assert cleaned.loc[1, "weight"] == 28000.0
    assert len(cleaned) == len(shipments)


def test_negative_weight_as_missing(shipments):
    cleaned = clean_data(
        shipments,
        repair_negative_weight=False,
    )

    assert pd.isna(cleaned.loc[1, "weight"])


def test_missing_and_zero_weight(shipments):
    cleaned = clean_data(shipments)

    assert pd.isna(cleaned.loc[2, "weight"])
    assert pd.isna(cleaned.loc[3, "weight"])


def test_infinite_weight(shipments):
    shipments.loc[0, "weight"] = np.inf

    cleaned = clean_data(shipments)

    assert pd.isna(cleaned.loc[0, "weight"])


@pytest.mark.parametrize("distance", [0, -1, np.nan, np.inf])
def test_invalid_distance(shipments, distance):
    shipments.loc[0, "distance"] = distance

    with pytest.raises(ValueError):
        clean_data(shipments)


def test_cleaning_does_not_mutate_input(shipments):
    original = shipments.copy(deep=True)

    clean_data(shipments)

    pd.testing.assert_frame_equal(shipments, original)
