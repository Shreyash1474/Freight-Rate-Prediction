import numpy as np
import pandas as pd
import pytest

from src.features import (
    FEATURE_GROUPS,
    FreightFeatureBuilder,
)


@pytest.fixture
def shipments():
    return pd.DataFrame(
        {
            "load_id": ["A", "B", "C"],
            "pickup": ["City A", "City B", "City A"],
            "delivery": ["City B", "City C", "City C"],
            "distance": [100.0, 400.0, 900.0],
            "weight": [10000.0, 30000.0, np.nan],
            "equipment": ["Dry Van", "Flatbed", "Reefer"],
            "date": pd.to_datetime(
                [
                    "2025-01-06",
                    "2025-01-07",
                    "2025-01-12",
                ]
            ),
            "posted_rate": [300.0, 900.0, 1900.0],
        }
    )


@pytest.mark.parametrize(
    "feature_set,expected_columns",
    [
        ("core", 3),
        ("nonlinear", 5),
        ("interactions", 9),
        ("calendar", 12),
        ("locations", 14),
    ],
)
def test_feature_dimensions(
    shipments,
    feature_set,
    expected_columns,
):
    builder = FreightFeatureBuilder(feature_set)
    features = builder.fit_transform(shipments)

    assert features.shape == (
        len(shipments),
        expected_columns,
    )


def test_training_only_weight_imputation(shipments):
    builder = FreightFeatureBuilder("core")
    builder.fit(shipments)

    evaluation = shipments.copy()
    evaluation["weight"] = [45000.0, 45000.0, np.nan]

    features = builder.transform(evaluation)

    assert builder.weight_median_ == pytest.approx(20000)
    assert features.loc[2, "weight"] == pytest.approx(20000)


def test_nonlinear_distance_features(shipments):
    builder = FreightFeatureBuilder("nonlinear")
    features = builder.fit_transform(shipments)

    np.testing.assert_allclose(
        features["log_distance"],
        np.log1p(shipments["distance"]),
    )

    np.testing.assert_allclose(
        features["sqrt_distance"],
        [10.0, 20.0, 30.0],
    )


def test_equipment_interactions(shipments):
    builder = FreightFeatureBuilder("interactions")
    features = builder.fit_transform(shipments)

    np.testing.assert_allclose(
        features["distance_flatbed"],
        [0, 400, 0],
    )

    np.testing.assert_allclose(
        features["distance_reefer"],
        [0, 0, 900],
    )


def test_weight_distance_interaction(shipments):
    builder = FreightFeatureBuilder("interactions")
    features = builder.fit_transform(shipments)

    np.testing.assert_allclose(
        features["distance_weight"],
        [0.1, 1.2, 1.8],
    )


def test_missing_weight_indicator(shipments):
    builder = FreightFeatureBuilder("interactions")
    features = builder.fit_transform(shipments)

    assert features["weight_missing"].tolist() == [0, 0, 1]
    assert features["weight"].notna().all()


def test_weekend_indicator(shipments):
    builder = FreightFeatureBuilder("calendar")
    features = builder.fit_transform(shipments)

    assert features["is_weekend"].tolist() == [0, 0, 1]


def test_weekly_cyclical_features(shipments):
    builder = FreightFeatureBuilder("calendar")
    original = builder.fit_transform(shipments)

    future = shipments.assign(date=shipments["date"] + pd.Timedelta(days=7))

    transformed = builder.transform(future)

    columns = ["weekday_sin", "weekday_cos", "is_weekend"]

    np.testing.assert_allclose(
        original[columns],
        transformed[columns],
    )


@pytest.mark.parametrize("feature_set", list(FEATURE_GROUPS))
def test_target_and_id_exclusion(shipments, feature_set):
    builder = FreightFeatureBuilder(feature_set)
    original = builder.fit_transform(shipments)

    modified = shipments.assign(
        posted_rate=999999.0,
        load_id="unrelated-id",
        rate_per_mile=999.0,
    )

    transformed = builder.transform(modified)

    pd.testing.assert_frame_equal(original, transformed)

    assert "posted_rate" not in transformed.columns
    assert "load_id" not in transformed.columns
    assert "rate_per_mile" not in transformed.columns


def test_feature_builder_does_not_mutate_input(shipments):
    original = shipments.copy(deep=True)

    FreightFeatureBuilder("locations").fit_transform(shipments)

    pd.testing.assert_frame_equal(shipments, original)


def test_unknown_feature_configuration(shipments):
    with pytest.raises(ValueError):
        FreightFeatureBuilder("invalid").fit(shipments)


def test_entirely_missing_training_weights(shipments):
    shipments["weight"] = np.nan

    with pytest.raises(ValueError):
        FreightFeatureBuilder("core").fit(shipments)
