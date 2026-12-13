import numpy as np
import pandas as pd
import pytest

from src.extended_features import (
    COORDINATES,
    ExtendedFeatureBuilder,
)


@pytest.fixture
def shipments():
    return pd.DataFrame(
        {
            "pickup": ["City A", "City B", "City A"],
            "delivery": ["City B", "City C", "City C"],
            "pickup_lat": [35.0, 40.0, 35.0],
            "pickup_lon": [-85.0, -90.0, -85.0],
            "delivery_lat": [40.0, 45.0, 45.0],
            "delivery_lon": [-90.0, -95.0, -95.0],
            "distance": [500.0, 600.0, 1000.0],
            "equipment": ["Dry Van", "Flatbed", "Reefer"],
            "weight": [30000.0, 35000.0, 40000.0],
            "date": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                ]
            ),
            "market_index": [0.8, 1.0, 1.2],
            "quote_signal": [1.5, 2.0, 2.5],
        }
    )


def test_geographic_feature_dimensions(shipments):
    builder = ExtendedFeatureBuilder("calendar_geo")
    features = builder.fit_transform(shipments)

    assert features.shape == (3, 16)


def test_known_city_coordinate_lookup(shipments):
    builder = ExtendedFeatureBuilder("calendar_geo")
    builder.fit(shipments)

    evaluation = shipments.drop(columns=COORDINATES)

    features = builder.transform(evaluation)

    np.testing.assert_allclose(
        features[COORDINATES],
        shipments[COORDINATES],
    )


def test_unknown_city_with_supplied_coordinates(shipments):
    builder = ExtendedFeatureBuilder("calendar_geo")
    builder.fit(shipments)

    evaluation = shipments.iloc[[0]].copy()

    evaluation["pickup"] = "Unseen City"
    evaluation["pickup_lat"] = 30.0
    evaluation["pickup_lon"] = -100.0

    features = builder.transform(evaluation)

    assert features["pickup_lat"].iloc[0] == 30.0
    assert features["pickup_lon"].iloc[0] == -100.0


def test_unknown_city_without_coordinates(shipments):
    builder = ExtendedFeatureBuilder("calendar_geo")
    builder.fit(shipments)

    evaluation = shipments.iloc[[0]].drop(columns=COORDINATES).copy()

    evaluation["pickup"] = "Unseen Origin"
    evaluation["delivery"] = "Unseen Destination"

    features = builder.transform(evaluation)

    np.testing.assert_allclose(
        features[COORDINATES].iloc[0],
        shipments[COORDINATES].median(),
    )


def test_coordinate_lookup_uses_training_only(shipments):
    builder = ExtendedFeatureBuilder("calendar_geo")
    builder.fit(shipments)

    original = builder.city_coordinates_.copy(deep=True)

    evaluation = shipments.copy()
    evaluation["pickup_lat"] = 10.0

    builder.transform(evaluation)

    pd.testing.assert_frame_equal(
        builder.city_coordinates_,
        original,
    )


@pytest.mark.parametrize(
    "configuration,signal,median",
    [
        ("calendar_market", "market_index", 1.0),
        ("calendar_quote", "quote_signal", 2.0),
    ],
)
def test_missing_signal_handling(
    shipments,
    configuration,
    signal,
    median,
):
    builder = ExtendedFeatureBuilder(configuration)
    builder.fit(shipments)

    evaluation = shipments.drop(columns=[signal])

    features = builder.transform(evaluation)

    assert features[signal].tolist() == [median] * 3
    assert features[f"{signal}_missing"].tolist() == [1] * 3


def test_present_market_signal_preserved(shipments):
    builder = ExtendedFeatureBuilder("calendar_market")
    features = builder.fit_transform(shipments)

    np.testing.assert_allclose(
        features["market_index"],
        shipments["market_index"],
    )

    assert features["market_index_missing"].sum() == 0


def test_geographic_builder_does_not_mutate_input(shipments):
    original = shipments.copy(deep=True)

    ExtendedFeatureBuilder("calendar_geo").fit_transform(shipments)

    pd.testing.assert_frame_equal(shipments, original)


def test_invalid_extended_configuration(shipments):
    with pytest.raises(ValueError):
        ExtendedFeatureBuilder("invalid").fit(shipments)
