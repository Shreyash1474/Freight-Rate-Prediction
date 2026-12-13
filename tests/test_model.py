import joblib
import numpy as np
import pandas as pd
import pytest

from src.final_model import fit_final_model, predict_rates
from src.refinement import REFINED_RAW_FEATURES


@pytest.fixture(scope="module")
def training_data():
    rng = np.random.default_rng(42)
    n = 120

    distance = rng.uniform(100, 2000, n)
    weight = rng.uniform(15000, 45000, n)
    market = rng.uniform(0.8, 1.3, n)

    equipment = rng.choice(
        ["Dry Van", "Flatbed", "Reefer"],
        size=n,
    )

    premium = np.select(
        [
            equipment == "Flatbed",
            equipment == "Reefer",
        ],
        [0.15, 0.25],
        default=0.0,
    )

    target = (
        120
        + distance * (1.8 + premium + 0.3 * market)
        + weight * 0.002
        + rng.normal(0, 20, n)
    )

    return pd.DataFrame(
        {
            "pickup": ["City A"] * n,
            "delivery": ["City B"] * n,
            "pickup_lat": [35.0] * n,
            "pickup_lon": [-85.0] * n,
            "delivery_lat": [40.0] * n,
            "delivery_lon": [-90.0] * n,
            "distance": distance,
            "weight": weight,
            "equipment": equipment,
            "market_index": market,
            "date": pd.date_range(
                "2025-01-01",
                periods=n,
                freq="D",
            ),
            "posted_rate": target,
        }
    )


@pytest.fixture(scope="module")
def model(training_data):
    return fit_final_model(training_data)


def test_model_predictions(model, training_data):
    predictions = predict_rates(model, training_data)

    assert predictions.shape == (len(training_data),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_missing_market_fallback(model, training_data):
    evaluation = training_data.assign(market_index=np.nan)

    predictions = predict_rates(model, evaluation)

    features = evaluation.reindex(columns=REFINED_RAW_FEATURES)

    baseline = np.maximum(
        model.base_.predict(features),
        0.01,
    )

    np.testing.assert_allclose(predictions, baseline)


def test_mixed_market_availability(model, training_data):
    evaluation = training_data.copy()

    evaluation.loc[
        evaluation.index[::2],
        "market_index",
    ] = np.nan

    predictions = predict_rates(model, evaluation)

    fallback = predict_rates(
        model,
        evaluation.assign(market_index=np.nan),
    )

    missing = evaluation["market_index"].isna().to_numpy()

    np.testing.assert_allclose(
        predictions[missing],
        fallback[missing],
    )


def test_market_correction_formula(model, training_data):
    features = training_data.reindex(columns=REFINED_RAW_FEATURES)

    baseline = model.base_.predict(features)

    correction = model.residual_model_.predict(model.residual_features(features))

    expected = np.maximum(
        baseline + correction * features["distance"].to_numpy(),
        0.01,
    )

    np.testing.assert_allclose(
        predict_rates(model, training_data),
        expected,
    )


def test_inference_without_market_and_coordinates(
    model,
    training_data,
):
    evaluation = training_data.drop(
        columns=[
            "market_index",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "posted_rate",
        ]
    )

    predictions = predict_rates(model, evaluation)

    expected = predict_rates(
        model,
        training_data.assign(market_index=np.nan),
    )

    np.testing.assert_allclose(predictions, expected)


def test_irrelevant_columns_do_not_affect_predictions(
    model,
    training_data,
):
    modified = training_data.assign(
        posted_rate=999999.0,
        load_id="unrelated-id",
        quote_signal=999.0,
    )

    np.testing.assert_allclose(
        predict_rates(model, training_data),
        predict_rates(model, modified),
    )


def test_serialization_consistency(
    tmp_path,
    model,
    training_data,
):
    path = tmp_path / "model.joblib"

    joblib.dump(model, path)
    restored = joblib.load(path)

    np.testing.assert_allclose(
        predict_rates(model, training_data),
        predict_rates(restored, training_data),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "invalid",
    [
        [np.nan, 100.0],
        [np.inf, 100.0],
        [0.0, 100.0],
        [-10.0, 100.0],
        [100.0],
        [[100.0], [200.0]],
    ],
)
def test_invalid_predictions_rejected(
    training_data,
    invalid,
):
    class InvalidModel:
        def predict(self, X):
            return np.asarray(invalid)

    with pytest.raises(ValueError):
        predict_rates(
            InvalidModel(),
            training_data.iloc[:2],
        )
