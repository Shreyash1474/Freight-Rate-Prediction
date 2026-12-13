import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    regression_metrics,
    split_holdout,
    temporal_folds,
    unseen_city_split,
)


@pytest.fixture
def chronological_data():
    return pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                "2025-10-31",
                freq="D",
            )
        }
    )


def test_holdout_boundary(chronological_data):
    development, holdout = split_holdout(chronological_data)

    assert development["date"].max() == pd.Timestamp("2025-08-31")

    assert holdout["date"].min() == pd.Timestamp("2025-09-01")

    assert len(development) + len(holdout) == len(chronological_data)


def test_holdout_missing_date(chronological_data):
    chronological_data.loc[0, "date"] = pd.NaT

    with pytest.raises(ValueError):
        split_holdout(chronological_data)


def test_empty_holdout(chronological_data):
    development = chronological_data[chronological_data["date"] < "2025-09-01"]

    with pytest.raises(ValueError):
        split_holdout(development)


def test_temporal_folds(chronological_data):
    development, holdout = split_holdout(chronological_data)

    folds = list(temporal_folds(development))

    assert len(folds) == 2

    for _, training, evaluation in folds:
        assert training["date"].max() < evaluation["date"].min()
        assert evaluation["date"].max() < holdout["date"].min()

        assert set(training.index).isdisjoint(evaluation.index)

    assert len(folds[1][1]) > len(folds[0][1])

    assert set(folds[0][2].index).isdisjoint(folds[1][2].index)


def test_temporal_folds_reject_holdout(chronological_data):
    with pytest.raises(ValueError):
        list(temporal_folds(chronological_data))


def test_regression_metrics():
    metrics = regression_metrics(
        [100, 200],
        [110, 180],
    )

    assert metrics["mae"] == pytest.approx(15.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(250))
    assert metrics["mape"] == pytest.approx(10.0)
    assert metrics["r2"] == pytest.approx(0.9)
    assert metrics["bias"] == pytest.approx(-5.0)


def test_perfect_predictions():
    metrics = regression_metrics(
        [100, 200, 300],
        [100, 200, 300],
    )

    for metric in ["mae", "rmse", "mape", "bias"]:
        assert metrics[metric] == pytest.approx(0.0)

    assert metrics["r2"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([100, 200], [100]),
        ([100, 0], [100, 200]),
        ([100, -1], [100, 200]),
        ([100, np.nan], [100, 200]),
        ([100, 200], [100, np.inf]),
        ([], []),
        ([100], [100]),
        ([[100], [200]], [[100], [200]]),
    ],
)
def test_invalid_metric_inputs(actual, predicted):
    with pytest.raises(ValueError):
        regression_metrics(actual, predicted)


def test_unseen_city_split():
    cities = ["A", "B", "C", "D"]

    training = pd.DataFrame(
        [
            {
                "pickup": pickup,
                "delivery": delivery,
                "date": pd.Timestamp("2025-01-01"),
            }
            for pickup in cities
            for delivery in cities
            if pickup != delivery
        ]
    )

    evaluation = training.assign(date=pd.Timestamp("2025-02-01"))

    stress_train, stress_eval, excluded = unseen_city_split(
        training,
        evaluation,
        n_cities=1,
        seed=42,
    )

    known = set(stress_train["pickup"]) | set(stress_train["delivery"])

    assert len(excluded) == 1
    assert not known.intersection(excluded)

    assert (
        stress_eval["pickup"].isin(excluded) | stress_eval["delivery"].isin(excluded)
    ).all()

    assert stress_train["date"].max() < stress_eval["date"].min()


def test_unseen_city_selection_is_reproducible():
    training = pd.DataFrame(
        {
            "pickup": ["A", "B", "C", "D"],
            "delivery": ["B", "C", "D", "A"],
            "date": pd.Timestamp("2025-01-01"),
        }
    )

    evaluation = training.assign(date=pd.Timestamp("2025-02-01"))

    first = unseen_city_split(training, evaluation, n_cities=1, seed=42)

    second = unseen_city_split(training, evaluation, n_cities=1, seed=42)

    assert first[2] == second[2]

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
