import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

HOLDOUT_START = pd.Timestamp("2025-09-01")

FOLD_WINDOWS = (
    ("fold_1", "2025-05-01", "2025-07-01"),
    ("fold_2", "2025-07-01", "2025-09-01"),
)


def split_holdout(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate development data from the final internal holdout."""
    if df["date"].isna().any():
        raise ValueError("Missing shipment dates")

    development = df.loc[df["date"] < HOLDOUT_START].copy()
    holdout = df.loc[df["date"] >= HOLDOUT_START].copy()

    if development.empty or holdout.empty:
        raise ValueError("Development or holdout partition is empty")

    return development, holdout


def temporal_folds(development: pd.DataFrame):
    """Yield expanding training windows and future evaluation sets."""
    if development["date"].isna().any():
        raise ValueError("Missing shipment dates")

    if (development["date"] >= HOLDOUT_START).any():
        raise ValueError("Holdout records found in development data")

    for name, start, end in FOLD_WINDOWS:
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        training = development.loc[development["date"] < start].copy()

        evaluation = development.loc[
            (development["date"] >= start) & (development["date"] < end)
        ].copy()

        if training.empty or evaluation.empty:
            raise ValueError(f"Empty partition in {name}")

        yield name, training, evaluation


def regression_metrics(
    actual,
    predicted,
) -> dict[str, float]:
    """Calculate regression metrics in the original price scale."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Expected one-dimensional arrays")

    if actual.shape != predicted.shape or actual.size < 2:
        raise ValueError("Invalid evaluation array shapes")

    if not np.isfinite(actual).all():
        raise ValueError("Non-finite actual values")

    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite predictions")

    if (actual <= 0).any():
        raise ValueError("Actual freight rates must be positive")

    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "mape": float(mean_absolute_percentage_error(actual, predicted) * 100),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(predicted - actual)),
    }


def unseen_city_split(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    n_cities: int = 8,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Evaluate future shipments involving cities excluded from training."""
    cities = sorted(
        set(training["pickup"].dropna()) | set(training["delivery"].dropna())
    )

    if not 0 < n_cities < len(cities):
        raise ValueError("Invalid number of excluded cities")

    if training["date"].max() >= evaluation["date"].min():
        raise ValueError("Training must precede evaluation")

    rng = np.random.default_rng(seed)
    excluded = sorted(rng.choice(cities, n_cities, replace=False).tolist())

    train_mask = training["pickup"].isin(excluded) | training["delivery"].isin(excluded)

    eval_mask = evaluation["pickup"].isin(excluded) | evaluation["delivery"].isin(
        excluded
    )

    stress_train = training.loc[~train_mask].copy()
    stress_eval = evaluation.loc[eval_mask].copy()

    if stress_train.empty or stress_eval.empty:
        raise ValueError("Empty unseen-city partition")

    return stress_train, stress_eval, excluded
