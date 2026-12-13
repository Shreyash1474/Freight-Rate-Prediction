from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import clean_data, load_data
from src.evaluate import (
    regression_metrics,
    split_holdout,
    temporal_folds,
    unseen_city_split,
)

NUMERIC_FEATURES = ["distance", "weight"]
CATEGORICAL_FEATURES = ["equipment"]
BASELINE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def result_row(
    model: str,
    feature_set: str,
    target: str,
    split: str,
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    predictions: np.ndarray,
    fit_seconds: float,
) -> dict:
    """Create a standardized experiment result."""
    return {
        "experiment": f"{model}_{feature_set}_{target}",
        "model": model,
        "feature_set": feature_set,
        "target": target,
        "split": split,
        "train_rows": len(training),
        "eval_rows": len(evaluation),
        **regression_metrics(
            evaluation["posted_rate"],
            predictions,
        ),
        "fit_seconds": fit_seconds,
    }


def statistical_baselines(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    split: str,
) -> list[dict]:
    """Evaluate statistical freight pricing benchmarks."""
    results = []

    start = perf_counter()
    median_rate = training["posted_rate"].median()
    fit_seconds = perf_counter() - start

    predictions = np.full(len(evaluation), median_rate)

    results.append(
        result_row(
            "global_median",
            "none",
            "posted_rate",
            split,
            training,
            evaluation,
            predictions,
            fit_seconds,
        )
    )

    start = perf_counter()

    training_rpm = training["posted_rate"] / training["distance"]

    median_rpm = training_rpm.median()
    fit_seconds = perf_counter() - start

    predictions = (evaluation["distance"] * median_rpm).to_numpy()

    results.append(
        result_row(
            "distance_baseline",
            "distance",
            "rate_per_mile",
            split,
            training,
            evaluation,
            predictions,
            fit_seconds,
        )
    )

    start = perf_counter()

    equipment_rpm = training_rpm.groupby(training["equipment"]).median()

    fit_seconds = perf_counter() - start

    estimated_rpm = evaluation["equipment"].map(equipment_rpm).fillna(median_rpm)

    predictions = (evaluation["distance"] * estimated_rpm).to_numpy()

    results.append(
        result_row(
            "equipment_baseline",
            "distance_equipment",
            "rate_per_mile",
            split,
            training,
            evaluation,
            predictions,
            fit_seconds,
        )
    )

    return results


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing for numerical and categorical features."""
    numerical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numerical, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def build_regression_models() -> dict[str, Pipeline]:
    """Create independent preprocessing and regression pipelines."""
    estimators = {
        "linear_regression": LinearRegression(),
        "ridge_regression": Ridge(alpha=1.0),
        "huber_regression": HuberRegressor(
            epsilon=1.35,
            max_iter=1000,
        ),
    }

    return {
        name: Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def regression_baselines(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    split: str,
) -> list[dict]:
    """Train and evaluate learned regression benchmarks."""
    x_train = training[BASELINE_FEATURES]
    y_train = training["posted_rate"]

    x_eval = evaluation[BASELINE_FEATURES]

    results = []

    for name, model in build_regression_models().items():
        start = perf_counter()

        model.fit(x_train, y_train)

        fit_seconds = perf_counter() - start
        predictions = model.predict(x_eval)

        results.append(
            result_row(
                name,
                "distance_weight_equipment",
                "posted_rate",
                split,
                training,
                evaluation,
                predictions,
                fit_seconds,
            )
        )

    return results


def main() -> None:
    df = clean_data(load_data("data/train_test.csv"))
    development, _ = split_holdout(df)

    results = []

    for name, training, evaluation in temporal_folds(development):
        print(f"Running {name}...")

        results.extend(statistical_baselines(training, evaluation, name))

        results.extend(regression_baselines(training, evaluation, name))

        if name == "fold_2":
            stress_train, stress_eval, _ = unseen_city_split(training, evaluation)

            results.extend(
                statistical_baselines(stress_train, stress_eval, "unseen_city")
            )

            results.extend(
                regression_baselines(stress_train, stress_eval, "unseen_city")
            )

    results = pd.DataFrame(results)

    output = Path("reports/model_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)

    metrics = ["mae", "rmse", "mape", "r2", "bias"]

    temporal = results[results["split"].isin(["fold_1", "fold_2"])]

    summary = temporal.groupby("model")[metrics].mean()

    print("\nTemporal validation summary:")
    print(summary.sort_values("mae").round(3))

    stress = results[results["split"] == "unseen_city"]

    print("\nUnseen-city evaluation:")
    print(
        stress[["model"] + metrics].sort_values("mae").round(3).to_string(index=False)
    )

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
