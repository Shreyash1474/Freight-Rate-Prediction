from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.baselines import result_row
from src.data import clean_data, load_data
from src.evaluate import (
    split_holdout,
    temporal_folds,
    unseen_city_split,
)
from src.features import FEATURE_GROUPS, FreightFeatureBuilder

RAW_FEATURES = [
    "distance",
    "weight",
    "equipment",
    "date",
    "pickup",
    "delivery",
]


def build_feature_model(
    feature_set: str,
    model_name: str,
) -> Pipeline:
    """Build a regression pipeline for a feature configuration."""
    transformers = [
        (
            "numeric",
            StandardScaler(),
            make_column_selector(dtype_include=np.number),
        ),
        (
            "equipment",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False,
            ),
            ["equipment"],
        ),
    ]

    if "locations" in FEATURE_GROUPS[feature_set]:
        transformers.append(
            (
                "locations",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["pickup", "delivery"],
            )
        )

    estimators = {
        "ridge_regression": Ridge(alpha=1.0),
        "huber_regression": HuberRegressor(
            epsilon=1.35,
            max_iter=1000,
        ),
    }

    return Pipeline(
        [
            ("features", FreightFeatureBuilder(feature_set)),
            ("preprocessor", ColumnTransformer(transformers)),
            ("model", estimators[model_name]),
        ]
    )


def run_feature_experiments(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    split: str,
) -> list[dict]:
    """Evaluate each engineered feature configuration."""
    x_train = training[RAW_FEATURES]
    y_train = training["posted_rate"]

    x_eval = evaluation[RAW_FEATURES]

    results = []

    for feature_set in FEATURE_GROUPS:
        for model_name in [
            "ridge_regression",
            "huber_regression",
        ]:
            model = build_feature_model(feature_set, model_name)

            start = perf_counter()
            model.fit(x_train, y_train)
            fit_seconds = perf_counter() - start

            predictions = model.predict(x_eval)

            results.append(
                result_row(
                    model_name,
                    feature_set,
                    "posted_rate",
                    split,
                    training,
                    evaluation,
                    predictions,
                    fit_seconds,
                )
            )

            print(
                f"{split} | {model_name} | "
                f"{feature_set} | "
                f"MAE: {results[-1]['mae']:.3f} | "
                f"Fit: {fit_seconds:.2f}s",
                flush=True,
            )

    return results


def main() -> None:
    df = clean_data(load_data("data/train_test.csv"))
    development, _ = split_holdout(df)

    results = []

    for name, training, evaluation in temporal_folds(development):
        results.extend(run_feature_experiments(training, evaluation, name))

        if name == "fold_2":
            stress_train, stress_eval, _ = unseen_city_split(training, evaluation)

            results.extend(
                run_feature_experiments(
                    stress_train,
                    stress_eval,
                    "unseen_city",
                )
            )

    results = pd.DataFrame(results)

    output = Path("reports/feature_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)

    metrics = ["mae", "rmse", "mape", "r2", "bias"]

    temporal = results[results["split"].isin(["fold_1", "fold_2"])]

    summary = temporal.groupby(["model", "feature_set"])[metrics].mean()

    print("\nTemporal validation summary:")
    print(summary.sort_values("mae").round(3))

    stress = results[results["split"] == "unseen_city"]

    print("\nUnseen-city evaluation:")
    print(
        stress[["model", "feature_set"] + metrics]
        .sort_values("mae")
        .round(3)
        .to_string(index=False)
    )

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
