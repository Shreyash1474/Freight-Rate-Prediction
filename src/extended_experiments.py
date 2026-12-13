from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.baselines import result_row
from src.data import clean_data, load_data
from src.evaluate import (
    split_holdout,
    temporal_folds,
    unseen_city_split,
)
from src.extended_features import (
    COORDINATES,
    SIGNALS,
    ExtendedFeatureBuilder,
)
from src.feature_experiments import (
    RAW_FEATURES,
    build_feature_model,
)

EXTENDED_RAW_FEATURES = (
    RAW_FEATURES
    + COORDINATES
    + [
        "market_index",
        "quote_signal",
    ]
)

EXTENDED_CONFIGS = [
    "calendar_geo",
    "calendar_market",
    "calendar_quote",
]


def build_extended_model(feature_set: str):
    """Extend the existing Ridge regression pipeline."""
    model = build_feature_model("calendar", "ridge_regression")

    model.set_params(features=ExtendedFeatureBuilder(feature_set))

    return model


def run_extended_experiments(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    split: str,
) -> list[dict]:
    x_train = training.reindex(columns=EXTENDED_RAW_FEATURES)

    x_eval = evaluation.reindex(columns=EXTENDED_RAW_FEATURES)

    y_train = training["posted_rate"]

    results = []

    for feature_set in EXTENDED_CONFIGS:
        model = build_extended_model(feature_set)

        start = perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - start

        predictions = model.predict(x_eval)

        results.append(
            result_row(
                "ridge_regression",
                feature_set,
                "posted_rate",
                split,
                training,
                evaluation,
                predictions,
                fit_seconds,
            )
        )

        if feature_set in SIGNALS:
            signal = SIGNALS[feature_set]

            masked = x_eval.assign(**{signal: np.nan})

            predictions = model.predict(masked)

            results.append(
                result_row(
                    "ridge_regression",
                    f"{feature_set}_masked",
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
        print(f"Running {name}...", flush=True)

        results.extend(run_extended_experiments(training, evaluation, name))

        if name == "fold_2":
            stress_train, stress_eval, _ = unseen_city_split(training, evaluation)

            results.extend(
                run_extended_experiments(
                    stress_train,
                    stress_eval,
                    "unseen_city",
                )
            )

    results = pd.DataFrame(results)

    output = Path("reports/extended_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output, index=False)

    metrics = ["mae", "rmse", "mape", "r2", "bias"]

    temporal = results[results["split"].isin(["fold_1", "fold_2"])]

    print("\nTemporal validation summary:")

    print(temporal.groupby("feature_set")[metrics].mean().sort_values("mae").round(3))

    print("\nUnseen-city evaluation:")

    print(
        results.loc[
            results["split"] == "unseen_city",
            ["feature_set"] + metrics,
        ]
        .sort_values("mae")
        .round(3)
        .to_string(index=False)
    )

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
