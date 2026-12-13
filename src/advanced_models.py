from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.baselines import result_row
from src.data import clean_data, load_data
from src.evaluate import (
    split_holdout,
    temporal_folds,
    unseen_city_split,
)
from src.extended_features import (
    COORDINATES,
    ExtendedFeatureBuilder,
)
from src.feature_experiments import RAW_FEATURES
from src.features import FreightFeatureBuilder

ADVANCED_RAW_FEATURES = RAW_FEATURES + COORDINATES

CATBOOST_CONFIGS = (
    ("calendar", "posted_rate", "RMSE"),
    ("calendar_geo", "posted_rate", "RMSE"),
    ("calendar_geo", "posted_rate", "MAE"),
    ("calendar_geo", "log_rate", "RMSE"),
    ("calendar_geo", "rate_per_mile", "RMSE"),
    ("calendar_geo", "rate_per_mile", "MAE"),
)


class FreightCatBoost:
    """CatBoost freight pricing with reusable feature transformations."""

    def __init__(
        self,
        feature_set: str,
        target: str,
        loss: str,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.05,
    ):
        self.feature_set = feature_set
        self.target = target
        self.loss = loss
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate

    def fit(self, X: pd.DataFrame, y):
        if self.feature_set in {"calendar_geo", "calendar_market"}:
            self.builder_ = ExtendedFeatureBuilder(self.feature_set)
        elif self.feature_set == "calendar":
            self.builder_ = FreightFeatureBuilder("calendar")
        else:
            raise ValueError(f"Unknown feature set: {self.feature_set}")

        features = self.builder_.fit_transform(X)

        features["equipment"] = features["equipment"].fillna("Unknown").astype(str)

        target = np.asarray(y, dtype=float)

        if self.target == "log_rate":
            target = np.log1p(target)

        elif self.target == "rate_per_mile":
            target = target / X["distance"].to_numpy()

        elif self.target != "posted_rate":
            raise ValueError(f"Unknown target: {self.target}")

        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function=self.loss,
            cat_features=["equipment"],
            random_seed=42,
            thread_count=3,
            verbose=False,
            allow_writing_files=False,
        )

        self.model_.fit(features, target)

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        features = self.builder_.transform(X)

        features["equipment"] = features["equipment"].fillna("Unknown").astype(str)

        predictions = self.model_.predict(features)

        if self.target == "log_rate":
            predictions = np.expm1(predictions)

        elif self.target == "rate_per_mile":
            predictions = predictions * X["distance"].to_numpy()

        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions")

        return np.maximum(predictions, 0.01)


def run_catboost_experiments(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    split: str,
) -> list[dict]:
    """Evaluate CatBoost configurations on a fixed partition."""
    x_train = training.reindex(columns=ADVANCED_RAW_FEATURES)

    x_eval = evaluation.reindex(columns=ADVANCED_RAW_FEATURES)

    y_train = training["posted_rate"]

    results = []

    for feature_set, target, loss in CATBOOST_CONFIGS:
        model = FreightCatBoost(
            feature_set=feature_set,
            target=target,
            loss=loss,
        )

        start = perf_counter()

        model.fit(x_train, y_train)

        fit_seconds = perf_counter() - start

        predictions = model.predict(x_eval)

        result = result_row(
            f"catboost_{loss.lower()}",
            feature_set,
            target,
            split,
            training,
            evaluation,
            predictions,
            fit_seconds,
        )

        results.append(result)

        print(
            f"{split} | {loss} | {feature_set} | "
            f"{target} | MAE: {result['mae']:.3f} | "
            f"Fit: {fit_seconds:.2f}s",
            flush=True,
        )

    return results


def main() -> None:
    df = clean_data(load_data("data/train_test.csv"))

    development, _ = split_holdout(df)

    results = []

    for name, training, evaluation in temporal_folds(development):
        results.extend(run_catboost_experiments(training, evaluation, name))

        if name == "fold_2":
            stress_train, stress_eval, _ = unseen_city_split(training, evaluation)

            results.extend(
                run_catboost_experiments(
                    stress_train,
                    stress_eval,
                    "unseen_city",
                )
            )

    results = pd.DataFrame(results)

    output = Path("reports/catboost_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output, index=False)

    metrics = ["mae", "rmse", "mape", "r2", "bias"]

    temporal = results[results["split"].isin(["fold_1", "fold_2"])]

    summary = temporal.groupby(["model", "feature_set", "target"])[metrics].mean()

    print("\nTemporal validation summary:")

    print(summary.sort_values("mae").round(3).to_string())

    print("\nUnseen-city evaluation:")

    print(
        results.loc[
            results["split"] == "unseen_city",
            ["model", "feature_set", "target"] + metrics,
        ]
        .sort_values("mae")
        .round(3)
        .to_string(index=False)
    )

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
