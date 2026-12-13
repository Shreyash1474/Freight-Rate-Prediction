from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.advanced_models import (
    ADVANCED_RAW_FEATURES,
    FreightCatBoost,
)
from src.baselines import result_row
from src.data import clean_data, load_data
from src.evaluate import (
    split_holdout,
    temporal_folds,
    unseen_city_split,
)
from src.extended_experiments import build_extended_model

REFINED_RAW_FEATURES = ADVANCED_RAW_FEATURES + [
    "market_index",
]

CANDIDATES = {
    "catboost_shallow": ("calendar_geo", "rate_per_mile"),
    "catboost_longer": ("calendar_geo", "rate_per_mile"),
    "catboost_market": ("calendar_market", "rate_per_mile"),
    "hybrid_rmse": ("calendar_geo", "residual_rpm"),
    "hybrid_mae": ("calendar_geo", "residual_rpm"),
    "hybrid_market": ("calendar_geo_market", "residual_rpm"),
}


class ResidualFreightModel:
    """Combine structured pricing with nonlinear corrections."""

    def __init__(
        self,
        loss: str = "RMSE",
        use_market: bool = False,
    ):
        self.loss = loss
        self.use_market = use_market

    def residual_features(self, X: pd.DataFrame) -> pd.DataFrame:
        builder = self.base_.named_steps["features"]
        features = builder.transform(X)

        features["equipment"] = features["equipment"].fillna("Unknown").astype(str)

        if self.use_market:
            features["market_index"] = X["market_index"]

        return features

    def fit(self, X: pd.DataFrame, y):
        target = np.asarray(y, dtype=float)

        self.base_ = build_extended_model("calendar_geo")

        self.base_.fit(X, target)

        baseline = self.base_.predict(X)

        residuals = (target - baseline) / X["distance"].to_numpy()

        features = self.residual_features(X)

        if self.use_market:
            mask = X["market_index"].notna().to_numpy()

            features = features.loc[mask]
            residuals = residuals[mask]

        self.residual_model_ = CatBoostRegressor(
            iterations=300,
            depth=4,
            learning_rate=0.05,
            loss_function=self.loss,
            cat_features=["equipment"],
            random_seed=42,
            thread_count=3,
            verbose=False,
            allow_writing_files=False,
        )

        self.residual_model_.fit(features, residuals)

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = self.base_.predict(X).copy()
        features = self.residual_features(X)

        if self.use_market:
            mask = X["market_index"].notna().to_numpy()
        else:
            mask = np.ones(len(X), dtype=bool)

        if mask.any():
            correction = self.residual_model_.predict(features.loc[mask])

            predictions[mask] += correction * X["distance"].to_numpy()[mask]

        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions")

        return np.maximum(predictions, 0.01)


def build_refined_model(name: str):
    """Construct a candidate using fixed experimental settings."""
    if name == "catboost_shallow":
        return FreightCatBoost(
            feature_set="calendar_geo",
            target="rate_per_mile",
            loss="RMSE",
            iterations=300,
            depth=4,
        )

    if name == "catboost_longer":
        return FreightCatBoost(
            feature_set="calendar_geo",
            target="rate_per_mile",
            loss="RMSE",
            iterations=700,
            depth=5,
        )

    if name == "catboost_market":
        return FreightCatBoost(
            feature_set="calendar_market",
            target="rate_per_mile",
            loss="RMSE",
        )

    if name == "hybrid_rmse":
        return ResidualFreightModel(loss="RMSE")

    if name == "hybrid_mae":
        return ResidualFreightModel(loss="MAE")

    if name == "hybrid_market":
        return ResidualFreightModel(
            loss="RMSE",
            use_market=True,
        )

    raise ValueError(f"Unknown candidate: {name}")


def run_refinement(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    split: str,
) -> list[dict]:
    x_train = training.reindex(columns=REFINED_RAW_FEATURES)

    x_eval = evaluation.reindex(columns=REFINED_RAW_FEATURES)

    y_train = training["posted_rate"]
    results = []

    for name, (feature_set, target) in CANDIDATES.items():
        model = build_refined_model(name)

        start = perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - start

        predictions = model.predict(x_eval)

        result = result_row(
            name,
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
            f"{split} | {name} | MAE: {result['mae']:.3f} | Fit: {fit_seconds:.2f}s",
            flush=True,
        )

        if name in {"catboost_market", "hybrid_market"}:
            masked = x_eval.assign(market_index=np.nan)
            predictions = model.predict(masked)

            result = result_row(
                name,
                f"{feature_set}_masked",
                target,
                split,
                training,
                evaluation,
                predictions,
                fit_seconds,
            )

            results.append(result)

            print(
                f"{split} | {name}_masked | MAE: {result['mae']:.3f}",
                flush=True,
            )

    return results


def main() -> None:
    df = clean_data(load_data("data/train_test.csv"))
    development, _ = split_holdout(df)

    results = []

    for name, training, evaluation in temporal_folds(development):
        results.extend(run_refinement(training, evaluation, name))

        if name == "fold_2":
            stress_train, stress_eval, _ = unseen_city_split(training, evaluation)

            results.extend(
                run_refinement(
                    stress_train,
                    stress_eval,
                    "unseen_city",
                )
            )

    results = pd.DataFrame(results)

    output = Path("reports/refinement_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)

    metrics = ["mae", "rmse", "mape", "r2", "bias"]

    temporal = results[results["split"].isin(["fold_1", "fold_2"])]

    print("\nTemporal validation summary:")

    print(
        temporal.groupby(["model", "feature_set"])[metrics]
        .mean()
        .sort_values("mae")
        .round(3)
        .to_string()
    )

    print("\nUnseen-city evaluation:")

    print(
        results.loc[
            results["split"] == "unseen_city",
            ["model", "feature_set"] + metrics,
        ]
        .sort_values("mae")
        .round(3)
        .to_string(index=False)
    )

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
