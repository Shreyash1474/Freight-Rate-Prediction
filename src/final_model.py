from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.baselines import result_row
from src.data import clean_data, load_data
from src.evaluate import split_holdout
from src.refinement import (
    REFINED_RAW_FEATURES,
    build_refined_model,
)

FINAL_CANDIDATE = "hybrid_market"
FINAL_FEATURE_SET = "calendar_geo_market"
FINAL_TARGET = "residual_rpm"


def fit_final_model(training: pd.DataFrame):
    """Fit the frozen model configuration."""
    model = build_refined_model(FINAL_CANDIDATE)

    features = training.reindex(columns=REFINED_RAW_FEATURES)

    model.fit(features, training["posted_rate"])

    return model


def predict_rates(
    model,
    shipments: pd.DataFrame,
) -> np.ndarray:
    """Generate and validate freight rate predictions."""
    features = shipments.reindex(columns=REFINED_RAW_FEATURES)

    predictions = np.asarray(
        model.predict(features),
        dtype=float,
    )

    if predictions.shape != (len(shipments),):
        raise ValueError("Incorrect prediction shape")

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite freight predictions")

    if (predictions <= 0).any():
        raise ValueError("Freight predictions must be positive")

    return predictions


def evaluate_holdout(
    development: pd.DataFrame,
    holdout: pd.DataFrame,
) -> tuple[list[dict], np.ndarray]:
    """Evaluate the frozen model on the reserved holdout."""
    if development["date"].max() >= holdout["date"].min():
        raise ValueError("Training and holdout dates overlap")

    start = perf_counter()
    model = fit_final_model(development)
    fit_seconds = perf_counter() - start

    predictions = predict_rates(model, holdout)

    results = [
        result_row(
            FINAL_CANDIDATE,
            FINAL_FEATURE_SET,
            FINAL_TARGET,
            "holdout",
            development,
            holdout,
            predictions,
            fit_seconds,
        )
    ]

    masked = holdout.assign(market_index=np.nan)

    fallback_predictions = predict_rates(model, masked)

    features = holdout.reindex(columns=REFINED_RAW_FEATURES)

    base_predictions = np.maximum(
        model.base_.predict(features),
        0.01,
    )

    np.testing.assert_allclose(
        fallback_predictions,
        base_predictions,
    )

    results.append(
        result_row(
            FINAL_CANDIDATE,
            f"{FINAL_FEATURE_SET}_masked",
            FINAL_TARGET,
            "holdout_masked",
            development,
            holdout,
            fallback_predictions,
            fit_seconds,
        )
    )

    missing = holdout["market_index"].isna().to_numpy()

    np.testing.assert_allclose(
        predictions[missing],
        fallback_predictions[missing],
    )

    print("Fallback consistency checks passed.")

    return results, predictions


def analyze_holdout(
    holdout: pd.DataFrame,
    predictions: np.ndarray,
) -> None:
    """Summarize final holdout prediction errors."""
    analysis = holdout[["date", "equipment", "distance", "market_index"]].copy()

    analysis["actual"] = holdout["posted_rate"]
    analysis["predicted"] = predictions

    analysis["error"] = analysis["predicted"] - analysis["actual"]

    analysis["absolute_error"] = analysis["error"].abs()

    analysis["percentage_error"] = analysis["absolute_error"] / analysis["actual"] * 100

    analysis["month"] = analysis["date"].dt.to_period("M").astype(str)

    analysis["market_available"] = analysis["market_index"].notna()

    for column in [
        "month",
        "equipment",
        "market_available",
    ]:
        summary = analysis.groupby(column).agg(
            shipments=("actual", "size"),
            mae=("absolute_error", "mean"),
            mape=("percentage_error", "mean"),
            bias=("error", "mean"),
        )

        print(f"\nPerformance by {column}:")
        print(summary.round(3).to_string())

    print("\nAbsolute error percentiles:")

    print(
        analysis["absolute_error"]
        .quantile([0.50, 0.75, 0.90, 0.95, 0.99, 1.0])
        .round(3)
    )

    print("\nPercentage of predictions within 10%:")

    print(
        round(
            (analysis["percentage_error"] <= 10).mean() * 100,
            3,
        )
    )


def main() -> None:
    df = clean_data(load_data("data/train_test.csv"))

    development, holdout = split_holdout(df)

    print("Development records:", len(development))
    print("Holdout records:", len(holdout))

    print("\nSelected model:", FINAL_CANDIDATE)

    results, predictions = evaluate_holdout(
        development,
        holdout,
    )

    results = pd.DataFrame(results)

    columns = [
        "split",
        "mae",
        "rmse",
        "mape",
        "r2",
        "bias",
        "fit_seconds",
    ]

    print("\nFinal holdout evaluation:")

    print(results[columns].round(3).to_string(index=False))

    analyze_holdout(holdout, predictions)

    output = Path("reports/holdout_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output, index=False)

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
