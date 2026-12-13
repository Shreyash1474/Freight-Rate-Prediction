from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import clean_data, load_data
from src.final_model import predict_rates
from src.refinement import REFINED_RAW_FEATURES
from src.train import MODEL_PATH

DATA_DIR = Path("data")
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
OUTPUT_PATH = Path("validation_predictions.csv")

PREDICTION_COLUMNS = ["load_id", "predicted_rate"]


def generate_validation_predictions(model) -> pd.DataFrame:
    """Generate predictions in the required submission order."""
    validation = clean_data(load_data(VALIDATION_PATH))
    template = pd.read_csv(TEMPLATE_PATH)

    if len(validation) != 12000 or len(template) != 12000:
        raise ValueError("Unexpected validation dataset size")

    if template.columns.tolist() != PREDICTION_COLUMNS:
        raise ValueError("Unexpected prediction template columns")

    for frame in [validation, template]:
        if frame["load_id"].isna().any():
            raise ValueError("Missing load IDs")

        if frame["load_id"].duplicated().any():
            raise ValueError("Duplicate load IDs")

    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("Validation and template IDs differ")

    predictions = predict_rates(model, validation)

    rates = pd.Series(
        predictions,
        index=validation["load_id"],
    )

    submission = template[["load_id"]].copy()

    submission["predicted_rate"] = submission["load_id"].map(rates)

    values = submission["predicted_rate"].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Invalid submission predictions")

    if (values <= 0).any():
        raise ValueError("Non-positive submission predictions")

    return submission


def generate_december_predictions(model) -> pd.DataFrame:
    """Predict the fixed December route without market information."""
    original = pd.read_csv(DECEMBER_PATH)
    december = clean_data(load_data(DECEMBER_PATH))

    expected_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]

    if original.columns.tolist() != expected_columns:
        raise ValueError("Unexpected December input columns")

    if len(december) != 31:
        raise ValueError("Expected 31 December records")

    expected_dates = pd.date_range(
        "2025-12-01",
        "2025-12-31",
        freq="D",
    )

    if not np.array_equal(
        np.sort(december["date"].to_numpy()),
        expected_dates.to_numpy(),
    ):
        raise ValueError("Incorrect December date coverage")

    predictions = predict_rates(model, december)

    features = december.reindex(columns=REFINED_RAW_FEATURES)

    fallback = np.maximum(
        model.base_.predict(features),
        0.01,
    )

    np.testing.assert_allclose(
        predictions,
        fallback,
        rtol=1e-10,
        atol=1e-10,
    )

    output = original.copy()
    output["predicted_rate"] = predictions

    print("December fallback consistency passed.")

    return output


def summarize_predictions(
    name: str,
    predictions: pd.DataFrame,
) -> None:
    """Print aggregate prediction statistics."""
    rates = predictions["predicted_rate"]

    print(f"\n{name}")
    print("Records:", len(predictions))
    print("Missing:", rates.isna().sum())
    print("Non-finite:", (~np.isfinite(rates)).sum())
    print("Non-positive:", (rates <= 0).sum())
    print(rates.describe().round(2).to_string())


def main() -> None:
    model = joblib.load(MODEL_PATH)

    validation = generate_validation_predictions(model)
    december = generate_december_predictions(model)

    validation.to_csv(OUTPUT_PATH, index=False)
    december.to_csv(DECEMBER_PATH, index=False)

    summarize_predictions("Validation predictions", validation)

    summarize_predictions("December predictions", december)

    print("\nValidation output:", OUTPUT_PATH)
    print("December output:", DECEMBER_PATH)
    print("Prediction generation completed successfully.")


if __name__ == "__main__":
    main()
