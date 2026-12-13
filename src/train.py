from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from src.data import clean_data, load_data
from src.final_model import (
    FINAL_CANDIDATE,
    fit_final_model,
    predict_rates,
)

MODEL_PATH = Path("artifacts/freight_model.joblib")


def main() -> None:
    training = clean_data(load_data("data/train_test.csv"))

    if len(training) != 48000:
        raise ValueError("Unexpected training dataset size")

    print("Selected model:", FINAL_CANDIDATE)
    print("Training records:", len(training))
    print("Training starts:", training["date"].min().date())
    print("Training ends:", training["date"].max().date())

    start = perf_counter()

    model = fit_final_model(training)

    fit_seconds = perf_counter() - start

    sample = training.sample(
        n=100,
        random_state=42,
    )

    original_predictions = predict_rates(model, sample)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3,
    )

    restored_model = joblib.load(MODEL_PATH)

    restored_predictions = predict_rates(
        restored_model,
        sample,
    )

    np.testing.assert_allclose(
        original_predictions,
        restored_predictions,
        rtol=1e-10,
        atol=1e-10,
    )

    print(f"\nTraining completed in {fit_seconds:.3f}s")
    print("Model saved to:", MODEL_PATH)
    print("Model size:", MODEL_PATH.stat().st_size, "bytes")
    print("Serialization consistency check passed.")
    print("Final model training completed successfully.")


if __name__ == "__main__":
    main()
