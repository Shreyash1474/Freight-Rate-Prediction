from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_FEATURES = {
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
}


def load_data(path: str | Path) -> pd.DataFrame:
    """Load shipment data and validate its required features."""
    df = pd.read_csv(path)

    missing = REQUIRED_FEATURES - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    df["date"] = pd.to_datetime(df["date"], errors="raise")

    if df["date"].isna().any():
        raise ValueError("Missing shipment dates")

    if "load_id" in df.columns:
        if df["load_id"].isna().any():
            raise ValueError("Missing load IDs")

        if df["load_id"].duplicated().any():
            raise ValueError("Duplicate load IDs")

    if "posted_rate" in df.columns:
        target = df["posted_rate"]

        if not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError("Invalid target values")

    return df


def clean_data(
    df: pd.DataFrame,
    repair_negative_weight: bool = True,
) -> pd.DataFrame:
    """Clean invalid shipment values without dropping records."""
    df = df.copy()

    for column in ["distance", "weight"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    if not np.isfinite(df["distance"]).all():
        raise ValueError("Distance contains non-finite values")

    if (df["distance"] <= 0).any():
        raise ValueError("Distance must be positive")

    df["weight"] = df["weight"].replace([np.inf, -np.inf], np.nan)

    # Weight magnitudes suggest possible sign corruption.
    if repair_negative_weight:
        df["weight"] = df["weight"].abs()
    else:
        df.loc[df["weight"] < 0, "weight"] = np.nan

    df.loc[df["weight"] == 0, "weight"] = np.nan

    return df
