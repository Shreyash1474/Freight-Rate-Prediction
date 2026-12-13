import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURE_GROUPS = {
    "core": (),
    "nonlinear": ("nonlinear",),
    "interactions": ("nonlinear", "interactions"),
    "calendar": ("nonlinear", "interactions", "calendar"),
    "locations": (
        "nonlinear",
        "interactions",
        "calendar",
        "locations",
    ),
}


class FreightFeatureBuilder(BaseEstimator, TransformerMixin):
    """Construct reusable shipment features without target leakage."""

    def __init__(self, feature_set: str = "core"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):
        if self.feature_set not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")

        self.weight_median_ = float(X["weight"].median())

        if not np.isfinite(self.weight_median_):
            raise ValueError("Cannot calculate median weight")

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        groups = FEATURE_GROUPS[self.feature_set]

        features = X[["distance", "weight", "equipment"]].copy()

        weight_missing = features["weight"].isna()

        features["weight"] = features["weight"].fillna(self.weight_median_)

        distance = features["distance"]
        weight = features["weight"]

        if "nonlinear" in groups:
            features["log_distance"] = np.log1p(distance)
            features["sqrt_distance"] = np.sqrt(distance)

        if "interactions" in groups:
            features["distance_flatbed"] = distance * (
                features["equipment"] == "Flatbed"
            )

            features["distance_reefer"] = distance * (features["equipment"] == "Reefer")

            features["distance_weight"] = (distance / 1000) * (weight / 10000)

            features["weight_missing"] = weight_missing.astype(int)

        if "calendar" in groups:
            weekday = X["date"].dt.dayofweek
            angle = 2 * np.pi * weekday / 7

            features["weekday_sin"] = np.sin(angle)
            features["weekday_cos"] = np.cos(angle)

            features["is_weekend"] = (weekday >= 5).astype(int)

        if "locations" in groups:
            features["pickup"] = X["pickup"]
            features["delivery"] = X["delivery"]

        return features
