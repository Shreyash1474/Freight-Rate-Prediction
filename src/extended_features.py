import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.features import FreightFeatureBuilder

COORDINATES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]

SIGNALS = {
    "calendar_market": "market_index",
    "calendar_quote": "quote_signal",
}


class ExtendedFeatureBuilder(BaseEstimator, TransformerMixin):
    """Evaluate additional geographic and market features."""

    def __init__(self, feature_set: str = "calendar_geo"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):
        self.base_ = FreightFeatureBuilder("calendar")
        self.base_.fit(X)

        if self.feature_set == "calendar_geo":
            pickup = X[["pickup", "pickup_lat", "pickup_lon"]].copy()

            pickup.columns = ["city", "lat", "lon"]

            delivery = X[["delivery", "delivery_lat", "delivery_lon"]].copy()

            delivery.columns = ["city", "lat", "lon"]

            cities = pd.concat([pickup, delivery], ignore_index=True)

            self.city_coordinates_ = cities.groupby("city")[["lat", "lon"]].median()

            self.coordinate_medians_ = X[COORDINATES].median()

        elif self.feature_set in SIGNALS:
            signal = SIGNALS[self.feature_set]
            self.signal_median_ = float(X[signal].median())

        else:
            raise ValueError(f"Unknown feature set: {self.feature_set}")

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features = self.base_.transform(X)

        if self.feature_set == "calendar_geo":
            for endpoint in ["pickup", "delivery"]:
                for axis in ["lat", "lon"]:
                    column = f"{endpoint}_{axis}"

                    observed = X.reindex(columns=[column])[column]

                    lookup = X[endpoint].map(self.city_coordinates_[axis])

                    features[column] = observed.fillna(lookup).fillna(
                        self.coordinate_medians_[column]
                    )

        else:
            signal = SIGNALS[self.feature_set]

            values = X.reindex(columns=[signal])[signal]

            features[f"{signal}_missing"] = values.isna().astype(int)

            features[signal] = values.fillna(self.signal_median_)

        return features
