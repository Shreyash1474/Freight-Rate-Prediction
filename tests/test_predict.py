import numpy as np
import pandas as pd
import pytest

import src.predict as inference


class DummyModel:
    """Deterministic model for testing submission behavior."""

    def __init__(self):
        self.base_ = self

    def predict(self, X):
        return X["distance"].to_numpy() * 2.0


@pytest.fixture
def validation_files(tmp_path, monkeypatch):
    n = 12000

    validation = pd.DataFrame(
        {
            "load_id": [f"TE-{i:06d}" for i in range(1, n + 1)],
            "pickup": ["City A"] * n,
            "delivery": ["City B"] * n,
            "distance": np.linspace(100, 2000, n),
            "weight": [32000.0] * n,
            "equipment": ["Dry Van"] * n,
            "date": ["2025-11-01"] * n,
        }
    )

    template = validation[["load_id"]].iloc[::-1].copy()
    template["predicted_rate"] = np.nan

    validation_path = tmp_path / "validation.csv"
    template_path = tmp_path / "template.csv"

    validation.to_csv(validation_path, index=False)
    template.to_csv(template_path, index=False)

    monkeypatch.setattr(
        inference,
        "VALIDATION_PATH",
        validation_path,
    )

    monkeypatch.setattr(
        inference,
        "TEMPLATE_PATH",
        template_path,
    )

    return validation_path, template_path


@pytest.fixture
def december_file(tmp_path, monkeypatch):
    december = pd.DataFrame(
        {
            "pickup": ["Lexington"] * 31,
            "delivery": ["Fort Wayne"] * 31,
            "distance": [360] * 31,
            "equipment": ["Dry Van"] * 31,
            "weight": [32000] * 31,
            "date": pd.date_range(
                "2025-12-01",
                periods=31,
                freq="D",
            ).strftime("%Y-%m-%d"),
            "predicted_rate": [np.nan] * 31,
        }
    )

    path = tmp_path / "december.csv"
    december.to_csv(path, index=False)

    monkeypatch.setattr(
        inference,
        "DECEMBER_PATH",
        path,
    )

    return path


def test_validation_submission_schema(validation_files):
    result = inference.generate_validation_predictions(DummyModel())

    assert result.shape == (12000, 2)

    assert result.columns.tolist() == [
        "load_id",
        "predicted_rate",
    ]

    assert result["load_id"].is_unique
    assert np.isfinite(result["predicted_rate"]).all()
    assert (result["predicted_rate"] > 0).all()


def test_predictions_match_template_order(validation_files):
    validation_path, template_path = validation_files

    validation = pd.read_csv(validation_path)
    template = pd.read_csv(template_path)

    result = inference.generate_validation_predictions(DummyModel())

    assert result["load_id"].tolist() == (template["load_id"].tolist())

    expected = validation.set_index("load_id")["distance"] * 2

    np.testing.assert_allclose(
        result["predicted_rate"],
        result["load_id"].map(expected),
    )


def test_duplicate_template_ids_rejected(validation_files):
    _, template_path = validation_files

    template = pd.read_csv(template_path)
    template.loc[0, "load_id"] = template.loc[1, "load_id"]
    template.to_csv(template_path, index=False)

    with pytest.raises(ValueError):
        inference.generate_validation_predictions(DummyModel())


def test_mismatched_template_ids_rejected(validation_files):
    _, template_path = validation_files

    template = pd.read_csv(template_path)
    template.loc[0, "load_id"] = "UNKNOWN-ID"
    template.to_csv(template_path, index=False)

    with pytest.raises(ValueError):
        inference.generate_validation_predictions(DummyModel())


def test_wrong_template_schema_rejected(validation_files):
    _, template_path = validation_files

    template = pd.read_csv(template_path)
    template["extra_column"] = 0
    template.to_csv(template_path, index=False)

    with pytest.raises(ValueError):
        inference.generate_validation_predictions(DummyModel())


def test_wrong_validation_size_rejected(validation_files):
    validation_path, _ = validation_files

    validation = pd.read_csv(validation_path)
    validation.iloc[:-1].to_csv(validation_path, index=False)

    with pytest.raises(ValueError):
        inference.generate_validation_predictions(DummyModel())


def test_december_predictions(december_file):
    result = inference.generate_december_predictions(DummyModel())

    assert len(result) == 31
    assert result["predicted_rate"].tolist() == [720.0] * 31


def test_december_preserves_original_inputs(december_file):
    original = pd.read_csv(december_file)

    result = inference.generate_december_predictions(DummyModel())

    pd.testing.assert_frame_equal(
        original.drop(columns="predicted_rate"),
        result.drop(columns="predicted_rate"),
    )


def test_incorrect_december_dates_rejected(december_file):
    december = pd.read_csv(december_file)

    december.loc[0, "date"] = "2025-11-30"
    december.to_csv(december_file, index=False)

    with pytest.raises(ValueError):
        inference.generate_december_predictions(DummyModel())


def test_incomplete_december_rejected(december_file):
    december = pd.read_csv(december_file)
    december.iloc[:-1].to_csv(december_file, index=False)

    with pytest.raises(ValueError):
        inference.generate_december_predictions(DummyModel())


def test_inconsistent_december_fallback_rejected(december_file):
    class InconsistentModel(DummyModel):
        def __init__(self):
            self.base_ = DummyModel()

        def predict(self, X):
            return X["distance"].to_numpy() * 3.0

    with pytest.raises(AssertionError):
        inference.generate_december_predictions(InconsistentModel())
