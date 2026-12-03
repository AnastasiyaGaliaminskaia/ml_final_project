"""
interview_pred.py

Inference helper for the calibrated Random Forest interview model.

Input must be ONE fully engineered feature row, using the same feature
definitions and preprocessing as the training notebook.

Place interview_model.joblib in the same folder as this file.
The artifact must contain:
    {"model": fitted_model, "feature_columns": list_of_training_columns}
"""

from pathlib import Path
from typing import Mapping, Union

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path(__file__).resolve().with_name("interview_model.joblib")


def _to_frame(row: Union[Mapping, pd.Series, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(row, pd.DataFrame):
        if len(row) != 1:
            raise ValueError(f"Expected exactly one row, got {len(row)}.")
        frame = row.copy()
    elif isinstance(row, pd.Series):
        frame = row.to_frame().T
    elif isinstance(row, Mapping):
        frame = pd.DataFrame([dict(row)])
    else:
        raise TypeError("row must be a dict, pandas.Series, or one-row DataFrame.")

    if not frame.columns.is_unique:
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate input columns: {duplicates}")
    return frame


def load_model(model_path: Union[str, Path] = DEFAULT_MODEL_PATH):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. "
            "Save interview_model.joblib from your training notebook first."
        )

    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("Artifact must be a dict with 'model' and 'feature_columns'.")
    if "model" not in artifact or "feature_columns" not in artifact:
        raise ValueError("Artifact must contain 'model' and 'feature_columns'.")

    model = artifact["model"]
    feature_columns = list(artifact["feature_columns"])
    if not feature_columns:
        raise ValueError("Saved feature_columns is empty.")
    if not hasattr(model, "predict_proba"):
        raise TypeError("Saved model does not implement predict_proba().")
    return model, feature_columns


def predict_interview_probability(
    row: Union[Mapping, pd.Series, pd.DataFrame],
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> float:
    """
    Return P(target_interview == 1) for one candidate-vacancy application.

    `row` must already contain all engineered model features. This function
    does not convert raw resume/job data into match features or impute values.
    """
    model, feature_columns = load_model(model_path)
    X = _to_frame(row)

    missing = [c for c in feature_columns if c not in X.columns]
    if missing:
        raise ValueError(
            f"Missing {len(missing)} required features: {missing[:20]}"
        )

    # Ignore extra metadata columns (e.g. application_id/candidate_id/job_id)
    # and enforce exactly the feature order used during training.
    X = X.loc[:, feature_columns]

    non_numeric = [
        c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
    ]
    if non_numeric:
        raise TypeError(
            "Non-numeric model features. Apply the same preprocessing as "
            f"training first: {non_numeric[:20]}"
        )

    if X.isna().any().any():
        cols = X.columns[X.isna().any()].tolist()
        raise ValueError(
            "NaN values found. Apply the same missing-value handling as "
            f"training first. Affected features: {cols[:20]}"
        )

    probability = float(model.predict_proba(X)[0, 1])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError(f"Invalid probability returned by model: {probability}")
    return probability


if __name__ == "__main__":
    print("Import predict_interview_probability() and pass one engineered feature row.")

