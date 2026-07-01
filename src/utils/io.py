import os
import joblib
import pandas as pd

from src.utils.config import (
    MODEL_DIR,
    PREDICTION_DIR,
    TABLE_DIR
)

# ======================================================
# Create output directories
# ======================================================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PREDICTION_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# ======================================================
# Save Predictions
# ======================================================

def save_predictions(
    commodity,
    model_name,
    y_true,
    predictions,
    dates=None,
    split=None
):

    df = pd.DataFrame({
        "Actual": y_true.values,
        "Predicted": predictions
    })

    if dates is not None:

        df.insert(
            0,
            "Date",
            dates.iloc[split:].values
        )

    df.to_csv(
        f"{PREDICTION_DIR}/{commodity}_{model_name}_predictions.csv",
        index=False
    )

# ======================================================
# Save Model
# ======================================================

def save_model(
    model,
    commodity,
    model_name
):

    joblib.dump(
        model,
        f"{MODEL_DIR}/{commodity}_{model_name}.pkl"
    )

# ======================================================
# Save Coefficients / Feature Importance
# ======================================================

def save_coefficients(
    values,
    features,
    commodity,
    model_name,
    column_name="Coefficient"
):

    df = pd.DataFrame({
        "Feature": features,
        column_name: values
    })

    df.to_csv(
        f"{TABLE_DIR}/{commodity}_{model_name}_coefficients.csv",
        index=False
    )