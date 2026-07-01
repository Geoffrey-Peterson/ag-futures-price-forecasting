import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ======================================================
# Configuration
# ======================================================

os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/predictions", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

target = "log_return"

# Candidate ridge penalties
alphas = np.logspace(-4, 4, 50)

results = []

# ======================================================
# Train Ridge Models
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"Training Ridge: {commodity}")
    print("=" * 60)

    df = pd.read_csv(
        f"data/model/{commodity}_model.csv"
    )

    if "Date" in df.columns:
        dates = df["Date"]
        X = df.drop(columns=["Date", target])
    else:
        dates = None
        X = df.drop(columns=[target])

    y = df[target]

    # --------------------------------------------------
    # Chronological split
    # --------------------------------------------------

    split = int(len(df) * 0.80)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # --------------------------------------------------
    # Ridge Pipeline
    # --------------------------------------------------

    tscv = TimeSeriesSplit(n_splits=5)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(
            alphas=alphas,
            cv=tscv
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    ridge = model.named_steps["ridge"]

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    direction = (
        (predictions > 0) ==
        (y_test.values > 0)
    ).mean()

    # --------------------------------------------------
    # Save predictions
    # --------------------------------------------------

    pred = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": predictions

    })

    if dates is not None:
        pred.insert(
            0,
            "Date",
            dates.iloc[split:].values
        )

    pred.to_csv(
        f"outputs/predictions/{commodity}_ridge_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # Save coefficients
    # --------------------------------------------------

    coef = pd.DataFrame({

        "Feature": X.columns,

        "Coefficient": ridge.coef_

    })

    coef = coef.sort_values(
        "Coefficient",
        key=abs,
        ascending=False
    )

    coef.to_csv(
        f"outputs/tables/{commodity}_ridge_coefficients.csv",
        index=False
    )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

    joblib.dump(
        model,
        f"outputs/models/{commodity}_ridge.pkl"
    )

    results.append({

        "Commodity": commodity,

        "Model": "Ridge",

        "Alpha": ridge.alpha_,

        "RMSE": rmse,

        "MAE": mae,

        "MSE": mse,

        "R2": r2,

        "Directional_Accuracy": direction

    })

    print(f"Alpha      : {ridge.alpha_:.6f}")
    print(f"RMSE       : {rmse:.6f}")
    print(f"MAE        : {mae:.6f}")
    print(f"R²         : {r2:.4f}")
    print(f"Direction  : {direction:.3f}")

# ======================================================
# Save Summary
# ======================================================

results = pd.DataFrame(results)

results.to_csv(
    "outputs/tables/ridge_results.csv",
    index=False
)

print("\n" + "=" * 60)
print(results.round(6))
print("=" * 60)