import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LassoCV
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

results = []

# ======================================================
# Train LASSO Models
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"Training LASSO: {commodity}")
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
    # Chronological Split
    # --------------------------------------------------

    split = int(len(df) * 0.80)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # --------------------------------------------------
    # LASSO Pipeline
    # --------------------------------------------------

    tscv = TimeSeriesSplit(n_splits=5)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", LassoCV(
            cv=tscv,
            random_state=42,
            max_iter=100000
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    lasso = model.named_steps["lasso"]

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
    # Save Predictions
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
        f"outputs/predictions/{commodity}_lasso_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # Save Coefficients
    # --------------------------------------------------

    coef = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": lasso.coef_
    })

    coef["Selected"] = coef["Coefficient"] != 0

    coef = coef.sort_values(
        "Coefficient",
        key=abs,
        ascending=False
    )

    coef.to_csv(
        f"outputs/tables/{commodity}_lasso_coefficients.csv",
        index=False
    )

    # --------------------------------------------------
    # Save Model
    # --------------------------------------------------

    joblib.dump(
        model,
        f"outputs/models/{commodity}_lasso.pkl"
    )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    results.append({

        "Commodity": commodity,

        "Model": "LASSO",

        "Alpha": lasso.alpha_,

        "Selected_Features": int(
            np.sum(lasso.coef_ != 0)
        ),

        "RMSE": rmse,

        "MAE": mae,

        "MSE": mse,

        "R2": r2,

        "Directional_Accuracy": direction

    })

    print(f"Alpha      : {lasso.alpha_:.6f}")
    print(f"Selected   : {np.sum(lasso.coef_ != 0)} features")
    print(f"RMSE       : {rmse:.6f}")
    print(f"MAE        : {mae:.6f}")
    print(f"R²         : {r2:.4f}")
    print(f"Direction  : {direction:.3f}")

# ======================================================
# Save Summary
# ======================================================

results = pd.DataFrame(results)

results.to_csv(
    "outputs/tables/lasso_results.csv",
    index=False
)

print("\n" + "=" * 60)
print(results.round(6))
print("=" * 60)