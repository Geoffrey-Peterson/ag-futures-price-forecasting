import os
import joblib
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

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
# Train Models
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"Training OLS: {commodity}")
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
    # Chronological train/test split
    # --------------------------------------------------

    split = int(len(df) * 0.80)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # --------------------------------------------------
    # Train
    # --------------------------------------------------

    model = LinearRegression()

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = mse ** 0.5

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    # --------------------------------------------------
    # Directional Accuracy
    # --------------------------------------------------

    actual_direction = (y_test > 0).astype(int)

    predicted_direction = (
        predictions > 0
    ).astype(int)

    directional_accuracy = (
        actual_direction == predicted_direction
    ).mean()

    # --------------------------------------------------
    # Save predictions
    # --------------------------------------------------

    prediction_df = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": predictions

    })

    if dates is not None:

        prediction_df.insert(
            0,
            "Date",
            dates.iloc[split:].values
        )

    prediction_df.to_csv(

        f"outputs/predictions/{commodity}_ols_predictions.csv",

        index=False

    )

    # --------------------------------------------------
    # Save coefficients
    # --------------------------------------------------

    coef = pd.DataFrame({

        "Feature": X.columns,

        "Coefficient": model.coef_

    })

    coef = coef.sort_values(

        "Coefficient",

        key=abs,

        ascending=False

    )

    coef.to_csv(

        f"outputs/tables/{commodity}_ols_coefficients.csv",

        index=False

    )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

    joblib.dump(

        model,

        f"outputs/models/{commodity}_ols.pkl"

    )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    results.append({

        "Commodity": commodity,

        "Model": "OLS",

        "RMSE": rmse,

        "MAE": mae,

        "MSE": mse,

        "R2": r2,

        "Directional_Accuracy": directional_accuracy

    })

    print(f"RMSE : {rmse:.6f}")
    print(f"MAE  : {mae:.6f}")
    print(f"R²   : {r2:.4f}")
    print(f"Direction : {directional_accuracy:.3f}")

# ======================================================
# Save Summary
# ======================================================

results = pd.DataFrame(results)

results.to_csv(

    "outputs/tables/ols_results.csv",

    index=False

)

print("\n" + "=" * 60)
print(results.round(6))
print("=" * 60)