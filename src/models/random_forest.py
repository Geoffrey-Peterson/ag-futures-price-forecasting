import os
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Create output folders
os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/predictions", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

results = []

for commodity in commodities:

    print(f"\nRunning Random Forest for {commodity}...")

    # Load data
    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    features = [
        "lag1",
        "lag2",
        "vol20",
        "treasury10y_return_lag1",
        "dollar_index_return_lag1",
        "crude_oil_return_lag1",
        "gold_return_lag1"
    ]

    # Remove missing values
    df = df.dropna(subset=features + ["log_return"])

    X = df[features]
    y = df["log_return"]

    # Train/test split
    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    # Predictions
    predictions = model.predict(
        X_test
    )

    # Save predictions for Diebold-Mariano test
    prediction_df = pd.DataFrame({
        "Actual": y_test.values,
        "Prediction": predictions
    })

    prediction_df.to_csv(
        f"outputs/predictions/{commodity}_random_forest_predictions.csv",
        index=False
    )

    print(
        f"Saved outputs/predictions/{commodity}_random_forest_predictions.csv"
    )

    # Metrics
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

    benchmark_predictions = [0] * len(y_test)

    benchmark_mse = mean_squared_error(
        y_test,
        benchmark_predictions
    )

    results.append({
        "Commodity": commodity,
        "Model": "Random Forest",
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Benchmark_MSE": benchmark_mse
    })

# -----------------------------
# Save model results
# -----------------------------

results_df = pd.DataFrame(results)

master_file = "outputs/tables/all_model_results.csv"

if os.path.exists(master_file):

    existing = pd.read_csv(master_file)

    # Remove previous RF results
    existing = existing[
        existing["Model"] != "Random Forest"
    ]

    results_df = pd.concat(
        [existing, results_df],
        ignore_index=True
    )

results_df.to_csv(
    master_file,
    index=False
)

# Standalone RF results
results_df.to_csv(
    "outputs/tables/random_forest_results.csv",
    index=False
)

print("\nRandom Forest Results")
print(results_df.round(6))

print("\nSaved outputs/tables/random_forest_results.csv")
print("Updated outputs/tables/all_model_results.csv")