import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Commodities to analyze
commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# Store results
results = []

for commodity in commodities:

    print(f"\nRunning model for {commodity}...")

    # Load merged dataset
    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    # Features
    X = df[
        [
            "lag1",
            "lag2",
            "vol20",
            "treasury10y_return_lag1",
            "dollar_index_return_lag1",
            "crude_oil_return_lag1",
            "gold_return_lag1"
        ]
    ]

    # Target
    y = df["log_return"]

    # Train/Test Split
    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # Train Linear Regression
    model = LinearRegression()

    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    import os

    os.makedirs(
    "outputs/predictions",
    exist_ok=True
    )

    prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Prediction": predictions
}   )

    prediction_df.to_csv(
    f"outputs/predictions/{commodity}_linear_predictions.csv",
    index=False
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

    # Benchmark (predict zero return)
    benchmark_predictions = [0] * len(y_test)

    benchmark_mse = mean_squared_error(
        y_test,
        benchmark_predictions
    )

    # Save this commodity's results
    results.append(
        {
            "Commodity": commodity,
            "Model": "Linear Regression",
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Benchmark_MSE": benchmark_mse
        }
    )

# Convert to DataFrame
results_df = pd.DataFrame(results)

print("\nResults:")
print(results_df.round(6))

# Save results
results_df.to_csv(
    "outputs/tables/all_model_results.csv",
    index=False
)

print("\nSaved outputs/tables/all_model_results.csv")