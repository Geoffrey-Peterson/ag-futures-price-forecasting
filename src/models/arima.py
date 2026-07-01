import os
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

results = []

for commodity in commodities:

    print(f"\nRunning ARIMA for {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_features.csv"
    )

    returns = df["log_return"]

    split = int(len(df) * 0.8)

    train = returns.iloc[:split]
    test = returns.iloc[split:]

    model = ARIMA(
        train,
        order=(1, 0, 0)
    )

    model_fit = model.fit()

    predictions = model_fit.forecast(
        steps=len(test)
    )

    os.makedirs(
        "outputs/predictions",
        exist_ok=True
    )

    prediction_df = pd.DataFrame({
        "Actual": test.values,
        "Prediction": predictions
    })

    prediction_df.to_csv(
        f"outputs/predictions/{commodity}_arima_predictions.csv",
        index=False
    )

    mse = mean_squared_error(
        test,
        predictions
    )

    rmse = mse ** 0.5

    mae = mean_absolute_error(
        test,
        predictions
    )

    r2 = r2_score(
        test,
        predictions
    )

    results.append({
        "Commodity": commodity,
        "Model": "ARIMA",
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Benchmark_MSE": None
    })

results_df = pd.DataFrame(results)

# Append to master results file if it already exists
master_file = "outputs/tables/all_model_results.csv"

if os.path.exists(master_file):

    existing = pd.read_csv(master_file)

    existing = existing[
        existing["Model"] != "ARIMA"
    ]

    results_df = pd.concat(
        [existing, results_df],
        ignore_index=True
    )

results_df.to_csv(
    master_file,
    index=False
)

print("\nUpdated outputs/tables/all_model_results.csv")