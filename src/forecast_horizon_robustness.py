import os
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

os.makedirs("outputs/tables", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

features = [
    "lag1",
    "lag2",
    "vol20",
    "treasury10y_return_lag1",
    "dollar_index_return_lag1",
    "crude_oil_return_lag1",
    "gold_return_lag1"
]

horizons = [1, 5, 10]

results = []

for commodity in commodities:

    print(f"\nRunning {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    for horizon in horizons:

        print(f"   Horizon = {horizon} day(s)")

        temp = df.copy()

        # Future return to predict
        temp["target"] = temp["log_return"].shift(-horizon)

        temp = temp.dropna()

        X = temp[features]
        y = temp["target"]

        split = int(len(temp) * 0.8)

        X_train = X.iloc[:split]
        X_test = X.iloc[split:]

        y_train = y.iloc[:split]
        y_test = y.iloc[split:]

        model = LinearRegression()

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )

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

        results.append({
            "Commodity": commodity,
            "Horizon": horizon,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

results_df = pd.DataFrame(results)

print("\nForecast Horizon Results\n")
print(results_df.round(6))

results_df.to_csv(
    "outputs/tables/forecast_horizon_results.csv",
    index=False
)

print(
    "\nSaved outputs/tables/forecast_horizon_results.csv"
)