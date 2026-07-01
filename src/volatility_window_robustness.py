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

volatility_windows = [10, 20, 30, 60]

macro_features = [
    "treasury10y_return_lag1",
    "dollar_index_return_lag1",
    "crude_oil_return_lag1",
    "gold_return_lag1"
]

results = []

for commodity in commodities:

    print(f"\nRunning {commodity}...")

    df = pd.read_csv(f"data/raw/{commodity}_macro.csv")

    for window in volatility_windows:

        vol = f"vol{window}"

        features = [
            "lag1",
            "lag2",
            vol
        ] + macro_features

        temp = df.dropna(subset=features + ["log_return"])

        X = temp[features]
        y = temp["log_return"]

        split = int(len(temp) * 0.8)

        X_train = X.iloc[:split]
        X_test = X.iloc[split:]

        y_train = y.iloc[:split]
        y_test = y.iloc[split:]

        model = LinearRegression()

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        mse = mean_squared_error(y_test, pred)

        results.append({
            "Commodity": commodity,
            "Window": window,
            "MSE": mse,
            "RMSE": mse**0.5,
            "MAE": mean_absolute_error(y_test, pred),
            "R2": r2_score(y_test, pred)
        })

results = pd.DataFrame(results)

print(results.round(6))

results.to_csv(
    "outputs/tables/volatility_window_results.csv",
    index=False
)

print("\nSaved volatility_window_results.csv")