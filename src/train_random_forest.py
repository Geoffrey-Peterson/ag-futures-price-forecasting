import os
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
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

    print(f"\nRunning Random Forest for {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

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

    y = df["log_return"]

    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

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

    results.append(
        {
            "Commodity": commodity,
            "Model": "Random Forest",
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Benchmark_MSE": None
        }
    )

results_df = pd.DataFrame(results)

master_file = "outputs/tables/all_model_results.csv"

if os.path.exists(master_file):

    existing = pd.read_csv(master_file)

    # Remove any old Random Forest results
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

print("\nUpdated outputs/tables/all_model_results.csv")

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

import pandas as pd

results = pd.DataFrame({
    "Commodity": ["corn"],
    "Model": ["Random Forest"],
    "MSE": [mse]
})

results.to_csv(
    "outputs/tables/random_forest_results.csv",
    index=False
)

print(results)
print("\nSaved outputs/tables/random_forest_results.csv")