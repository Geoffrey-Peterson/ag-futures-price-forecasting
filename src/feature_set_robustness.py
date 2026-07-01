import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

print("Starting feature set robustness...")

FEATURE_SETS = {
    "A_Lags": [
        "lag1",
        "lag2"
    ],
    "B_LagsVol": [
        "lag1",
        "lag2",
        "vol20"
    ],
    "C_Full": [
        "lag1",
        "lag2",
        "vol20",
        "treasury10y_return_lag1",
        "dollar_index_return_lag1",
        "crude_oil_return_lag1",
        "gold_return_lag1"
    ]
}

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

results = []

for commodity in commodities:

    print(f"\nRunning {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    y = df["log_return"]

    split = int(len(df) * 0.8)

    for feature_name, features in FEATURE_SETS.items():

        print(f"   Testing {feature_name}")

        X = df[features]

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
            "Feature_Set": feature_name,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

results_df = pd.DataFrame(results)

print("\nResults")
print(results_df)

results_df.to_csv(
    "outputs/tables/feature_set_robustness.csv",
    index=False
)

print("\nSaved outputs/tables/feature_set_robustness.csv")