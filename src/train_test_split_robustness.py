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

splits = [
    0.7,
    0.8,
    0.9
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

results = []

for commodity in commodities:

    print(f"\nRunning {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    X = df[features]
    y = df["log_return"]

    for split_ratio in splits:

        split = int(len(df) * split_ratio)

        X_train = X.iloc[:split]
        X_test = X.iloc[split:]

        y_train = y.iloc[:split]
        y_test = y.iloc[split:]

        model = LinearRegression()

        model.fit(
            X_train,
            y_train
        )

        pred = model.predict(
            X_test
        )

        mse = mean_squared_error(
            y_test,
            pred
        )

        results.append({
            "Commodity": commodity,
            "Train_Split": int(split_ratio*100),
            "Test_Split": int((1-split_ratio)*100),
            "MSE": mse,
            "RMSE": mse**0.5,
            "MAE": mean_absolute_error(y_test, pred),
            "R2": r2_score(y_test, pred)
        })

results = pd.DataFrame(results)

print(results.round(6))

results.to_csv(
    "outputs/tables/train_test_split_results.csv",
    index=False
)

print("\nSaved train_test_split_results.csv")