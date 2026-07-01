import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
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

# Five expanding-window splits
tscv = TimeSeriesSplit(n_splits=5)

for commodity in commodities:

    print(f"\nCross-validating {commodity}...")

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

    fold = 1

    for train_index, test_index in tscv.split(X):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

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

        results.append(
            {
                "Commodity": commodity,
                "Fold": fold,
                "MSE": mse,
                "RMSE": rmse,
                "MAE": mae,
                "R2": r2
            }
        )

        fold += 1

results_df = pd.DataFrame(results)

print("\nCross-Validation Results\n")
print(results_df)

results_df.to_csv(
    "outputs/tables/time_series_cv.csv",
    index=False
)

summary = (
    results_df
    .groupby("Commodity")
    .agg(
        Mean_MSE=("MSE", "mean"),
        Std_MSE=("MSE", "std"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_MAE=("MAE", "mean"),
        Mean_R2=("R2", "mean")
    )
)

print("\nSummary\n")
print(summary.round(6))

summary.to_csv(
    "outputs/tables/time_series_cv_summary.csv"
)

print("\nSaved cross-validation results.")