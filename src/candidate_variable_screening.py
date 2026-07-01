import os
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

os.makedirs("outputs/tables", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

target = "log_return"

# ======================================================
# Baseline Features
# ======================================================

baseline_features = [

    "lag1",

    "lag2",

    "vol20",

    "treasury10y_change_lag1",

    "dollar_index_return_lag1",

    "crude_oil_return_lag1",

    "gold_return_lag1",

    "vix_return_lag1",

    "sp500_return_lag1",

    "natural_gas_return_lag1"

]

# ======================================================
# Candidate Variables
# ======================================================

candidate_variables = [

    "oecd_ip_return_lag1"

]

results = []

# ======================================================
# Screening Loop
# ======================================================

for commodity in commodities:

    print(f"\n{'='*60}")
    print(f"Screening {commodity}")
    print(f"{'='*60}")

    df = pd.read_csv(
        f"data/raw/{commodity}_global.csv"
    )

    # --------------------------------------------------
    # Baseline Model
    # --------------------------------------------------

    baseline = df.dropna(
        subset=baseline_features + [target]
    )

    X = baseline[
        baseline_features
    ]

    y = baseline[
        target
    ]

    split = int(
        len(baseline) * 0.8
    )

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = LinearRegression()

    model.fit(
        X_train,
        y_train
    )

    baseline_predictions = model.predict(
        X_test
    )

    baseline_mse = mean_squared_error(
        y_test,
        baseline_predictions
    )

    baseline_rmse = baseline_mse ** 0.5

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    baseline_r2 = r2_score(
        y_test,
        baseline_predictions
    )

    print(f"Baseline MSE : {baseline_mse:.8f}")

    # --------------------------------------------------
    # Candidate Variables
    # --------------------------------------------------

    for variable in candidate_variables:

        print(f"Testing {variable}")

        features = baseline_features + [variable]

        temp = df.dropna(
            subset=features + [target]
        )

        if len(temp) < 50:

            print("Skipped (insufficient observations)")
            continue

        X = temp[
            features
        ]

        y = temp[
            target
        ]

        split = int(
            len(temp) * 0.8
        )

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

        delta_mse = mse - baseline_mse
        delta_rmse = rmse - baseline_rmse
        delta_mae = mae - baseline_mae
        delta_r2 = r2 - baseline_r2

        keep = delta_mse < 0

        results.append({

            "Commodity": commodity,

            "Candidate": variable,

            "Baseline_MSE": baseline_mse,
            "New_MSE": mse,
            "Delta_MSE": delta_mse,

            "Baseline_RMSE": baseline_rmse,
            "New_RMSE": rmse,
            "Delta_RMSE": delta_rmse,

            "Baseline_MAE": baseline_mae,
            "New_MAE": mae,
            "Delta_MAE": delta_mae,

            "Baseline_R2": baseline_r2,
            "New_R2": r2,
            "Delta_R2": delta_r2,

            "Keep": keep

        })

# ======================================================
# Save Results
# ======================================================

results = pd.DataFrame(results)

results = results.sort_values(
    [
        "Commodity",
        "Delta_MSE"
    ]
)

output = (
    "outputs/tables/"
    "candidate_variable_screening.csv"
)

results.to_csv(
    output,
    index=False
)

print("\n")
print("=" * 60)
print("Candidate Variable Screening Results")
print("=" * 60)
print(results.round(6))

print(f"\nSaved {output}")