import os
import pandas as pd

# ======================================================
# Configuration
# ======================================================

TABLE_DIR = "outputs/tables"

FILES = {

    "OLS": "ols_results.csv",

    "Ridge": "ridge_results.csv",

    "LASSO": "lasso_results.csv",

    "Elastic Net": "elastic_net_results.csv",

    "Random Forest": "random_forest_results.csv",

    "XGBoost": "xgboost_results.csv",

    "LightGBM": "lightgbm_results.csv",

    "CatBoost": "catboost_results.csv"

}

os.makedirs(TABLE_DIR, exist_ok=True)

# ======================================================
# Load Results
# ======================================================

results = []

for model_name, filename in FILES.items():

    path = os.path.join(
        TABLE_DIR,
        filename
    )

    if not os.path.exists(path):

        print(f"Missing: {filename}")

        continue

    df = pd.read_csv(path)

    df["Model"] = model_name

    results.append(df)

# ======================================================
# Combine
# ======================================================

benchmark = pd.concat(
    results,
    ignore_index=True
)

# ======================================================
# Rankings
# ======================================================

benchmark["RMSE_Rank"] = (
    benchmark.groupby("Commodity")["RMSE"]
    .rank(method="min")
)

benchmark["MAE_Rank"] = (
    benchmark.groupby("Commodity")["MAE"]
    .rank(method="min")
)

benchmark["R2_Rank"] = (
    benchmark.groupby("Commodity")["R2"]
    .rank(
        method="min",
        ascending=False
    )
)

benchmark["Direction_Rank"] = (
    benchmark.groupby("Commodity")[
        "Directional_Accuracy"
    ]
    .rank(
        method="min",
        ascending=False
    )
)

# ======================================================
# Overall Score
# ======================================================

benchmark["Overall_Score"] = (

    benchmark["RMSE_Rank"]

    +

    benchmark["MAE_Rank"]

    +

    benchmark["R2_Rank"]

    +

    benchmark["Direction_Rank"]

)

benchmark = benchmark.sort_values(

    [

        "Commodity",

        "Overall_Score",

        "RMSE"

    ]

)

# ======================================================
# Save
# ======================================================

output = os.path.join(
    TABLE_DIR,
    "model_benchmark.csv"
)

benchmark.to_csv(
    output,
    index=False
)

# ======================================================
# Display
# ======================================================

print("\n" + "=" * 70)
print("MODEL BENCHMARK")
print("=" * 70)

for commodity in benchmark["Commodity"].unique():

    print("\n")
    print("=" * 70)
    print(commodity.upper())
    print("=" * 70)

    cols = [

        "Model",

        "RMSE",

        "MAE",

        "R2",

        "Directional_Accuracy",

        "Overall_Score"

    ]

    print(

        benchmark[
            benchmark["Commodity"] == commodity
        ][cols].round(6)

    )

print("\nSaved:", output)