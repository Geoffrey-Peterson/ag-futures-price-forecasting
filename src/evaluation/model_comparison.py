import os
import pandas as pd

os.makedirs("outputs/tables", exist_ok=True)

# ------------------------------------------------------
# Load results
# ------------------------------------------------------

ols = pd.read_csv("outputs/tables/ols_results.csv")
ridge = pd.read_csv("outputs/tables/ridge_results.csv")
lasso = pd.read_csv("outputs/tables/lasso_results.csv")
elastic = pd.read_csv("outputs/tables/elastic_net_results.csv")

comparison = pd.concat(
    [ols, ridge, lasso, elastic],
    ignore_index=True,
    sort=False
)

comparison = comparison.sort_values(
    ["Commodity", "RMSE"]
)

comparison.to_csv(
    "outputs/tables/linear_model_comparison.csv",
    index=False
)

print("\n================ Linear Model Comparison ================\n")

for commodity in comparison["Commodity"].unique():

    print(f"\n{commodity.upper()}")

    cols = [
        "Model",
        "RMSE",
        "MAE",
        "R2",
        "Directional_Accuracy"
    ]

    print(
        comparison[
            comparison["Commodity"] == commodity
        ][cols].round(6)
    )

print("\nSaved outputs/tables/linear_model_comparison.csv")