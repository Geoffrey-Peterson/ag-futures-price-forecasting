import os
import pandas as pd
from dieboldmariano import dm_test

os.makedirs("outputs/tables", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

comparisons = [
    ("linear", "random_forest"),
    ("linear", "arima"),
    ("random_forest", "arima")
]

results = []

for commodity in commodities:

    print(f"\nTesting {commodity}...")

    for model1, model2 in comparisons:

        file1 = (
            f"outputs/predictions/{commodity}_{model1}_predictions.csv"
        )

        file2 = (
            f"outputs/predictions/{commodity}_{model2}_predictions.csv"
        )

        if not (
            os.path.exists(file1)
            and
            os.path.exists(file2)
        ):
            print(
                f"Skipping {commodity}: {model1} vs {model2}"
            )
            continue

        df1 = pd.read_csv(file1)
        df2 = pd.read_csv(file2)

        dm_stat, p_value = dm_test(
            df1["Actual"],
            df1["Prediction"],
            df2["Prediction"],
            h=1
        )

        results.append({
            "Commodity": commodity,
            "Model_1": model1,
            "Model_2": model2,
            "DM_Statistic": dm_stat,
            "P_Value": p_value,
            "Significant": p_value < 0.05
        })

results = pd.DataFrame(results)

print("\nDiebold-Mariano Results\n")
print(results.round(4))

results.to_csv(
    "outputs/tables/diebold_mariano_results.csv",
    index=False
)

print(
    "\nSaved outputs/tables/diebold_mariano_results.csv"
)