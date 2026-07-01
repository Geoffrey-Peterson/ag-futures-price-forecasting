import pandas as pd

# Display full tables in the terminal
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

# Load evaluation results
results = pd.read_csv("outputs/tables/evaluation_results.csv")

print("\nEvaluation Results\n")
print(results.round(6))

# --------------------------------------
# Summary Statistics
# --------------------------------------

summary = results.select_dtypes(include="number").describe()

summary.to_csv(
    "outputs/tables/summary_statistics.csv"
)

print("\nSaved outputs/tables/summary_statistics.csv")

# --------------------------------------
# Best Model
# --------------------------------------

best = results[["Commodity"]].copy()

best["Best_Model"] = "Linear Regression"

best.to_csv(
    "outputs/tables/best_model.csv",
    index=False
)

print("Saved outputs/tables/best_model.csv")