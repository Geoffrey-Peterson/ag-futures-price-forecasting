import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("outputs/figures", exist_ok=True)

# Load results
df = pd.read_csv(
    "outputs/tables/all_model_results.csv"
)

# -----------------------------
# Comparison Table
# -----------------------------

comparison = df.pivot_table(
    index="Commodity",
    columns="Model",
    values="MSE"
)

comparison["Best Model"] = comparison.idxmin(axis=1)

print("\nModel Comparison\n")
print(comparison.round(6))

comparison.to_csv(
    "outputs/tables/model_comparison.csv"
)

# -----------------------------
# Grouped Bar Chart
# -----------------------------

plot_df = comparison.drop(
    columns=["Best Model"]
)

plot_df.plot(
    kind="bar",
    figsize=(10,6)
)

plt.title("Forecast Error by Commodity")

plt.ylabel("Mean Squared Error")

plt.xlabel("Commodity")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "outputs/figures/model_comparison.png",
    dpi=300
)

plt.close()

print(
    "\nSaved outputs/tables/model_comparison.csv"
)

print(
    "Saved outputs/figures/model_comparison.png"
)