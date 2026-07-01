import os
import pandas as pd
import matplotlib.pyplot as plt

# Make sure output folder exists
os.makedirs("outputs/figures", exist_ok=True)

# Load evaluation results
results = pd.read_csv(
    "outputs/tables/evaluation_results.csv"
)

plt.figure(figsize=(8,5))

plt.bar(
    results["Commodity"],
    results["MSE"]
)

plt.title("Linear Regression Forecast Error")

plt.xlabel("Commodity")

plt.ylabel("Mean Squared Error")

plt.tight_layout()

plt.savefig(
    "outputs/figures/model_comparison.png",
    dpi=300
)

plt.show()

print("Saved outputs/figures/model_comparison.png")