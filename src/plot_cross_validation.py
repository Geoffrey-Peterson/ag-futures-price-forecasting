import os
import pandas as pd
import matplotlib.pyplot as plt

# Create output folder if it doesn't exist
os.makedirs("outputs/figures", exist_ok=True)

# Load cross-validation results
df = pd.read_csv(
    "outputs/tables/time_series_cv.csv"
)

# -----------------------------
# Plot 1: MSE Across Folds
# -----------------------------
plt.figure(figsize=(10, 6))

for commodity in df["Commodity"].unique():

    subset = df[df["Commodity"] == commodity]

    plt.plot(
        subset["Fold"],
        subset["MSE"],
        marker="o",
        linewidth=2,
        label=commodity.capitalize()
    )

plt.title("Time-Series Cross-Validation MSE")
plt.xlabel("Fold")
plt.ylabel("Mean Squared Error")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/figures/cv_mse.png",
    dpi=300
)

plt.close()

# -----------------------------
# Plot 2: R² Across Folds
# -----------------------------
plt.figure(figsize=(10, 6))

for commodity in df["Commodity"].unique():

    subset = df[df["Commodity"] == commodity]

    plt.plot(
        subset["Fold"],
        subset["R2"],
        marker="o",
        linewidth=2,
        label=commodity.capitalize()
    )

plt.title("Time-Series Cross-Validation R²")
plt.xlabel("Fold")
plt.ylabel("R²")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/figures/cv_r2.png",
    dpi=300
)

plt.close()

# -----------------------------
# Plot 3: Boxplot of MSE
# -----------------------------
plt.figure(figsize=(8, 6))

df.boxplot(column="MSE", by="Commodity")

plt.title("Distribution of MSE Across Cross-Validation Folds")
plt.suptitle("")
plt.xlabel("Commodity")
plt.ylabel("Mean Squared Error")

plt.tight_layout()

plt.savefig(
    "outputs/figures/cv_mse_boxplot.png",
    dpi=300
)

plt.close()

print("Saved:")
print("outputs/figures/cv_mse.png")
print("outputs/figures/cv_r2.png")
print("outputs/figures/cv_mse_boxplot.png")