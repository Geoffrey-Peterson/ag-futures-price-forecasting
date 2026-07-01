import os
import pandas as pd
import matplotlib.pyplot as plt

# ======================================================
# Configuration
# ======================================================

os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# ======================================================
# Correlation Analysis
# ======================================================

for commodity in commodities:

    print(f"\nAnalyzing {commodity}...")

    df = pd.read_csv(
        f"data/model/{commodity}_model.csv"
    )

    # Remove Date column if present
    if "Date" in df.columns:
        df = df.drop(columns=["Date"])

    # Correlation matrix
    corr = df.corr(numeric_only=True)

    # Save CSV
    csv_output = (
        f"outputs/tables/{commodity}_correlation_matrix.csv"
    )

    corr.to_csv(csv_output)

    # Plot heatmap
    plt.figure(figsize=(12, 10))

    im = plt.imshow(
        corr,
        interpolation="nearest",
        aspect="auto"
    )

    plt.colorbar(im)

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90,
        fontsize=8
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns,
        fontsize=8
    )

    plt.title(
        f"{commodity.capitalize()} Correlation Matrix"
    )

    plt.tight_layout()

    fig_output = (
        f"outputs/figures/{commodity}_correlation_matrix.png"
    )

    plt.savefig(
        fig_output,
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # High correlations
    # --------------------------------------------------

    print("\nHighly correlated feature pairs (|r| >= 0.90):")

    found = False

    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):

            value = corr.iloc[i, j]

            if abs(value) >= 0.90:

                found = True

                print(
                    f"{corr.columns[i]}  <->  "
                    f"{corr.columns[j]} : "
                    f"{value:.3f}"
                )

    if not found:
        print("None")

    print(f"\nSaved {csv_output}")
    print(f"Saved {fig_output}")

print("\n======================================")
print("Correlation analysis complete.")
print("======================================")