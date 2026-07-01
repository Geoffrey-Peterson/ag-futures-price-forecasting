import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("outputs/figures", exist_ok=True)

df = pd.read_csv(
    "outputs/tables/forecast_horizon_results.csv"
)

plt.figure(figsize=(10,6))

for commodity in df["Commodity"].unique():

    subset = df[df["Commodity"] == commodity]

    plt.plot(
        subset["Horizon"],
        subset["MSE"],
        marker="o",
        linewidth=2,
        label=commodity.capitalize()
    )

plt.title("Forecast Horizon Robustness")

plt.xlabel("Forecast Horizon (Days)")

plt.ylabel("Mean Squared Error")

plt.xticks([1, 5, 10])

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/figures/forecast_horizon.png",
    dpi=300
)

plt.show()

print("Saved outputs/figures/forecast_horizon.png")