import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("outputs/figures", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(18,6),
    sharex=True
)

for ax, commodity in zip(axes, commodities):

    df = pd.read_csv(
        f"outputs/tables/{commodity}_feature_importance.csv",
        index_col=0
    )

    df.columns = ["Importance"]

    df = df.sort_values(
        "Importance",
        ascending=True
    )

    ax.barh(
        df.index,
        df["Importance"]
    )

    ax.set_title(
        commodity.capitalize()
    )

    ax.set_xlabel(
        "Importance"
    )

plt.suptitle(
    "Random Forest Feature Importance Across Commodities",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "outputs/figures/feature_importance_comparison.png",
    dpi=300
)

plt.close()

print(
    "Saved outputs/figures/feature_importance_comparison.png"
)