import pandas as pd

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

frames = []

for commodity in commodities:

    df = pd.read_csv(
        f"outputs/tables/{commodity}_feature_importance.csv",
        index_col=0
    )

    df.columns = ["Importance"]

    df["Commodity"] = commodity

    frames.append(df)

importance = pd.concat(frames)

importance = importance.reset_index()

importance.columns = [
    "Feature",
    "Importance",
    "Commodity"
]

pivot = importance.pivot_table(
    index="Feature",
    columns="Commodity",
    values="Importance"
)

print("\nFeature Importance Comparison\n")
print(pivot.round(3))

pivot.to_csv(
    "outputs/tables/feature_importance_summary.csv"
)

print(
    "\nSaved outputs/tables/feature_importance_summary.csv"
)