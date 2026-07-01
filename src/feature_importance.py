import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

os.makedirs("outputs/figures", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

for commodity in commodities:

    print(f"Calculating feature importance for {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    features = [
        "lag1",
        "lag2",
        "vol20",
        "treasury10y_return_lag1",
        "dollar_index_return_lag1",
        "crude_oil_return_lag1",
        "gold_return_lag1"
    ]

    X = df[features]

    y = df["log_return"]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    importance = pd.Series(
        model.feature_importances_,
        index=features
    )

    importance = importance.sort_values()

    plt.figure(figsize=(8,6))

    importance.plot(
        kind="barh"
    )

    plt.title(
        f"{commodity.capitalize()} Feature Importance"
    )

    plt.xlabel("Importance")

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{commodity}_feature_importance.png",
        dpi=300
    )

    plt.close()

    importance.to_csv(
        f"outputs/tables/{commodity}_feature_importance.csv"
    )

print("\nFeature importance analysis complete.")