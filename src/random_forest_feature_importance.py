import os
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

# ======================================================
# Configuration
# ======================================================

os.makedirs("outputs/tables", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

target = "log_return"

# ======================================================
# Random Forest Feature Importance
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"Random Forest Feature Importance: {commodity}")
    print("=" * 60)

    df = pd.read_csv(
        f"data/model/{commodity}_model.csv"
    )

    if "Date" in df.columns:
        df = df.drop(columns=["Date"])

    X = df.drop(columns=[target])
    X = X.select_dtypes(include="number")

    y = df[target]

    model = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    importance = pd.DataFrame({

        "Feature": X.columns,

        "Importance": model.feature_importances_

    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    print("\nTop Features:\n")

    print(importance)

    output = (
        f"outputs/tables/{commodity}_rf_importance.csv"
    )

    importance.to_csv(
        output,
        index=False
    )

    print(f"\nSaved {output}")

print("\n" + "=" * 60)
print("Random Forest Feature Importance Complete")
print("=" * 60)