import os
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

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
# VIF Analysis
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"Analyzing {commodity}")
    print("=" * 60)

    df = pd.read_csv(
        f"data/model/{commodity}_model.csv"
    )

    # Remove Date if present
    if "Date" in df.columns:
        df = df.drop(columns=["Date"])

    # Remove target
    X = df.drop(columns=[target])

    # Keep numeric predictors only
    X = X.select_dtypes(include="number")

    # Remove constant columns (zero variance)
    constant_columns = [
        c for c in X.columns
        if X[c].nunique() <= 1
    ]

    if constant_columns:
        print("\nRemoving constant columns:")
        print(constant_columns)
        X = X.drop(columns=constant_columns)

    # Compute VIF
    vif = pd.DataFrame({
        "Feature": X.columns,
        "VIF": [
            variance_inflation_factor(
                X.values,
                i
            )
            for i in range(len(X.columns))
        ]
    })

    vif = vif.sort_values(
        by="VIF",
        ascending=False
    )

    output = (
        f"outputs/tables/{commodity}_vif.csv"
    )

    vif.to_csv(
        output,
        index=False
    )

    print("\nVIF Results")
    print(vif.round(2))

    print("\nPotential multicollinearity (VIF ≥ 5):")

    high = vif[vif["VIF"] >= 5]

    if len(high):

        print(high.round(2))

    else:

        print("None")

    print(f"\nSaved {output}")

print("\n" + "=" * 60)
print("VIF Analysis Complete")
print("=" * 60)