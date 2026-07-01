import os
import pandas as pd

from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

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
# RFE
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"RFE Feature Selection: {commodity}")
    print("=" * 60)

    df = pd.read_csv(
        f"data/model/{commodity}_model.csv"
    )

    if "Date" in df.columns:
        df = df.drop(columns=["Date"])

    X = df.drop(columns=[target])

    X = X.select_dtypes(include="number")

    y = df[target]

    # ---------------------------------------------
    # Standardize
    # ---------------------------------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # ---------------------------------------------
    # Select half of predictors
    # ---------------------------------------------

    n_features = max(
        1,
        len(X.columns) // 2
    )

    estimator = LinearRegression()

    selector = RFE(

        estimator=estimator,

        n_features_to_select=n_features

    )

    selector.fit(

        X_scaled,

        y

    )

    results = pd.DataFrame({

        "Feature": X.columns,

        "Selected": selector.support_,

        "Ranking": selector.ranking_

    })

    results = results.sort_values(

        ["Ranking", "Feature"]

    )

    print(f"\nSelected {n_features} features:\n")

    print(

        results[
            results["Selected"]
        ]

    )

    output = (

        f"outputs/tables/{commodity}_rfe.csv"

    )

    results.to_csv(

        output,

        index=False

    )

    print(f"\nSaved {output}")

print("\n" + "=" * 60)
print("RFE Complete")
print("=" * 60)