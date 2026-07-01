import os
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit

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
# LASSO Feature Selection
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"LASSO Feature Selection: {commodity}")
    print("=" * 60)

    df = pd.read_csv(
        f"data/model/{commodity}_model.csv"
    )

    if "Date" in df.columns:
        df = df.drop(columns=["Date"])

    X = df.drop(columns=[target])

    y = df[target]

    # Keep numeric columns only
    X = X.select_dtypes(include="number")

    # --------------------------------------------------
    # Standardize predictors
    # --------------------------------------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # --------------------------------------------------
    # Time Series Cross Validation
    # --------------------------------------------------

    tscv = TimeSeriesSplit(
        n_splits=5
    )

    # --------------------------------------------------
    # LASSO CV
    # --------------------------------------------------

    model = LassoCV(

        cv=tscv,

        random_state=42,

        max_iter=100000

    )

    model.fit(

        X_scaled,

        y

    )

    coefficients = pd.DataFrame({

        "Feature": X.columns,

        "Coefficient": model.coef_

    })

    coefficients["Selected"] = (

        coefficients["Coefficient"] != 0

    )

    coefficients = coefficients.sort_values(

        by="Coefficient",

        key=abs,

        ascending=False

    )

    print(f"\nOptimal alpha: {model.alpha_:.8f}")

    print("\nSelected Features:\n")

    print(

        coefficients[
            coefficients["Selected"]
        ]

    )

    output = (

        f"outputs/tables/{commodity}_lasso.csv"

    )

    coefficients.to_csv(

        output,

        index=False

    )

    print(f"\nSaved {output}")

print("\n" + "=" * 60)
print("LASSO Feature Selection Complete")
print("=" * 60)