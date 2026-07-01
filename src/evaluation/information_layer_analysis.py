import os
import pandas as pd

# ======================================================
# Configuration
# ======================================================

TABLE_DIR = "outputs/tables"

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# ------------------------------------------------------
# Feature Groups
# ------------------------------------------------------

layers = {

    "Market History": [

        "lag1",
        "lag2",
        "vol20"

    ],

    "Financial Markets": [

        "treasury10y_change_lag1",
        "dollar_index_return_lag1",
        "crude_oil_return_lag1",
        "gold_return_lag1",
        "vix_return_lag1",
        "sp500_return_lag1",
        "natural_gas_return_lag1"

    ],

    "Agricultural Fundamentals": [

        "production",
        "beginning_stocks",
        "ending_stocks",
        "imports",
        "exports",
        "domestic_consumption"

    ],

    "Global Macro": [

        "fertilizer_return_lag1",
        "china_ip_return_lag1",
        "commodity_index_return_lag1",
        "oecd_ip_return_lag1"

    ]

}

summary = []

# ======================================================
# Aggregate Random Forest Importance
# ======================================================

for commodity in commodities:

    print("\n" + "="*60)
    print(commodity.upper())
    print("="*60)

    importance = pd.read_csv(

        f"{TABLE_DIR}/{commodity}_rf_importance.csv"

    )

    total = importance["Importance"].sum()

    for layer, features in layers.items():

        contribution = (

            importance[
                importance["Feature"].isin(features)
            ]["Importance"]

            .sum()

        )

        pct = contribution / total * 100

        summary.append({

            "Commodity": commodity,

            "Layer": layer,

            "Importance": contribution,

            "Percent": pct

        })

# ======================================================
# Save
# ======================================================

summary = pd.DataFrame(summary)

summary.to_csv(

    f"{TABLE_DIR}/information_layer_contributions.csv",

    index=False

)

print("\n")
print(summary.round(2))

print("\nSaved:",
      f"{TABLE_DIR}/information_layer_contributions.csv")