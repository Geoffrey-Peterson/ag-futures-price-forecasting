import os
import pandas as pd

# ======================================================
# Configuration
# ======================================================

os.makedirs("data/model", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# ======================================================
# Baseline Features
# ======================================================

baseline_features = [

    "lag1",

    "lag2",

    "vol20",

    "treasury10y_change_lag1",

    "dollar_index_return_lag1",

    "crude_oil_return_lag1",

    "gold_return_lag1",

    "vix_return_lag1",

    "sp500_return_lag1",

    "natural_gas_return_lag1"

]

# ======================================================
# Variables that survived screening
# ======================================================

selected_features = {

    "corn": [

        # Add future accepted variables here

    ],

    "soybeans": [

        "production",

        "beginning_stocks",

        "ending_stocks",

        "imports",

        "fertilizer_return_lag1",

        "china_ip_return_lag1"

    ],

    "wheat": [

        # Add future accepted variables here

    ]

}

# ======================================================
# Target
# ======================================================

target = "log_return"

# ======================================================
# Build datasets
# ======================================================

for commodity in commodities:

    print(f"\nBuilding {commodity} model dataset...")

    df = pd.read_csv(
        f"data/raw/{commodity}_global.csv"
    )

    keep = (

        ["Date"]

        + baseline_features

        + selected_features[commodity]

        + [target]

    )

    keep = list(dict.fromkeys(keep))

    keep = [c for c in keep if c in df.columns]

    model_df = df[keep].copy()

    model_df = model_df.dropna()

    output = (
        f"data/model/{commodity}_model.csv"
    )

    model_df.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

    print(f"Rows: {len(model_df):,}")

    print(f"Columns: {len(model_df.columns)}")

print("\n======================================")
print("Master datasets created successfully.")
print("======================================")