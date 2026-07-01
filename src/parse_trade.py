import os
import pandas as pd

os.makedirs("data/raw/trade", exist_ok=True)

INPUT = "data/raw/trade/psd_alldata.csv"

df = pd.read_csv(INPUT)

commodities = {
    "corn": "Corn",
    "soybeans": "Oilseed, Soybean",
    "wheat": "Wheat"
}

attributes = [
    "Beginning Stocks",
    "Production",
    "Imports",
    "Exports",
    "Domestic Consumption",
    "Ending Stocks"
]

for output_name, commodity_name in commodities.items():

    print(f"\nProcessing {commodity_name}...")

    temp = df[
        (df["Commodity_Description"] == commodity_name) &
        (df["Attribute_Description"].isin(attributes))
    ].copy()

    # -----------------------------
    # Keep only WORLD observations.
    # If World doesn't exist, use United States.
    # -----------------------------

    if "World" in temp["Country_Name"].values:
        temp = temp[temp["Country_Name"] == "World"]
    elif "United States" in temp["Country_Name"].values:
        temp = temp[temp["Country_Name"] == "United States"]
    else:
        print("Available countries:")
        print(sorted(temp["Country_Name"].unique())[:20])
        raise ValueError(
            f"No World or United States records found for {commodity_name}"
        )

    temp["Value"] = pd.to_numeric(
        temp["Value"],
        errors="coerce"
    )

    temp = temp.pivot_table(
        index="Market_Year",
        columns="Attribute_Description",
        values="Value",
        aggfunc="first"
    ).reset_index()

    temp.columns.name = None

    temp.columns = [
        c.lower().replace(" ", "_")
        for c in temp.columns
    ]

    output = f"data/raw/trade/{output_name}_trade.csv"

    temp.to_csv(
        output,
        index=False
    )

    print(temp.head())

    print(f"Saved {output}")

print("\nFinished.")