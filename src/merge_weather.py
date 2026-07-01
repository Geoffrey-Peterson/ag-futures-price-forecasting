import os
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

# =====================================================
# Load ENSO Data
# =====================================================

enso = pd.read_csv("data/raw/weather/oni.csv")

enso["Date"] = pd.to_datetime(
    enso["Date"]
).dt.normalize()

enso["oni_lag1"] = enso["oni"].shift(1)

enso = enso[
    [
        "Date",
        "oni_lag1"
    ]
].copy()

# =====================================================
# Commodities
# =====================================================

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# =====================================================
# Merge
# =====================================================

for commodity in commodities:

    print(f"\nProcessing {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_usda.csv"
    )

    df["Date"] = pd.to_datetime(
        df["Date"]
    ).dt.normalize()

    # Make absolutely sure merge keys match
    df["Date"] = df["Date"].astype("datetime64[ns]")
    enso["Date"] = enso["Date"].astype("datetime64[ns]")

    df = df.sort_values("Date").reset_index(drop=True)
    enso_sorted = enso.sort_values("Date").reset_index(drop=True)

    merged = pd.merge_asof(
        df,
        enso_sorted,
        on="Date",
        direction="backward"
    )

    merged["oni_lag1"] = (
        merged["oni_lag1"]
        .ffill()
    )

    output = (
        f"data/raw/{commodity}_weather.csv"
    )

    merged.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

print("\nFinished merging weather variables.")