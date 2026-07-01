import os
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

trade_columns = [
    "beginning_stocks",
    "production",
    "imports",
    "exports",
    "domestic_consumption",
    "ending_stocks"
]

for commodity in commodities:

    print(f"\nProcessing {commodity}...")

    price = pd.read_csv(
        f"data/raw/{commodity}_weather.csv"
    )

    trade = pd.read_csv(
        f"data/raw/trade/{commodity}_trade.csv"
    )

    price["Date"] = pd.to_datetime(
        price["Date"]
    )

    trade["Date"] = pd.to_datetime(
        trade["market_year"].astype(str) + "-09-01"
    )

    keep = ["Date"] + trade_columns

    trade = trade[keep]

    merged = pd.merge_asof(
        price.sort_values("Date"),
        trade.sort_values("Date"),
        on="Date",
        direction="backward"
    )

    merged[trade_columns] = (
        merged[trade_columns]
        .ffill()
    )

    output = (
        f"data/raw/{commodity}_trade.csv"
    )

    merged.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

print("\nFinished merging trade variables.")