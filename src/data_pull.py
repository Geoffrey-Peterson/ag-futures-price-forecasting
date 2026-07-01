import os
import yfinance as yf
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

commodities = {
    "corn": "ZC=F",
    "soybeans": "ZS=F",
    "wheat": "ZW=F"
}

for name, ticker in commodities.items():

    print(f"Downloading {name}...")

    df = yf.download(
        ticker,
        start="2015-01-01",
        progress=False,
        auto_adjust=False
    )

    # If yfinance returns MultiIndex columns, flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Move the index into a normal Date column
    df = df.reset_index()

    # Keep only the columns we actually use
    df = df[
        [
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    ]

    df.to_csv(
        f"data/raw/{name}.csv",
        index=False
    )

    print(f"Saved data/raw/{name}.csv")

print("\nDownload complete!")