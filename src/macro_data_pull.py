import os
import pandas as pd
import yfinance as yf
from pandas_datareader import data as web

# ======================================================
# Configuration
# ======================================================

START_DATE = "2015-01-01"

os.makedirs("data/raw", exist_ok=True)

# ======================================================
# Yahoo Finance Variables
# ======================================================

yahoo_series = {
    "dollar_index": "DX-Y.NYB",
    "crude_oil": "CL=F",
    "gold": "GC=F",
    "vix": "^VIX",
    "sp500": "^GSPC",

    # Agricultural Fundamentals
    "natural_gas": "NG=F",
    
}

# ======================================================
# Download Yahoo Finance Data
# ======================================================

for name, ticker in yahoo_series.items():

    print(f"\nDownloading {name}...")

    df = yf.download(
        ticker,
        start=START_DATE,
        auto_adjust=False,
        progress=False
    )

    if df.empty:
        print(f"Failed to download {name}")
        continue

    # Flatten MultiIndex columns if necessary
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()

    keep_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    df = df[keep_columns]

    output = f"data/raw/{name}.csv"

    df.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

# ======================================================
# FRED Variables
# ======================================================

fred_series = {
    "treasury10y": "DGS10",

    # These remain downloaded even though they are
    # not currently used. They may be useful later.
    "treasury2y": "DGS2",
    "inflation": "CPIAUCSL"
}

# ======================================================
# Download FRED Data
# ======================================================

for name, series in fred_series.items():

    print(f"\nDownloading {name}...")

    df = web.DataReader(
        series,
        "fred",
        START_DATE
    )

    df = df.reset_index()

    df.columns = [
        "Date",
        "Value"
    ]

    output = f"data/raw/{name}.csv"

    df.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

print("\nAll macroeconomic datasets downloaded successfully.")