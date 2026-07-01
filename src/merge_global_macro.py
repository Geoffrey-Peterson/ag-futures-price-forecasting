import os
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# ======================================================
# Global Commodity Index
# ======================================================

commodity = pd.read_csv(
    "data/raw/global/global_commodity_index.csv"
)

commodity["Date"] = pd.to_datetime(
    commodity["Date"]
)

# ======================================================
# Fertilizer
# ======================================================

fertilizer = pd.read_csv(
    "data/raw/global/fertilizer_index.csv"
)

fertilizer["Date"] = pd.to_datetime(
    fertilizer["Date"]
)

# ======================================================
# China Industrial Production
# ======================================================

china = pd.read_csv(
    "data/raw/global/china_ip.csv"
)

china["Date"] = pd.to_datetime(
    china["Date"]
)

# ======================================================
# OECD Industrial Production
# ======================================================

oecd = pd.read_csv(
    "data/raw/global/oecd_ip.csv"
)

oecd["Date"] = pd.to_datetime(
    oecd["Date"]
)

# ======================================================
# Merge
# ======================================================

for commodity_name in commodities:

    print(f"\nProcessing {commodity_name}...")

    df = pd.read_csv(
        f"data/raw/{commodity_name}_trade.csv"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    df = pd.merge_asof(
        df.sort_values("Date"),
        commodity.sort_values("Date"),
        on="Date",
        direction="backward"
    )

    df = pd.merge_asof(
        df.sort_values("Date"),
        fertilizer.sort_values("Date"),
        on="Date",
        direction="backward"
    )

    df = pd.merge_asof(
        df.sort_values("Date"),
        china.sort_values("Date"),
        on="Date",
        direction="backward"
    )

    df = pd.merge_asof(
        df.sort_values("Date"),
        oecd.sort_values("Date"),
        on="Date",
        direction="backward"
    )

    monthly_columns = [

        "global_commodity_return_lag1",

        "fertilizer_return_lag1",

        "china_ip_return_lag1",

        "oecd_ip_return_lag1"

    ]

    df[monthly_columns] = (
        df[monthly_columns]
        .ffill()
    )

    output = f"data/raw/{commodity_name}_global.csv"

    df.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

print("\nFinished.")