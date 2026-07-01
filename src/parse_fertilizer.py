import os
import pandas as pd

# ======================================================
# Configuration
# ======================================================

INPUT = "data/raw/global/CMO-Historical-Data-Monthly.xlsx"
OUTPUT = "data/raw/global/fertilizer_index.csv"

os.makedirs("data/raw/global", exist_ok=True)

print("Reading World Bank fertilizer prices...")

df = pd.read_excel(
    INPUT,
    sheet_name="Monthly Prices",
    header=None
)

# ------------------------------------------------------
# Extract Date and Urea columns
# ------------------------------------------------------

fert = pd.DataFrame()

fert["Date"] = df.iloc[6:, 0].values
fert["Urea"] = pd.to_numeric(
    df.iloc[6:, 60],
    errors="coerce"
)

# ------------------------------------------------------
# Convert Date
# ------------------------------------------------------

fert["Date"] = pd.to_datetime(
    fert["Date"],
    format="%YM%m"
)

# ------------------------------------------------------
# Compute lagged monthly return
# ------------------------------------------------------

fert["fertilizer_return_lag1"] = (
    fert["Urea"]
    .pct_change()
    .shift(1)
)

fert = fert.drop(columns=["Urea"])

fert = fert.dropna()

fert.to_csv(
    OUTPUT,
    index=False
)

print(fert.head())

print(f"\nSaved {OUTPUT}")