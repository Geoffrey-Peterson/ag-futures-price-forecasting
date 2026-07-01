import os
import pandas as pd

os.makedirs("data/raw/weather", exist_ok=True)

input_file = "data/raw/weather/oni.data"
output_file = "data/raw/weather/oni.csv"

# -----------------------------------------------------
# Read NOAA ONI file
# -----------------------------------------------------

rows = []

with open(input_file, "r") as f:

    lines = f.readlines()

for line in lines[1:]:

    parts = line.split()

    if len(parts) < 13:
        continue

    year = int(parts[0])

    values = parts[1:13]

    for month, value in enumerate(values, start=1):

        try:
            oni = float(value)
        except ValueError:
            continue

        rows.append({

            "Date": pd.Timestamp(
                year=year,
                month=month,
                day=1
            ),

            "oni": oni

        })

df = pd.DataFrame(rows)

# -----------------------------------------------------
# ENSO Classification
# -----------------------------------------------------

df["enso_phase"] = "Neutral"

df.loc[
    df["oni"] >= 0.5,
    "enso_phase"
] = "El Nino"

df.loc[
    df["oni"] <= -0.5,
    "enso_phase"
] = "La Nina"

df = df.sort_values("Date")

df.to_csv(
    output_file,
    index=False
)

print(df.head())

print(df.tail())

print(f"\nSaved {output_file}")