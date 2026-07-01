import os
import pandas as pd

os.makedirs("data/raw", exist_ok=True)


def prepare_progress(filepath, short_desc, new_column):

    df = pd.read_csv(filepath)

    df = df[df["short_desc"] == short_desc].copy()

    df["week_ending"] = pd.to_datetime(df["week_ending"])

    df["Value"] = (
        df["Value"]
        .astype(str)
        .str.replace(",", "", regex=False)
    )

    df["Value"] = pd.to_numeric(
        df["Value"],
        errors="coerce"
    )

    df = df[
        [
            "week_ending",
            "Value"
        ]
    ]

    df.columns = [
        "Date",
        new_column
    ]

    return df


corn_progress = prepare_progress(
    "data/raw/usda/corn_crop_progress.csv",
    "CORN - PROGRESS, MEASURED IN PCT PLANTED",
    "corn_pct_planted"
)

soy_progress = prepare_progress(
    "data/raw/usda/soybeans_crop_progress.csv",
    "SOYBEANS - PROGRESS, MEASURED IN PCT PLANTED",
    "soybeans_pct_planted"
)

wheat_progress = prepare_progress(
    "data/raw/usda/wheat_crop_progress.csv",
    "WHEAT, WINTER - PROGRESS, MEASURED IN PCT PLANTED",
    "winter_wheat_pct_planted"
)


datasets = [
    (
        "corn",
        corn_progress
    ),
    (
        "soybeans",
        soy_progress
    ),
    (
        "wheat",
        wheat_progress
    )
]


for commodity, usda in datasets:

    print(f"\nProcessing {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    usda["Date"] = pd.to_datetime(usda["Date"])

    df = pd.merge_asof(
        df.sort_values("Date"),
        usda.sort_values("Date"),
        on="Date",
        direction="backward"
    )

    progress_column = usda.columns[1]

    df[progress_column] = (
        df[progress_column]
        .ffill()
    )

    output = (
        f"data/raw/{commodity}_usda.csv"
    )

    df.to_csv(
        output,
        index=False
    )

    print(f"Saved {output}")

print("\nFinished merging USDA Crop Progress.")