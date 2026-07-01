import requests
import pandas as pd
import os

API_KEY = "5706221D-9FA0-33FE-B9E7-252EEEBCC63E"

BASE_URL = "https://quickstats.nass.usda.gov/api/api_GET/"

os.makedirs("data/raw/usda", exist_ok=True)

commodities = [
    "CORN",
    "SOYBEANS",
    "WHEAT"
]

for commodity in commodities:

    print(f"\nDownloading {commodity} Crop Progress...")

    params = {
        "key": API_KEY,
        "commodity_desc": commodity,
        "statisticcat_desc": "PROGRESS",
        "format": "JSON",
        "year__GE": 2015
    }

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=60
    )

    if response.status_code != 200:
        print("Download failed.")
        continue

    data = response.json()

    if "data" not in data:
        print("No data returned.")
        print(data)
        continue

    df = pd.DataFrame(data["data"])

    filename = (
        f"data/raw/usda/"
        f"{commodity.lower()}_crop_progress.csv"
    )

    df.to_csv(
        filename,
        index=False
    )

    print(f"Saved {filename}")

print("\nFinished.")