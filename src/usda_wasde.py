import os
import requests

os.makedirs("data/raw/usda", exist_ok=True)

URL = "https://www.usda.gov/sites/default/files/documents/wasde-report-data.csv"

OUTPUT = "data/raw/usda/wasde.csv"

print("Downloading historical WASDE dataset...")

response = requests.get(URL, timeout=60)
response.raise_for_status()

with open(OUTPUT, "wb") as f:
    f.write(response.content)

print(f"Saved {OUTPUT}")