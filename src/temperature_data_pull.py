import os
import requests

os.makedirs("data/raw/weather", exist_ok=True)

URL = (
    "https://www.ncei.noaa.gov/pub/data/cirs/"
    "climdiv/climdiv-tmpcst-v1.0.0-20250604"
)

OUTPUT = "data/raw/weather/climdiv_temperature.txt"

print("Downloading NOAA Climate Division temperature data...")

response = requests.get(
    URL,
    timeout=300
)

response.raise_for_status()

with open(OUTPUT, "wb") as f:
    f.write(response.content)

print(f"Saved {OUTPUT}")