import os
import requests

os.makedirs("data/raw/weather", exist_ok=True)

URL = "https://psl.noaa.gov/data/correlation/oni.data"

print("Downloading ONI (ENSO) dataset...")

response = requests.get(URL, timeout=60)
response.raise_for_status()

with open("data/raw/weather/oni.data", "wb") as f:
    f.write(response.content)

print("Saved data/raw/weather/oni.data")