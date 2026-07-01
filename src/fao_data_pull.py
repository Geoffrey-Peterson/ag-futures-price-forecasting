import os
import pandas as pd
import requests

os.makedirs("data/raw/global", exist_ok=True)

URL = "https://fenixservices.fao.org/faostat/static/bulkdownloads/FAOSTAT_data_en_6-17-2024.zip"

print("Downloading FAO Food Price data...")

response = requests.get(URL, timeout=120)
response.raise_for_status()

with open("data/raw/global/fao.zip", "wb") as f:
    f.write(response.content)

print("Saved data/raw/global/fao.zip")