import os
import requests
import pandas as pd

# =====================================================
# CONFIGURATION
# =====================================================

API_KEY = "byhY7oJm8SsWhVcqjeFfMjHLYLB7fXO6ks6zxzxc"

BASE_URL = "https://apps.fas.usda.gov/OpenData"

HEADERS = {
    "byhY7oJm8SsWhVcqjeFfMjHLYLB7fXO6ks6zxzxc": API_KEY
}

os.makedirs("data/raw/trade", exist_ok=True)

# =====================================================
# GET COMMODITY LIST
# =====================================================

import requests

response = requests.get(
    f"{BASE_URL}/api/psd/commodities",
    headers=HEADERS,
    timeout=60
)

print("Status:", response.status_code)
print(response.text[:1000])