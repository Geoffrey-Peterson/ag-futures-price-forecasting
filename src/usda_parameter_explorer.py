import requests

API_KEY = "5706221D-9FA0-33FE-B9E7-252EEEBCC63E"

url = (
    "https://quickstats.nass.usda.gov/api/get_param_values/"
)

params = {
    "key": API_KEY,
    "param": "commodity_desc"
}

response = requests.get(
    url,
    params=params,
    timeout=30
)

print(response.status_code)
print(response.text[:3000])