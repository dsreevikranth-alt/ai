"""
downloader.py
Functions to pull SoilGrids values for point locations using the SoilGrids REST API.
No proprietary or mock data included; this script calls the public SoilGrids REST service.

SoilGrids REST docs: https://rest.isric.org/
"""
import requests
import time
from typing import Dict, Any

SOILGRIDS_BASE = "https://rest.isric.org/soilgrids/v2.0/properties/query"

def fetch_soilgrids_point(lat: float, lon: float, properties=None, depth_range='0-5'):
    """
    Query SoilGrids for properties at a point.
    properties: list like ['phh2o', 'soc', 'bdod'] - refer SoilGrids docs for property keys.
    depth_range: string like '0-5' (cm)
    Returns JSON response or raises.
    """
    if properties is None:
        properties = ["phh2o", "soc", "cfvo"]  # default list
    params = {
        "lat": lat,
        "lon": lon,
        "property": ",".join(properties),
        "pdepth": depth_range
    }
    resp = requests.get(SOILGRIDS_BASE, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()

if __name__ == "__main__":
    # quick example - replace with your lat/lon
    lat, lon = 28.6139, 77.2090
    data = fetch_soilgrids_point(lat, lon)
    import json
    print(json.dumps(data, indent=2))
