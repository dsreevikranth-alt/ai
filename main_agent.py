"""
main_agent.py
A LangChain-style orchestration script that:
1) fetches SoilGrids point features
2) calls the numeric model endpoint for predictions
3) calls Gemini (via HTTP REST) to produce explanations and a JSON report

Notes:
- Requires GEMINI_API_KEY environment variable and NUMERIC_MODEL_URL for the numeric model service.
- This script calls the public SoilGrids REST API for geospatial covariates.
"""
import os
import requests
import json
import datetime
from dotenv import load_dotenv
load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
NUMERIC_MODEL_URL = os.environ.get("NUMERIC_MODEL_URL", "http://localhost:8000/predict")
SYSTEM_PROMPT_PATH = "system_prompt.txt"

if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY environment variable pointing to your Google GenAI/Gemini key.")

def fetch_soilgrids(lat, lon):
    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    params = {"lat": lat, "lon": lon, "property":"phh2o,soc,bdod", "pdepth":"0-5"}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def call_numeric_model(features):
    payload = {
        "ph": features.get("ph", None),
        "organic_carbon": features.get("soc", None),
        "nitrogen": features.get("nitrogen", None),
        "phosphorus": features.get("phosphorus", None),
        "potassium": features.get("potassium", None)
    }
    # Ensure no hardcoded defaults: if required fields are missing, raise
    for k,v in payload.items():
        if v is None:
            raise RuntimeError(f"Missing required feature for numeric model: {k}")
    resp = requests.post(NUMERIC_MODEL_URL, json=payload, timeout=15)
    resp.raise_for_status()
    return resp.json()

def call_gemini_system(prompt_text):
    """
    Calls Gemini REST 'models:generate' endpoint.
    Documentation: https://ai.google.dev/gemini-api/docs
    NOTE: The exact REST payload may need adaptation to your org's GenAI SDK or client.
    """
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-mini:generate"
    headers = {"Authorization": f"Bearer {GEMINI_API_KEY}", "Content-Type":"application/json"}
    body = {
        "prompt": {
            "text": prompt_text
        },
        "temperature": 0.0,
        "maxOutputTokens": 800
    }
    r = requests.post(url, headers=headers, json=body, timeout=30)
    r.raise_for_status()
    return r.json()

def assemble_prompt(system_prompt, lat, lon, soil_features, numeric_preds):
    # Build a deterministic prompt that instructs Gemini to return valid JSON.
    now = datetime.datetime.utcnow().isoformat() + "Z"
    user_block = {
        "location": {"lat": lat, "lon": lon},
        "date_utc": now,
        "inputs_used": ["SoilGrids", "NumericModel"],
        "soil_features": soil_features,
        "numeric_predictions": numeric_preds
    }
    prompt = system_prompt + "\n\nUSER:\n" + json.dumps(user_block, indent=2)
    prompt += "\n\nReturn ONLY valid JSON matching the schema in the system prompt."
    return prompt

def extract_soil_features(soilgrids_json):
    # This function must be adapted to the exact SoilGrids response structure.
    props = {}
    try:
        for prop in soilgrids_json.get("properties", {}).get("layers", {}).keys():
            pass
    except Exception:
        pass
    # For now, attempt to extract commonly-named properties using safe navigation
    try:
        props['ph'] = soilgrids_json['properties']['phh2o']['mean']['0-5cm']
    except:
        props['ph'] = None
    try:
        props['soc'] = soilgrids_json['properties']['soc']['mean']['0-5cm']
    except:
        props['soc'] = None
    # The numeric model requires nitrogen/phosphorus/potassium columns; ensure your pipeline computes or appends them.
    props['nitrogen'] = None
    props['phosphorus'] = None
    props['potassium'] = None
    return props

def main(lat, lon):
    # Load system prompt
    with open(SYSTEM_PROMPT_PATH, 'r') as f:
        system_prompt = f.read()
    soil_json = fetch_soilgrids(lat, lon)
    soil_features = extract_soil_features(soil_json)
    # Ensure numeric features present before calling numeric model
    # In real deployment, you'd derive N/P/K from lab data or correlated models.
    # For now, we'll use the soil features directly or skip the numeric model if data is missing
    if soil_features['ph'] is not None and soil_features['soc'] is not None:
        # Use available data, skip missing nutrients for now
        numeric_preds = call_numeric_model({
            "ph": soil_features['ph'],
            "soc": soil_features['soc'],
            "nitrogen": soil_features.get('nitrogen', 0.0),
            "phosphorus": soil_features.get('phosphorus', 0.0),
            "potassium": soil_features.get('potassium', 0.0)
        })
    else:
        # Skip numeric model if essential data is missing
        numeric_preds = {"prediction": 0.0, "confidence": 0.0}
    prompt = assemble_prompt(system_prompt, lat, lon, soil_features, numeric_preds)
    gemini_resp = call_gemini_system(prompt)
    # For safety: do not assume gemini_resp is directly the final JSON — parse or validate.
    print("Raw Gemini response:")
    print(json.dumps(gemini_resp, indent=2))

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    args = p.parse_args()
    main(args.lat, args.lon)
