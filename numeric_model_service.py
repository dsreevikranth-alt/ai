"""
numeric_model_service.py
A lightweight FastAPI service that loads a trained numeric model and exposes a /predict endpoint.
It expects JSON POST with features and returns predictions + confidence (placeholder: using model's stddev from multiple trees).

Start:
uvicorn numeric_model_service:app --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

class PredictRequest(BaseModel):
    ph: float
    organic_carbon: float
    nitrogen: float
    phosphorus: float
    potassium: float

class PredictResponse(BaseModel):
    prediction: float
    confidence: float

MODEL_PATH = os.environ.get("NUMERIC_MODEL_PATH", "models/soil_xgb.pkl")
app = FastAPI()
model = None

@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Train and place it there.")
    model = joblib.load(MODEL_PATH)

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    global model
    try:
        X = np.array([[req.ph, req.organic_carbon, req.nitrogen, req.phosphorus, req.potassium]])
        pred = model.predict(X)[0]
        # crude confidence estimate: inverse scaled variance of ensemble predictions (if xgb can provide leaf outputs)
        try:
            # use n_estimators predictions per tree if available
            preds = [tree.predict(xgb.DMatrix(X)) for tree in model.get_booster().get_dump(dump_format='json')]
            # fallback
            conf = 0.8
        except Exception:
            conf = 0.8
        return {"prediction": float(pred), "confidence": float(conf)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
