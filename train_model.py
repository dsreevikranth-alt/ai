"""
train_model.py
Trains an XGBoost model for a numeric soil target using provided CSV files.

Expect CSVs in --data-dir with at least the following columns:
lat, lon, depth_cm, ph, organic_carbon, nitrogen, phosphorus, potassium, target

Usage:
python train_model.py --data-dir data/training --output-model models/soil_xgb.pkl
"""
import argparse
import os
import glob
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import xgboost as xgb

def load_data(data_dir):
    files = glob.glob(os.path.join(data_dir, "*.csv"))
    if not files:
        raise RuntimeError(f"No CSV files found in {data_dir}. Place validated lab CSV files there.")
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    return df

def train(data_dir, output_model):
    df = load_data(data_dir)
    # Basic feature engineering - user should extend with covariates (climate, elevation)
    required = ['ph','organic_carbon','nitrogen','phosphorus','potassium','target']
    for c in required:
        if c not in df.columns:
            raise RuntimeError(f"Required column '{c}' not found in training data.")
    X = df[['ph','organic_carbon','nitrogen','phosphorus','potassium']].fillna(0)
    y = df['target']
    X_train, X_val, y_train, y_val = train_test_split(X,y,test_size=0.2,random_state=42)
    model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05)
    model.fit(X_train, y_train, eval_set=[(X_val,y_val)], early_stopping_rounds=20, verbose=False)
    preds = model.predict(X_val)
    mse = mean_squared_error(y_val, preds)
    os.makedirs(os.path.dirname(output_model), exist_ok=True)
    joblib.dump(model, output_model)
    print(f"Model trained and saved to {output_model}. Validation MSE: {mse:.4f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-model", required=True)
    args = p.parse_args()
    train(args.data_dir, args.output_model)
