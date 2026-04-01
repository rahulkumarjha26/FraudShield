from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any
import joblib
import json
import time
import uuid
import pandas as pd
import numpy as np
import datetime
import os

from src.api.schemas import TransactionData, PredictionResponse, BatchPredictionResponse, RiskFactor
from src.data.feature_engineer import FraudFeatureEngineer

app = FastAPI(
    title="FraudShield API",
    description="Real-time Fraud Detection System API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
feature_engineer = None
explainer = None
optimal_threshold = 0.5

@app.on_event("startup")
async def load_model_artifacts():
    global model, feature_engineer, explainer, optimal_threshold
    print("Loading models and transformers...")
    try:
        if os.path.exists("models/best_model.pkl"):
            model = joblib.load("models/best_model.pkl")
            
        if os.path.exists("models/feature_engineer.pkl"):
            feature_engineer = FraudFeatureEngineer()
            feature_engineer.load("models/feature_engineer.pkl")
            
        if os.path.exists("models/explainer.pkl"):
            explainer = joblib.load("models/explainer.pkl")
            
        if os.path.exists("models/threshold.json"):
            with open("models/threshold.json", "r") as f:
                data = json.load(f)
                optimal_threshold = data.get("optimal_threshold", 0.5)
                
        print("Model artifacts loaded successfully.")
    except Exception as e:
        print(f"Error loading artifacts: {e}")

@app.get("/health")
def health_check():
    status = "healthy" if model is not None and feature_engineer is not None else "degraded"
    return {
        "status": status,
        "model_loaded": model is not None,
        "feature_engineer_loaded": feature_engineer is not None,
        "explainer_loaded": explainer is not None,
        "threshold": optimal_threshold
    }

def _get_risk_level(prob: float) -> str:
    if prob < 0.1: return "LOW"
    elif prob < 0.5: return "MEDIUM"
    elif prob < 0.8: return "HIGH"
    else: return "CRITICAL"

def _get_action(risk_level: str) -> str:
    if risk_level == "LOW": return "APPROVE"
    elif risk_level in ["MEDIUM", "HIGH"]: return "REVIEW"
    else: return "BLOCK"

def _explain_prediction(X_processed: pd.DataFrame, prob: float) -> List[RiskFactor]:
    factors = []
    if explainer is not None:
        try:
            shap_vals = explainer.shap_values(X_processed)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
                
            vals = shap_vals[0]
            feature_names = feature_engineer.get_feature_names()
            
            top_indices = np.argsort(np.abs(vals))[-3:][::-1]
            
            for idx in top_indices:
                feat = feature_names[idx]
                contrib = float(vals[idx])
                desc = f"Increased risk" if contrib > 0 else f"Decreased risk"
                factors.append(RiskFactor(factor=feat, contribution=contrib, description=desc))
        except Exception as e:
            print(f"SHAP explanation failed: {e}")
            
    return factors

@app.post("/predict", response_model=PredictionResponse)
def predict(data: TransactionData):
    if not model or not feature_engineer:
        raise HTTPException(status_code=503, detail="Model artifacts not fully loaded")
        
    start_time = time.time()
    
    df = pd.DataFrame([data.dict()])
    
    # Dummy timestamp to make time features run out of box without modifying feature engineer excessively
    now = datetime.datetime.now()
    # Align to correct week/day hour logic based on passed data
    days_to_shift = data.day_of_week - now.weekday()
    dummy_time = now + datetime.timedelta(days=days_to_shift)
    dummy_time = dummy_time.replace(hour=data.hour_of_day)
    df['timestamp'] = dummy_time
    
    try:
        X, _ = feature_engineer.create_all_features(df, fit=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error in feature engineering: {str(e)}")
        
    try:
        prob = float(model.predict_proba(X)[0, 1])
        is_fraud = bool(prob >= optimal_threshold)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in prediction: {str(e)}")
        
    risk_level = _get_risk_level(prob)
    action = _get_action(risk_level)
    
    risk_factors = _explain_prediction(X, prob)
    
    process_time = (time.time() - start_time) * 1000
    
    return PredictionResponse(
        transaction_id=str(uuid.uuid4()),
        is_fraud=is_fraud,
        fraud_probability=prob,
        risk_level=risk_level,
        risk_factors=risk_factors,
        recommended_action=action,
        processing_time_ms=process_time
    )

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(transactions: List[TransactionData]):
    predictions = [predict(tx) for tx in transactions]
    return BatchPredictionResponse(predictions=predictions)

@app.post("/explain/{transaction_id}")
def explain_specific(transaction_id: str, data: TransactionData):
    # This endpoint behaves similarly to predict but is explicit for explain.
    return predict(data)

@app.get("/model/metrics")
def get_metrics():
    return {
        "threshold": optimal_threshold
    }

@app.get("/model/features")
def get_features():
    try:
        with open("models/top_features.json", "r") as f:
            return json.load(f)
    except:
        return []
