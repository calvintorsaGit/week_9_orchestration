from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.sklearn
import pandas as pd
import os

app = FastAPI(title="Taxi Duration Prediction Service")

# Model URI config 
# In a real environment, this could be an S3 bucket or MLflow tracking URI
MODEL_URI = os.getenv("MODEL_URI", "runs:/<RUN_ID>/model") 
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        # Load model from MLFlow
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        model = mlflow.sklearn.load_model(MODEL_URI)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Warning: Failed to load model. {e}")

class PredictionRequest(BaseModel):
    PULocationID: int
    DOLocationID: int
    trip_distance: float

@app.get("/")
def read_root():
    return {"status": "ok", "message": "ML Serving App is running"}

@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")
    
    # Convert input to DataFrame
    data = pd.DataFrame([request.dict()])
    
    # Predict
    prediction = model.predict(data)
    
    return {"predicted_duration_minutes": prediction[0]}
