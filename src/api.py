from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import os

# Global variable to store the model
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model
    from src.config import MODEL_PATH
    model_path = MODEL_PATH
    if os.path.exists(model_path):
        ml_models["model"] = joblib.load(model_path)
        print(f"Model loaded successfully from {model_path}")
    else:
        print(f"Warning: Model not found at {model_path}. API will fail requests.")
    yield
    # Clean up the ML models and release the resources
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

class MovieFeatures(BaseModel):
    budget: float
    revenue: float
    runtime: float
    popularity: float

@app.get("/")
def read_root():
    return {"message": "Movie Success Prediction API is running"}

@app.post("/predict")
def predict(features: MovieFeatures):
    if "model" not in ml_models:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Create DataFrame from features
    input_data = pd.DataFrame([features.dict()])
    
    # Ensure correct order of features if necessary (based on training)
    from src.config import FEATURES
    required_features = FEATURES
    input_data = input_data[required_features]
    
    try:
        prediction = ml_models["model"].predict(input_data)
        success_prob = ml_models["model"].predict_proba(input_data)[0][1] if hasattr(ml_models["model"], "predict_proba") else None
        
        return {
            "is_successful": int(prediction[0]),
            "success_probability": float(success_prob) if success_prob is not None else "N/A"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
