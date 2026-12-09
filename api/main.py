
import joblib
import pandas as pd

from pathlib import Path

from fastapi import FastAPI, HTTPException

from pydantic import BaseModel, Field

from src.preprocessing import FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "artifacts" / "best_model.joblib"

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Predict whether a credit card transaction is fraudulent.",
    version="1.0"
)

# Model is loaded only when needed
model = None

# Input data structure
class Transaction(BaseModel):

    Time: float = Field(ge=0)
    
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float = Field(ge=0)

def get_model():

    global model

    if model is None:

        if not MODEL_PATH.exists():

            raise HTTPException(
                status_code=503,
                detail="Model not found. Run training and best_model.py first."
            )

        model = joblib.load(MODEL_PATH)

    return model

@app.get("/")
def home():

    return {
        "message": "Credit Card Fraud Detection API is running"
    }

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_file_exists": MODEL_PATH.exists()
    }

@app.post("/predict")
def predict(transaction: Transaction):

    trained_model = get_model()

    # Convert input to DataFrame
    input_data = pd.DataFrame(
        [transaction.model_dump()]
    )

    # Ensure correct feature order
    input_data = input_data[FEATURE_COLUMNS]

    prediction = int(
        trained_model.predict(input_data)[0]
    )

    probability = float(
        trained_model.predict_proba(input_data)[0][1]
    )

    result = (
        "Fraudulent Transaction"
        if prediction == 1
        else "Normal Transaction"
    )

    return {
        "prediction": prediction,
        "result": result,
        "fraud_probability": round(probability, 4)
    }