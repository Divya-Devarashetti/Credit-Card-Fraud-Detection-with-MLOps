
import joblib
import pandas as pd

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "artifacts" / "random_forest.joblib"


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


# Load trained model
def get_model():

    global model

    if model is None:

        if not MODEL_PATH.exists():

            raise HTTPException(
                status_code=503,
                detail=(
                    "Model not found. "
                    "Run python -m src.train first."
                )
            )

        model = joblib.load(MODEL_PATH)

    return model


# Home route
@app.get("/")
def home():

    return {
        "message": "Credit Card Fraud Detection API is running"
    }


# Health check
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_file_exists": MODEL_PATH.exists()
    }


# Fraud prediction
@app.post("/predict")
def predict(transaction: Transaction):

    trained_model = get_model()

    # Convert input into dictionary
    transaction_data = (
        transaction.model_dump()
        if hasattr(transaction, "model_dump")
        else transaction.dict()
    )

    # Convert dictionary into DataFrame
    input_data = pd.DataFrame([transaction_data])

    # Get feature names from the trained pipeline
    if not hasattr(trained_model, "feature_names_in_"):

        raise HTTPException(
            status_code=500,
            detail="Trained model does not contain feature names."
        )

    feature_columns = list(trained_model.feature_names_in_)

    # Check whether all required features are available
    missing_columns = [
        col for col in feature_columns
        if col not in input_data.columns
    ]

    if missing_columns:

        raise HTTPException(
            status_code=422,
            detail=f"Missing features: {missing_columns}"
        )

    # Arrange features in the exact training order
    input_data = input_data[feature_columns]

    # Predict transaction
    prediction = int(
        trained_model.predict(input_data)[0]
    )

    # Calculate fraud probability
    probability = float(
        trained_model.predict_proba(input_data)[0][1]
    )

    # Convert prediction into readable result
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
