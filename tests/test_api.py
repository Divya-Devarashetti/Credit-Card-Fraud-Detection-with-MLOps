
from fastapi.testclient import TestClient

import api.main as api_main


client = TestClient(api_main.app)


# Fake model for testing
class DummyModel:

    # Same feature names and order used by the API
    feature_names_in_ = [
        "Time",
        *[f"V{i}" for i in range(1, 29)],
        "Amount"
    ]

    def predict(self, data):

        return [1]

    def predict_proba(self, data):

        return [[0.10, 0.90]]


# Test 1: Home API
def test_home():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["message"] == (
        "Credit Card Fraud Detection API is running"
    )


# Test 2: Health API
def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"

    assert "model_loaded" in result

    assert "model_file_exists" in result


# Test 3: Fraud prediction API
def test_predict(monkeypatch):

    # Create fake model
    dummy_model = DummyModel()

    # Replace actual model with fake model
    monkeypatch.setattr(
        api_main,
        "model",
        dummy_model
    )

    # Sample transaction
    transaction = {

        "Time": 10000,

        **{
            f"V{i}": 0.1
            for i in range(1, 29)
        },

        "Amount": 100
    }

    # Send prediction request
    response = client.post(
        "/predict",
        json=transaction
    )

    # Check response
    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1

    assert result["result"] == (
        "Fraudulent Transaction"
    )

    assert result["fraud_probability"] == 0.9
