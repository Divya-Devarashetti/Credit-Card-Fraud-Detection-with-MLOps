
from fastapi.testclient import TestClient

import api.main as api_main

client = TestClient(api_main.app)

# Fake model for testing
class DummyModel:

    def predict(self, data):

        return [1]

    def predict_proba(self, data):

        return [[0.10, 0.90]]

def test_home():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["message"] == (
        "Credit Card Fraud Detection API is running"
    )

def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    assert "status" in response.json()

def test_predict(monkeypatch):

    # Avoid needing a real trained model for this test
    monkeypatch.setattr(
        api_main,
        "model",
        DummyModel()
    )

    transaction = {

        "Time": 10000,

        **{
            f"V{i}": 0.1
            for i in range(1, 29)
        },

        "Amount": 100
    }

    response = client.post(
        "/predict",
        json=transaction
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1

    assert result["result"] == "Fraudulent Transaction"

    assert result["fraud_probability"] == 0.9