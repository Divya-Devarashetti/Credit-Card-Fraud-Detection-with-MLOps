
# Credit Card Fraud Detection with MLOps

## Project Overview

This project uses Machine Learning to detect
fraudulent credit card transactions.

It implements a complete MLOps workflow including
data preprocessing, model training, experiment
tracking, model selection, API deployment,
monitoring, Docker and CI/CD.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- FastAPI
- Pytest
- Docker
- GitHub Actions

## Machine Learning Algorithms

1. Logistic Regression
2. Random Forest

The best model is selected using PR-AUC.

## Project Structure

- data: Dataset
- src: Preprocessing and model training
- artifacts: Saved models and metrics
- api: FastAPI application
- monitoring: Prediction monitoring
- tests: API tests
- .github: CI/CD workflow

## Installation

Create a virtual environment:

python -m venv .venv

Activate:

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Run Preprocessing

python -m src.preprocessing

## Train Models

python -m src.train

## Select Best Model

python -m src.best_model

## Run MLflow

mlflow ui --backend-store-uri ./mlruns --port 5000

## Run FastAPI

uvicorn api.main:app --reload

Open:

http://127.0.0.1:8000/docs

## Run Tests

python -m pytest tests/ -v

## Run Monitoring

python -m monitoring.monitor

## Run Docker

docker compose up --build

## Project Outcome

The project compares machine learning models,
selects the best-performing model, exposes
fraud predictions through an API and provides
basic monitoring and automated testing.
