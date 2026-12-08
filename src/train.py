
import os

# Suppress GitPython warning from MLflow
# IMPORTANT: Set this before importing MLflow
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

import json
import joblib
import mlflow

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.preprocessing import load_data, split_data


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = ROOT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# Create preprocessing pipeline
def create_preprocessor(feature_columns):

    numeric_columns = [
        col for col in ["Time", "Amount"]
        if col in feature_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns)
        ],
        remainder="passthrough"
    )

    return preprocessor


# Evaluate model
def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),

        "pr_auc": float(
            average_precision_score(y_test, probabilities)
        ),

        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist()
    }

    return metrics


# Train models
def train_models():

    print("Starting model training...\n", flush=True)

    # Load dataset
    print("Loading dataset...\n", flush=True)

    df, feature_columns = load_data()

    # Split dataset
    X_train, X_test, y_train, y_test = split_data(
        df,
        feature_columns
    )

    # MLflow SQLite tracking
    database_path = ROOT_DIR / "mlflow.db"

    tracking_uri = (
        "sqlite:///" + database_path.as_posix()
    )

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(
        "Credit-Card-Fraud-Detection"
    )

    # Define models
    models = {

        "Logistic_Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    all_metrics = {}

    # Train each model
    for model_name, algorithm in models.items():

        print(
            f"Training {model_name}...\n",
            flush=True
        )

        pipeline = Pipeline([
            (
                "preprocessing",
                create_preprocessor(feature_columns)
            ),
            ("model", algorithm)
        ])

        with mlflow.start_run(run_name=model_name):

            # Train model
            pipeline.fit(X_train, y_train)

            # Evaluate model
            metrics = evaluate_model(
                pipeline,
                X_test,
                y_test
            )

            # Display metrics
            print(f"Model: {model_name}\n", flush=True)

            print("accuracy :", metrics["accuracy"])
            print("precision :", metrics["precision"])
            print("recall :", metrics["recall"])
            print("f1_score :", metrics["f1_score"])
            print("roc_auc :", metrics["roc_auc"])
            print("pr_auc :", metrics["pr_auc"])

            print()

            # Save model locally
            model_path = (
                ARTIFACT_DIR /
                f"{model_name.lower()}.joblib"
            )

            joblib.dump(pipeline, model_path)

            # Log parameters
            mlflow.log_param("model_name", model_name)

            mlflow.log_param(
                "training_rows",
                len(X_train)
            )

            mlflow.log_param(
                "feature_columns",
                json.dumps(feature_columns)
            )

            # Log metrics
            numeric_metrics = {
                key: value
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            }

            mlflow.log_metrics(numeric_metrics)

            # Log model file as MLflow artifact
            mlflow.log_artifact(
                str(model_path),
                artifact_path="models"
            )

            # Store metrics
            all_metrics[model_name] = metrics

    # Save metrics JSON
    metrics_path = ARTIFACT_DIR / "metrics.json"

    with open(metrics_path, "w") as file:

        json.dump(
            all_metrics,
            file,
            indent=4
        )

    print(
        "All models trained successfully!\n",
        flush=True
    )

    print(
        "Models saved inside artifacts folder.",
        flush=True
    )


if __name__ == "__main__":

    train_models()
