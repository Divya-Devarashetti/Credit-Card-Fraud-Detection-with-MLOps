
import joblib
import mlflow

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.preprocessing import load_data, split_data


# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT_DIR = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = ROOT_DIR / "artifacts"

ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MLFLOW_DB = ROOT_DIR / "mlflow.db"

TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"


# =====================================
# 2. MLFLOW CONFIGURATION
# =====================================

mlflow.set_tracking_uri(TRACKING_URI)

mlflow.set_experiment(
    "Credit-Card-Fraud-Detection"
)


# =====================================
# 3. DEFINE MODELS
# =====================================

def get_models():

    models = {

        "Logistic_Regression": Pipeline([

            ("scaler", StandardScaler()),

            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))

        ]),

        "Random_Forest": Pipeline([

            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))

        ])

    }

    return models


# =====================================
# 4. EVALUATE MODEL
# =====================================

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {

        "accuracy": accuracy_score(y_test, y_pred),

        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),

        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),

        "roc_auc": roc_auc_score(y_test, y_prob),

        "pr_auc": average_precision_score(y_test, y_prob)

    }

    return metrics


# =====================================
# 5. TRAIN MODELS
# =====================================

def train_models():

    print("\nStarting model training...", flush=True)

    # Load dataset
    df = load_data()

    # Split dataset
    X_train, X_test, y_train, y_test = split_data(df)

    models = get_models()

    best_model = None
    best_model_name = None
    best_pr_auc = -1

    # Train each model
    for model_name, model in models.items():

        print(f"\nTraining {model_name}...", flush=True)

        with mlflow.start_run(run_name=model_name):

            # Train
            model.fit(X_train, y_train)

            # Evaluate
            metrics = evaluate_model(
                model,
                X_test,
                y_test
            )

            print(f"\nModel: {model_name}", flush=True)

            # Display metrics in requested format
            for metric_name, value in metrics.items():

                print(
                    f"{metric_name} : {value:.6f}",
                    flush=True
                )

            # MLflow parameters
            mlflow.log_param(
                "model_name",
                model_name
            )

            mlflow.log_param(
                "training_rows",
                len(X_train)
            )

            mlflow.log_param(
                "testing_rows",
                len(X_test)
            )

            mlflow.log_param(
                "number_of_features",
                X_train.shape[1]
            )

            # MLflow metrics
            mlflow.log_metrics(metrics)

            # Save model
            model_filename = (
                f"{model_name.lower()}.joblib"
            )

            model_path = ARTIFACTS_DIR / model_filename

            joblib.dump(model, model_path)

            # Log model artifact
            mlflow.log_artifact(
                str(model_path),
                artifact_path="models"
            )

            # Select best model using PR-AUC
            if metrics["pr_auc"] > best_pr_auc:

                best_pr_auc = metrics["pr_auc"]

                best_model = model

                best_model_name = model_name

    # Save best model
    best_model_path = (
        ARTIFACTS_DIR / "fraud_pipeline.pkl"
    )

    joblib.dump(
        best_model,
        best_model_path
    )

    print("\nAll models trained successfully!", flush=True)

    print(
        "Models saved inside artifacts folder.",
        flush=True
    )


# =====================================
# 6. MAIN
# =====================================

if __name__ == "__main__":

    train_models()

