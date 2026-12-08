
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing import load_data


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "artifacts" / "random_forest.joblib"

DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"

OUTPUT_PATH = ROOT_DIR / "artifacts" / "monitoring_report.json"


# Monitor trained model
def monitor_model():

    print("\nStarting model monitoring...\n")

    # Check model file
    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Random Forest model not found. "
            "Run python -m src.train first."
        )

    # Check dataset file
    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # Load trained model
    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    # Load and preprocess dataset
    print("Loading dataset...")

    df, feature_columns = load_data()

    # Separate features and actual target
    X = df[feature_columns]

    y_true = df["Class"]

    # Predict transactions
    print("Predicting transactions...\n")

    predictions = model.predict(X)

    # Count transactions
    total = len(predictions)

    fraud_count = int((predictions == 1).sum())

    normal_count = int((predictions == 0).sum())

    # Create monitoring report
    report = {

        "total_transactions": total,

        "predicted_fraud": fraud_count,

        "predicted_normal": normal_count,

        "predicted_fraud_percentage": round(
            fraud_count / total * 100, 4
        ) if total > 0 else 0
    }

    # Evaluate model using actual labels
    report["precision"] = float(
        precision_score(
            y_true,
            predictions,
            zero_division=0
        )
    )

    report["recall"] = float(
        recall_score(
            y_true,
            predictions,
            zero_division=0
        )
    )

    report["f1_score"] = float(
        f1_score(
            y_true,
            predictions,
            zero_division=0
        )
    )

    # Save monitoring report
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # Display report
    print("Monitoring Report\n")

    for key, value in report.items():

        print(key, ":", value)

    print("\nMonitoring completed!")

    print(
        f"\nReport saved at: {OUTPUT_PATH}"
    )


if __name__ == "__main__":

    monitor_model()
