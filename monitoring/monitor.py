
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN
)

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "artifacts" / "best_model.joblib"

DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"

OUTPUT_PATH = ROOT_DIR / "artifacts" / "monitoring_report.json"

def monitor_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Best model not found. Run best_model.py first."
        )

    model = joblib.load(MODEL_PATH)

    df = pd.read_csv(DATA_PATH)

    # Use the same features as training
    X = df[FEATURE_COLUMNS]

    predictions = model.predict(X)

    total = len(predictions)

    fraud_count = int((predictions == 1).sum())

    normal_count = int((predictions == 0).sum())

    report = {

        "total_transactions": total,

        "predicted_fraud": fraud_count,

        "predicted_normal": normal_count,

        "predicted_fraud_percentage": round(
            fraud_count / total * 100, 4
        )
    }

    # Evaluate if actual labels are available
    if TARGET_COLUMN in df.columns:

        y_true = df[TARGET_COLUMN]

        report["precision"] = float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        )

        report["recall"] = float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        )

        report["f1_score"] = float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        )

    with open(OUTPUT_PATH, "w") as file:

        json.dump(report, file, indent=4)

    print("\nMonitoring Report")

    for key, value in report.items():

        print(key, ":", value)

    print("\nMonitoring completed!")

if __name__ == "__main__":

    monitor_model()