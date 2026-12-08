
import json
import joblib

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = ROOT_DIR / "artifacts"


def select_best_model():

    metrics_path = ARTIFACT_DIR / "metrics.json"

    if not metrics_path.exists():
        raise FileNotFoundError(
            "metrics.json not found. Run train.py first."
        )

    with open(metrics_path, "r") as file:
        all_metrics = json.load(file)

    # Select the model with highest PR-AUC
    best_name = max(
        all_metrics,
        key=lambda name: all_metrics[name]["pr_auc"]
    )

    print("Best model:", best_name)

    print(
        "Best PR-AUC:",
        all_metrics[best_name]["pr_auc"]
    )

    # Find trained model
    source_path = (
        ARTIFACT_DIR /
        f"{best_name.lower()}.joblib"
    )

    if not source_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {source_path}"
        )

    # Load selected model
    best_model = joblib.load(source_path)

    # Save as best_model.joblib
    destination_path = (
        ARTIFACT_DIR / "best_model.joblib"
    )

    joblib.dump(best_model, destination_path)

    print("\nBest model saved successfully!")

    print("Location:", destination_path)


if __name__ == "__main__":

    select_best_model()
