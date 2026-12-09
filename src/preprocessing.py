
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split


# =====================================
# 1. PROJECT DIRECTORY
# =====================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"


# =====================================
# 2. DATASET COLUMNS
# =====================================

# Your current CSV does not contain Time.

FEATURE_COLUMNS = (
    [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

TARGET_COLUMN = "Class"


# =====================================
# 3. LOAD DATASET
# =====================================

def load_data(path=DATA_PATH):

    print("Loading dataset...")

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    print("\nOriginal dataset shape:", df.shape)

    # Check required columns
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Select required columns
    df = df[required_columns].copy()

    # Remove duplicates
    df = df.drop_duplicates()

    # Convert columns to numeric
    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Replace infinite values
    df = df.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    # Remove missing values
    df = df.dropna()

    # Validate target
    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(
            "Class must contain only 0 and 1."
        )

    if df[TARGET_COLUMN].nunique() != 2:
        raise ValueError(
            "Dataset must contain both classes 0 and 1."
        )

    print("\nCleaned dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nClass distribution:")
    print(df[TARGET_COLUMN].value_counts())

    return df


# =====================================
# 4. SPLIT DATASET
# =====================================

def split_data(df):

    X = df[FEATURE_COLUMNS]

    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining data:", X_train.shape)

    print("\nTesting data:", X_test.shape)

    return X_train, X_test, y_train, y_test


# =====================================
# 5. MAIN EXECUTION
# =====================================

if __name__ == "__main__":

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    print("\nPreprocessing completed successfully!")
