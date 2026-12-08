
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[1]

# Dataset location
DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"

# Required feature columns
BASE_FEATURE_COLUMNS = [
    f"V{i}" for i in range(1, 29)
] + ["Amount"]

# Time is optional
OPTIONAL_FEATURE_COLUMNS = ["Time"]

TARGET_COLUMN = "Class"


def load_data(path=DATA_PATH):

    print("Loading dataset...")

    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    print("\nOriginal dataset shape:", df.shape)

    # Clean column names
    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    print("\nAvailable columns:")
    print(df.columns.tolist())

    # Check required target column
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing. "
            "Please check that you are using the correct dataset."
        )

    # Check required feature columns
    missing_columns = [
        col for col in BASE_FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required feature columns are missing: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # Use Time only when it exists
    feature_columns = (
        OPTIONAL_FEATURE_COLUMNS
        + BASE_FEATURE_COLUMNS
        if "Time" in df.columns
        else BASE_FEATURE_COLUMNS
    )

    # Select features and target
    df = df[feature_columns + [TARGET_COLUMN]].copy()

    # Convert columns to numeric values
    for col in feature_columns + [TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove duplicate records
    df = df.drop_duplicates()

    # Replace infinite values
    df = df.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    # Remove missing values
    df = df.dropna()

    # Check target values
    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(
            "Class column must contain only 0 and 1."
        )

    if df[TARGET_COLUMN].nunique() != 2:
        raise ValueError(
            "Dataset must contain both normal and fraud transactions."
        )

    print("\nCleaned dataset shape:", df.shape)

    print("\nFeatures used:")
    print(feature_columns)

    print("\nMissing values:", df.isnull().sum().sum())

    print("\nClass distribution:")
    print(df[TARGET_COLUMN].value_counts())

    return df, feature_columns


def split_data(df, feature_columns):

    X = df[feature_columns]
    y = df[TARGET_COLUMN].astype(int)

    # 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)

    return X_train, X_test, y_train, y_test


def preprocess_data(path=DATA_PATH):

    df, feature_columns = load_data(path)

    X_train, X_test, y_train, y_test = split_data(
        df,
        feature_columns
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = preprocess_data()

    print("\nPreprocessing completed successfully!")
