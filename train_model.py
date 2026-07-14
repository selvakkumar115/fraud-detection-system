"""
train_model.py
----------------
Trains a RandomForestClassifier to detect fraudulent transactions and
saves all artifacts (model, encoders, imputer, feature order) needed
by the Streamlit app (app.py) to make predictions.

This trains on REAL fraud labels from the 'Fraudulent' column in
fraud.csv.

Run:
    python train_model.py
"""

import warnings

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

DATA_PATH = "fraud.csv"
TARGET_COLUMN = "Fraudulent"
ID_COLUMN = "Transaction_ID"
RANDOM_STATE = 42

CATEGORICAL_COLUMNS = ["Transaction_Type", "Device_Used", "Location", "Payment_Method"]
NUMERIC_COLUMNS = [
    "User_ID",
    "Transaction_Amount",
    "Time_of_Transaction",
    "Previous_Fraudulent_Transactions",
    "Account_Age",
    "Number_of_Transactions_Last_24H",
]


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from disk."""
    df = pd.read_csv(path)
    print(f"Loaded dataset with shape: {df.shape}")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"'{TARGET_COLUMN}' column not found in {path}. "
            "This script requires a dataset with real fraud labels."
        )

    fraud_rate = df[TARGET_COLUMN].mean() * 100
    print(f"Real fraud rate in data: {fraud_rate:.2f}%")
    return df


def preprocess_time_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure Time_of_Transaction is numeric (hour of day)."""
    df["Time_of_Transaction"] = pd.to_numeric(
        df["Time_of_Transaction"], errors="coerce"
    )
    return df


def build_features_and_target(df: pd.DataFrame):
    """Drop the ID column and split into features (X) and target (y)."""
    df = df.drop(columns=[ID_COLUMN], errors="ignore")
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def impute_numeric(X: pd.DataFrame, imputer: SimpleImputer = None):
    """Fill missing numeric values using median strategy."""
    if imputer is None:
        imputer = SimpleImputer(strategy="median")
        X[NUMERIC_COLUMNS] = imputer.fit_transform(X[NUMERIC_COLUMNS])
    else:
        X[NUMERIC_COLUMNS] = imputer.transform(X[NUMERIC_COLUMNS])
    return X, imputer


def encode_categoricals(X: pd.DataFrame):
    """Label-encode categorical columns, filling missing values first."""
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        X[col] = X[col].fillna("Unknown")
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
    return X, encoders


def train_model(X_train, y_train) -> RandomForestClassifier:
    """Train the RandomForestClassifier with the specified hyperparameters."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> None:
    """Print accuracy, precision, recall, F1, and confusion matrix."""
    y_pred = model.predict(X_test)

    print("\n===== Model Evaluation =====")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1 Score : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("=============================\n")


def print_feature_importance(model, feature_order) -> None:
    """Print features ranked by importance."""
    importances = sorted(
        zip(feature_order, model.feature_importances_), key=lambda x: -x[1]
    )
    print("Feature importances:")
    for name, score in importances:
        print(f"  {name:35s} {score:.4f}")


def main():
    df = load_data(DATA_PATH)
    df = preprocess_time_column(df)

    X, y = build_features_and_target(df)

    X, imputer = impute_numeric(X)
    X, encoders = encode_categoricals(X)

    feature_order = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    print_feature_importance(model, feature_order)

    joblib.dump(model, "fraud_model.pkl")
    joblib.dump(encoders, "encoder.pkl")
    joblib.dump(imputer, "imputer.pkl")
    joblib.dump(feature_order, "features.pkl")

    print("Saved: fraud_model.pkl, encoder.pkl, imputer.pkl, features.pkl")


if __name__ == "__main__":
    main()
