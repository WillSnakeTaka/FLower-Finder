"""
Train and save a kNN classifier for the Iris dataset.

Outputs:
- iris_knn_model.joblib: reusable Python model bundle
- iris_model_summary.json: metadata for the static site
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "iris.csv"
MODEL_PATH = BASE_DIR / "iris_knn_model.joblib"
SUMMARY_PATH = BASE_DIR / "iris_model_summary.json"

FEATURE_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
TARGET_NAME = "species"
K_NEIGHBORS = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42


def build_feature_ranges(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        feature: {
            "min": float(df[feature].min()),
            "max": float(df[feature].max()),
        }
        for feature in FEATURE_NAMES
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    print("First 5 rows of the dataset:")
    print(df.head())
    print()
    print("Dataset shape (rows, columns):", df.shape)
    print("Column names:", list(df.columns))
    print()

    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Training set size:", X_train.shape[0])
    print("Testing set size:", X_test.shape[0])
    print()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn_model = KNeighborsClassifier(n_neighbors=K_NEIGHBORS)
    knn_model.fit(X_train_scaled, y_train)

    y_pred = knn_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {accuracy:.4f}")
    print()
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    new_flower = pd.DataFrame(
        [[5.1, 3.5, 1.4, 0.2]],
        columns=FEATURE_NAMES,
    )
    predicted_species = knn_model.predict(scaler.transform(new_flower))
    print("Prediction for new flower")
    print(new_flower)
    print("Predicted species:", predicted_species[0])
    print()

    feature_ranges = build_feature_ranges(df)
    model_bundle = {
        "model": knn_model,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "feature_ranges": feature_ranges,
        "accuracy": float(accuracy),
        "k_neighbors": K_NEIGHBORS,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(model_bundle, MODEL_PATH)

    summary = {
        "model_type": "KNeighborsClassifier",
        "k_neighbors": K_NEIGHBORS,
        "dataset_rows": int(df.shape[0]),
        "dataset_columns": int(df.shape[1]),
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "feature_ranges": feature_ranges,
        "accuracy": float(accuracy),
        "classes": sorted(df[TARGET_NAME].unique().tolist()),
        "scaler_mean": {
            feature: float(value)
            for feature, value in zip(FEATURE_NAMES, scaler.mean_)
        },
        "scaler_scale": {
            feature: float(value)
            for feature, value in zip(FEATURE_NAMES, scaler.scale_)
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved model bundle to: {MODEL_PATH.name}")
    print(f"Saved summary to: {SUMMARY_PATH.name}")


if __name__ == "__main__":
    main()
