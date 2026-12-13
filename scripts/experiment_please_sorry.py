
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

DATA_DIR = Path("data/processed/dataset")
MODEL_PATH = Path("outputs/baseline_experiment/best_model.joblib")
METADATA_PATH = Path("outputs/baseline_experiment/model_metadata.json")
OUTPUT_DIR = Path("outputs/please_sorry_experiment")

SIGNS = ["please", "sorry"]


def load_split(name):
    """Load and filter only PLEASE and SORRY samples."""
    path = DATA_DIR / f"{name}.npz"

    with np.load(path, allow_pickle=True) as data:
        X = data["X"].astype(np.float32)
        labels = data["labels"].astype(str)

    mask = np.isin(labels, SIGNS)

    X = X[mask].reshape(mask.sum(), -1)
    labels = labels[mask]

    return X, labels


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("PLEASE VS SORRY: BINARY CLASSIFIER EXPERIMENT")
    print("=" * 55)

    # Load only training and validation data.
    print("\nLoading training and validation data...")

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Training shape:", X_train.shape)

    # Train isolated binary classifier.
    binary_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="linear",
            C=1.0,
            probability=True,
            random_state=42,
        )),
    ])

    print("\nTraining binary PLEASE/SORRY classifier...")
    binary_model.fit(X_train, y_train)

    binary_predictions = binary_model.predict(X_val)

    # Load existing 20-class model.
    print("\nLoading existing 20-sign model...")

    full_model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    class_names = np.array(metadata["class_names"])

    # Convert numeric predictions into sign names.
    full_predictions = class_names[full_model.predict(X_val)]

    # Other sign predictions count as incorrect.
    full_predictions = np.where(
        np.isin(full_predictions, SIGNS),
        full_predictions,
        "other",
    )

    # ------------------------------------------
    # BINARY CLASSIFIER RESULTS
    # ------------------------------------------

    print("\n" + "=" * 55)
    print("BINARY CLASSIFIER RESULTS")
    print("=" * 55)

    print(
        "Accuracy:",
        round(accuracy_score(y_val, binary_predictions), 4)
    )

    print(
        "Macro F1:",
        round(
            f1_score(
                y_val,
                binary_predictions,
                labels=SIGNS,
                average="macro",
                zero_division=0,
            ),
            4,
        ),
    )

    print("\nBinary confusion matrix:")
    print(confusion_matrix(
        y_val,
        binary_predictions,
        labels=SIGNS,
    ))

    print("\nClassification report:")
    print(classification_report(
        y_val,
        binary_predictions,
        labels=SIGNS,
        zero_division=0,
    ))

    # ------------------------------------------
    # EXISTING 20-CLASS MODEL RESULTS
    # ------------------------------------------

    print("\n" + "=" * 55)
    print("EXISTING 20-CLASS MODEL RESULTS")
    print("=" * 55)

    print(
        "Accuracy:",
        round(np.mean(full_predictions == y_val), 4)
    )

    print("\nPredictions:")

    for actual, binary, full in zip(
        y_val,
        binary_predictions,
        full_predictions,
    ):
        print(
            f"Actual: {actual:7s} | "
            f"Binary: {binary:7s} | "
            f"20-class: {full}"
        )

    # ------------------------------------------
    # SAVE ISOLATED EXPERIMENT
    # ------------------------------------------

    binary_model_path = OUTPUT_DIR / "please_sorry_model.joblib"

    joblib.dump(binary_model, binary_model_path)

    print("\n" + "=" * 55)
    print("EXPERIMENT COMPLETED")
    print("=" * 55)

    print("Binary model saved to:", binary_model_path)
    print("Original 20-sign model was not modified.")
    print("Official test dataset was not loaded or evaluated.")


if __name__ == "__main__":
    main()
