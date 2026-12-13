
"""
Baseline ML training for the 20-sign ASL recognition project.

IMPORTANT:
- Train data is used for fitting.
- Validation data is used for model selection.
- The official test dataset is NOT loaded by this script.

Run from the project root:
    python -m scripts.train_baselines
"""

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

DATA_DIR = Path("data/processed/dataset")
OUTPUT_DIR = Path("outputs/baseline_experiment")

TRAIN_PATH = DATA_DIR / "train.npz"
VAL_PATH = DATA_DIR / "val.npz"

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_split(path):
    """Load one dataset split without loading the test set."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        labels = data["labels"].astype(str)
        class_names = data["class_names"].astype(str)

    return X, y, labels, class_names


def validate_data(X_train, y_train, X_val, y_val,
                  train_classes, val_classes):

    if not np.array_equal(train_classes, val_classes):
        raise ValueError(
            "Training and validation class orders do not match."
        )

    if X_train.ndim != 3 or X_train.shape[1:] != (32, 144):
        raise ValueError(f"Unexpected training shape: {X_train.shape}")

    if X_val.ndim != 3 or X_val.shape[1:] != (32, 144):
        raise ValueError(f"Unexpected validation shape: {X_val.shape}")

    if not np.isfinite(X_train).all():
        raise ValueError("Training features contain non-finite values.")

    if not np.isfinite(X_val).all():
        raise ValueError("Validation features contain non-finite values.")

    n_classes = len(train_classes)

    if not np.all((y_train >= 0) & (y_train < n_classes)):
        raise ValueError("Invalid training class IDs.")

    if not np.all((y_val >= 0) & (y_val < n_classes)):
        raise ValueError("Invalid validation class IDs.")

    if len(np.unique(y_train)) != n_classes:
        raise ValueError("Some classes are missing from training data.")

    if len(np.unique(y_val)) != n_classes:
        raise ValueError("Some classes are missing from validation data.")

    if len(X_train) != len(y_train):
        raise ValueError("Training feature and label counts differ.")

    if len(X_val) != len(y_val):
        raise ValueError("Validation feature and label counts differ.")


# --------------------------------------------------
# DEFINE BASELINE MODELS
# --------------------------------------------------

def create_models():

    return {
        "Linear SVM": SVC(
            kernel="linear",
            C=1.0,
            probability=True,
            random_state=RANDOM_STATE,
        ),

        "RBF SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
        ),

        "KNN (k=3)": KNeighborsClassifier(
            n_neighbors=3,
            weights="distance",
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
    }


# --------------------------------------------------
# EVALUATE ONE MODEL ON VALIDATION DATA
# --------------------------------------------------

def evaluate_model(name, model, X_train, y_train,
                   X_val, y_val, class_names):

    # Scaling is fitted only on training data.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model),
    ])

    print(f"\nTraining {name}...")
    start = time.time()

    pipeline.fit(X_train, y_train)

    train_seconds = time.time() - start

    predictions = pipeline.predict(X_val)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_val, predictions),
        "macro_precision": precision_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_val, predictions, average="weighted", zero_division=0
        ),
        "training_seconds": train_seconds,
    }

    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Macro F1:  {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Training time: {train_seconds:.2f} seconds")

    report = classification_report(
        y_val,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names.tolist(),
        output_dict=True,
        zero_division=0,
    )

    confusion = confusion_matrix(
        y_val,
        predictions,
        labels=np.arange(len(class_names)),
    )

    return pipeline, metrics, report, confusion


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("20-SIGN ASL RECOGNITION: BASELINE MODEL TRAINING")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load ONLY training and validation datasets.
    print("\nLoading training and validation datasets...")

    X_train, y_train, train_labels, train_classes = (
        load_split(TRAIN_PATH)
    )

    X_val, y_val, val_labels, val_classes = (
        load_split(VAL_PATH)
    )

    validate_data(
        X_train, y_train,
        X_val, y_val,
        train_classes, val_classes,
    )

    print("\nDataset verification passed.")
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Number of classes:", len(train_classes))

    # Flatten 32 x 144 into 4608 features.
    X_train = X_train.reshape(len(X_train), -1)
    X_val = X_val.reshape(len(X_val), -1)

    print("Flattened training shape:", X_train.shape)
    print("Flattened validation shape:", X_val.shape)

    # Train and evaluate all candidate models.
    models = create_models()

    trained_models = {}
    results = {}
    reports = {}
    confusions = {}

    for name, model in models.items():

        pipeline, metrics, report, confusion = evaluate_model(
            name,
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            train_classes,
        )

        trained_models[name] = pipeline
        results[name] = metrics
        reports[name] = report
        confusions[name] = confusion

    # Compare models using validation macro F1 first,
    # then validation accuracy.
    ranking = sorted(
        results.keys(),
        key=lambda name: (
            results[name]["macro_f1"],
            results[name]["accuracy"],
        ),
        reverse=True,
    )

    best_name = ranking[0]
    best_model = trained_models[best_name]

    # Save comparison results.
    comparison = pd.DataFrame([
        results[name] for name in ranking
    ])

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    # Save the selected model's validation confusion matrix.
    best_confusion = confusions[best_name]

    pd.DataFrame(
        best_confusion,
        index=train_classes,
        columns=train_classes,
    ).to_csv(
        OUTPUT_DIR / "best_validation_confusion_matrix.csv"
    )

    # Save per-class validation metrics.
    best_report = reports[best_name]

    per_class = pd.DataFrame([
        {
            "sign": label,
            "precision": best_report[label]["precision"],
            "recall": best_report[label]["recall"],
            "f1_score": best_report[label]["f1-score"],
            "support": best_report[label]["support"],
        }
        for label in train_classes
    ])

    per_class.to_csv(
        OUTPUT_DIR / "best_validation_per_class.csv",
        index=False,
    )

    # Save the selected model.
    model_path = OUTPUT_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)

    # Save model metadata and class mapping.
    metadata = {
        "model_name": best_name,
        "input_shape": [32, 144],
        "flattened_features": 4608,
        "class_names": train_classes.tolist(),
        "class_to_id": {
            name: index
            for index, name in enumerate(train_classes)
        },
        "selection_metric": "validation_macro_f1",
        "validation_metrics": results[best_name],
        "test_evaluation_performed": False,
        "random_state": RANDOM_STATE,
    }

    with open(
        OUTPUT_DIR / "model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    # Final summary.
    print("\n" + "=" * 60)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 60)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSelected model:", best_name)
    print("Validation macro F1:", f"{results[best_name]['macro_f1']:.4f}")
    print("Validation accuracy:", f"{results[best_name]['accuracy']:.4f}")

    print("\nSaved outputs:")
    print("Model:", model_path)
    print("Comparison:", OUTPUT_DIR / "model_comparison.csv")
    print("Confusion matrix:", OUTPUT_DIR / "best_validation_confusion_matrix.csv")
    print("Per-class metrics:", OUTPUT_DIR / "best_validation_per_class.csv")
    print("Metadata:", OUTPUT_DIR / "model_metadata.json")

    print("\nOfficial test dataset was NOT loaded or evaluated.")

    print("\nBASELINE TRAINING COMPLETED")


if __name__ == "__main__":
    main()
