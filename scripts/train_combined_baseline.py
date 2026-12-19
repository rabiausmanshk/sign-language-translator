
"""Combined ASL Citizen + MS-ASL training experiment.

Training:
    ASL Citizen train + MS-ASL train

Validation:
    ASL Citizen validation ONLY

The official ASL Citizen test set is never loaded.
Existing baseline outputs are never modified.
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
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

CITIZEN_TRAIN = Path("data/processed/dataset/train.npz")
CITIZEN_VAL = Path("data/processed/dataset/val.npz")
MS_ASL_TRAIN = Path("data/processed/ms_asl_dataset/train.npz")

OUTPUT_DIR = Path("outputs/combined_experiment")

RANDOM_STATE = 42
EXPECTED_SHAPE = (32, 144)


# --------------------------------------------------
# LOAD AND VALIDATE
# --------------------------------------------------

def load_npz(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        return {key: data[key].copy() for key in data.files}


def validate_split(data, name, class_names):
    required = {"X", "y", "class_names", "participants"}

    missing = required - set(data)
    if missing:
        raise ValueError(f"{name} missing keys: {missing}")

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    classes = data["class_names"].astype(str)

    if not np.array_equal(classes, class_names):
        raise ValueError(f"{name}: class order mismatch.")

    if X.ndim != 3 or X.shape[1:] != EXPECTED_SHAPE:
        raise ValueError(f"{name}: invalid X shape {X.shape}")

    if len(X) != len(y):
        raise ValueError(f"{name}: X/y count mismatch.")

    if not np.isfinite(X).all():
        raise ValueError(f"{name}: non-finite features.")

    if not np.all((y >= 0) & (y < len(class_names))):
        raise ValueError(f"{name}: invalid class IDs.")

    if len(np.unique(y)) != len(class_names):
        raise ValueError(f"{name}: one or more classes are missing.")

    if len(data["participants"]) != len(X):
        raise ValueError(f"{name}: participant count mismatch.")

    return X, y


# --------------------------------------------------
# MODELS
# --------------------------------------------------

def create_models():
    return {
        "Linear SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="linear",
                C=1.0,
                probability=True,
                random_state=RANDOM_STATE,
            )),
        ]),

        "RBF SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=RANDOM_STATE,
            )),
        ]),

        "KNN (k=3)": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=3,
                weights="distance",
            )),
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                random_state=RANDOM_STATE,
            )),
        ]),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(name, model, X_train, y_train,
                   X_val, y_val, class_names):

    print(f"\nTraining {name}...")
    start = time.time()

    model.fit(X_train, y_train)

    elapsed = time.time() - start
    predictions = model.predict(X_val)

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
        "training_seconds": elapsed,
    }

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Training time: {elapsed:.2f}s")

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

    return model, metrics, report, confusion


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("=" * 65)
    print("COMBINED ASL CITIZEN + MS-ASL TRAINING")
    print("=" * 65)

    print("\nLoading training and validation data...")

    citizen_train = load_npz(CITIZEN_TRAIN)
    msasl_train = load_npz(MS_ASL_TRAIN)
    citizen_val = load_npz(CITIZEN_VAL)

    class_names = citizen_train["class_names"].astype(str)

    X_citizen, y_citizen = validate_split(
        citizen_train, "Citizen train", class_names
    )

    X_msasl, y_msasl = validate_split(
        msasl_train, "MS-ASL train", class_names
    )

    X_val, y_val = validate_split(
        citizen_val, "Citizen validation", class_names
    )

    # Namespace participant IDs to avoid accidental collisions.
    citizen_people = np.array([
        f"citizen:{p}" for p in citizen_train["participants"]
    ])

    msasl_people = np.array([
        f"msasl:{p}" for p in msasl_train["participants"]
    ])

    combined_people = np.concatenate([
        citizen_people, msasl_people
    ])

    if len(combined_people) != len(X_citizen) + len(X_msasl):
        raise ValueError("Combined participant count mismatch.")

    X_train = np.concatenate([X_citizen, X_msasl], axis=0)
    y_train = np.concatenate([y_citizen, y_msasl], axis=0)

    print("\nDataset verification:")
    print("Citizen training samples:", len(X_citizen))
    print("MS-ASL training samples:", len(X_msasl))
    print("Combined training samples:", len(X_train))
    print("Citizen validation samples:", len(X_val))
    print("Unique training signers:", len(np.unique(combined_people)))
    print("Number of classes:", len(class_names))

    print("\nCombined class distribution:")
    for i, label in enumerate(class_names):
        print(f"{label:12} {(y_train == i).sum()}")

    # Flatten sequences.
    X_train = X_train.reshape(len(X_train), -1)
    X_val = X_val.reshape(len(X_val), -1)

    print("\nFlattened training shape:", X_train.shape)
    print("Flattened validation shape:", X_val.shape)

    models = create_models()

    trained_models = {}
    results = {}
    reports = {}
    confusions = {}

    for name, model in models.items():
        fitted, metrics, report, confusion = evaluate_model(
            name,
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            class_names,
        )

        trained_models[name] = fitted
        results[name] = metrics
        reports[name] = report
        confusions[name] = confusion

    # Rank using Citizen validation macro F1.
    ranking = sorted(
        results,
        key=lambda name: (
            results[name]["macro_f1"],
            results[name]["accuracy"],
        ),
        reverse=True,
    )

    best_name = ranking[0]
    best_model = trained_models[best_name]

    # Create a separate output directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame([
        results[name] for name in ranking
    ])

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    pd.DataFrame(
        confusions[best_name],
        index=class_names,
        columns=class_names,
    ).to_csv(
        OUTPUT_DIR / "best_validation_confusion_matrix.csv"
    )

    best_report = reports[best_name]

    per_class = pd.DataFrame([
        {
            "sign": label,
            "precision": best_report[label]["precision"],
            "recall": best_report[label]["recall"],
            "f1_score": best_report[label]["f1-score"],
            "support": best_report[label]["support"],
        }
        for label in class_names
    ])

    per_class.to_csv(
        OUTPUT_DIR / "best_validation_per_class.csv",
        index=False,
    )

    model_path = OUTPUT_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)

    metadata = {
        "model_name": best_name,
        "input_shape": [32, 144],
        "flattened_features": 4608,
        "class_names": class_names.tolist(),
        "class_to_id": {
            label: i for i, label in enumerate(class_names)
        },
        "training_sources": {
            "ASL_Citizen_train": len(X_citizen),
            "MS_ASL_train": len(X_msasl),
        },
        "total_training_samples": len(X_train),
        "unique_training_signers": len(np.unique(combined_people)),
        "validation_source": "ASL Citizen validation only",
        "validation_samples": len(X_val),
        "selection_metric": "validation_macro_f1",
        "validation_metrics": results[best_name],
        "official_test_loaded": False,
        "random_state": RANDOM_STATE,
        "ms_asl_thankyou_mapping": (
            "MS-ASL 'thank you' mapped to project label 'thankyou'; "
            "provisional equivalence"
        ),
    }

    with open(
        OUTPUT_DIR / "model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("VALIDATION COMPARISON")
    print("=" * 65)

    print(comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ))

    print("\nSelected model:", best_name)
    print("Validation macro F1:", f"{results[best_name]['macro_f1']:.4f}")
    print("Validation accuracy:", f"{results[best_name]['accuracy']:.4f}")

    print("\nSaved to:", OUTPUT_DIR)
    print("Model:", model_path)
    print("\nOfficial test set was NOT loaded or evaluated.")
    print("Original baseline outputs were NOT modified.")
    print("\nCOMBINED TRAINING COMPLETED")


if __name__ == "__main__":
    main()
