
"""Combined Citizen + MS-ASL experiment using wrist-relative features.

Training: ASL Citizen train + MS-ASL train.
Validation: ASL Citizen validation only.
Official test set is never loaded.
Existing scripts, models, and outputs are not modified.
"""

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

CITIZEN_TRAIN = ROOT / "data/processed/dataset/train.npz"
MS_ASL_TRAIN = ROOT / "data/processed/ms_asl_dataset/train.npz"
CITIZEN_VAL = ROOT / "data/processed/dataset/val.npz"

OUTPUT_DIR = ROOT / "outputs/combined_wrist_relative_experiment"

RANDOM_STATE = 42
EXPECTED_SHAPE = (32, 144)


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
        raise ValueError(f"{name}: invalid feature shape {X.shape}")

    if len(X) != len(y):
        raise ValueError(f"{name}: X/y count mismatch.")

    if not np.isfinite(X).all():
        raise ValueError(f"{name}: non-finite features.")

    if not np.all((y >= 0) & (y < len(class_names))):
        raise ValueError(f"{name}: invalid class IDs.")

    if len(np.unique(y)) != len(class_names):
        raise ValueError(f"{name}: one or more classes missing.")

    if len(data["participants"]) != len(X):
        raise ValueError(f"{name}: participant count mismatch.")

    return X, y


def make_features(X):
    n_samples, seq_len, _ = X.shape
    landmarks = X.reshape(n_samples, seq_len, 48, 3)

    left_hand = landmarks[:, :, 0:21, :].copy()
    right_hand = landmarks[:, :, 21:42, :].copy()

    left_wrist = left_hand[:, :, 0:1, :]
    right_wrist = right_hand[:, :, 0:1, :]

    left_valid = np.any(np.abs(left_hand) > 1e-8, axis=3)
    right_valid = np.any(np.abs(right_hand) > 1e-8, axis=3)

    left_wrist_valid = left_valid[:, :, 0:1]
    right_wrist_valid = right_valid[:, :, 0:1]

    left_relative = left_hand - left_wrist
    right_relative = right_hand - right_wrist

    left_relative[~(left_valid & left_wrist_valid)] = 0.0
    right_relative[~(right_valid & right_wrist_valid)] = 0.0

    left_relative = left_relative[:, :, 1:, :]
    right_relative = right_relative[:, :, 1:, :]

    relative = np.concatenate(
        [
            left_relative.reshape(n_samples, -1),
            right_relative.reshape(n_samples, -1),
        ],
        axis=1,
    )

    position = X.reshape(n_samples, -1)
    combined = np.concatenate([position, relative], axis=1)

    return combined


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def main():
    print("=" * 65)
    print("COMBINED WRIST-RELATIVE EXPERIMENT")
    print("=" * 65)

    print("\nLoading datasets...")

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

    print("\nDataset verification:")
    print("Citizen train:", X_citizen.shape)
    print("MS-ASL train:", X_msasl.shape)
    print("Citizen validation:", X_val.shape)

    # Apply the exact same transformation to all three splits.
    print("\nConstructing wrist-relative features...")

    X_citizen_features = make_features(X_citizen)
    X_msasl_features = make_features(X_msasl)
    X_val_features = make_features(X_val)

    X_train = np.concatenate(
        [X_citizen_features, X_msasl_features], axis=0
    )
    y_train = np.concatenate([y_citizen, y_msasl], axis=0)

    if X_train.shape[1] != 8448 or X_val_features.shape[1] != 8448:
        raise ValueError("Unexpected wrist-relative feature dimension.")

    print("\nFinal feature shapes:")
    print("Combined training:", X_train.shape)
    print("Validation:", X_val_features.shape)
    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_val))

    print("\nTraining ExtraTrees...")
    model = create_model()

    start = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - start

    print(f"Training completed in {training_seconds:.2f} seconds.")

    predictions = model.predict(X_val_features)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val, predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_val, predictions, average="weighted", zero_division=0
    )

    print("\n" + "=" * 65)
    print("VALIDATION RESULTS")
    print("=" * 65)
    print(f"Accuracy: {accuracy:.4f} ({int((predictions == y_val).sum())}/{len(y_val)})")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nPER-CLASS REPORT")
    print(classification_report(
        y_val,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names.tolist(),
        zero_division=0,
    ))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "model": "ExtraTrees wrist-relative",
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "correct": int((predictions == y_val).sum()),
        "total": len(y_val),
        "training_samples": len(y_train),
        "citizen_training_samples": len(X_citizen),
        "ms_asl_training_samples": len(X_msasl),
        "validation_samples": len(X_val),
        "features": int(X_train.shape[1]),
        "training_seconds": training_seconds,
    }

    pd.DataFrame([results]).to_csv(
        OUTPUT_DIR / "validation_results.csv", index=False
    )

    cm = confusion_matrix(
        y_val, predictions, labels=np.arange(len(class_names))
    )
    pd.DataFrame(
        cm, index=class_names, columns=class_names
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    report = classification_report(
        y_val,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names.tolist(),
        output_dict=True,
        zero_division=0,
    )

    per_class = pd.DataFrame([
        {
            "sign": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1_score": report[label]["f1-score"],
            "support": report[label]["support"],
        }
        for label in class_names
    ])

    per_class.to_csv(
        OUTPUT_DIR / "per_class_results.csv", index=False
    )

    prediction_df = pd.DataFrame({
        "expected": class_names[y_val],
        "predicted": class_names[predictions],
        "correct": predictions == y_val,
    })

    prediction_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv", index=False
    )

    joblib.dump(model, OUTPUT_DIR / "candidate_model.joblib")

    metadata = {
        **results,
        "input_shape": [32, 144],
        "feature_description": (
            "Position features plus left/right hand wrist-relative "
            "landmark coordinates"
        ),
        "class_names": class_names.tolist(),
        "validation_source": "ASL Citizen validation only",
        "official_test_loaded": False,
        "random_state": RANDOM_STATE,
    }

    with open(
        OUTPUT_DIR / "metadata.json", "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nSaved results to:", OUTPUT_DIR)
    print("Candidate model saved separately.")
    print("Official test set was NOT loaded.")
    print("Existing application model was NOT modified.")
    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
