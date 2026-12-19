
"""Training vs validation diagnostic for combined wrist-relative model."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report


ROOT = Path(__file__).resolve().parents[1]

CITIZEN_TRAIN = ROOT / "data/processed/dataset/train.npz"
MS_ASL_TRAIN = ROOT / "data/processed/ms_asl_dataset/train.npz"
CITIZEN_VAL = ROOT / "data/processed/dataset/val.npz"

OUTPUT_DIR = ROOT / "outputs/overfitting_diagnostic"


def load_data(path):
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key].copy() for key in data.files}


def make_features(X):
    n, seq_len, _ = X.shape
    landmarks = X.reshape(n, seq_len, 48, 3)

    left = landmarks[:, :, 0:21, :].copy()
    right = landmarks[:, :, 21:42, :].copy()

    left_valid = np.any(np.abs(left) > 1e-8, axis=3)
    right_valid = np.any(np.abs(right) > 1e-8, axis=3)

    left_relative = left - left[:, :, 0:1, :]
    right_relative = right - right[:, :, 0:1, :]

    left_relative[~(left_valid & left_valid[:, :, 0:1])] = 0
    right_relative[~(right_valid & right_valid[:, :, 0:1])] = 0

    relative = np.concatenate([
        left_relative[:, :, 1:, :].reshape(n, -1),
        right_relative[:, :, 1:, :].reshape(n, -1),
    ], axis=1)

    return np.concatenate([X.reshape(n, -1), relative], axis=1)


def main():
    print("=" * 65)
    print("OVERFITTING DIAGNOSTIC")
    print("=" * 65)

    citizen = load_data(CITIZEN_TRAIN)
    msasl = load_data(MS_ASL_TRAIN)
    validation = load_data(CITIZEN_VAL)

    class_names = citizen["class_names"].astype(str)

    for name, data in [
        ("MS-ASL", msasl),
        ("Validation", validation),
    ]:
        if not np.array_equal(data["class_names"].astype(str), class_names):
            raise ValueError(f"{name}: class order mismatch.")

    X_train_raw = np.concatenate([
        citizen["X"], msasl["X"]
    ]).astype(np.float32)

    y_train = np.concatenate([
        citizen["y"], msasl["y"]
    ]).astype(int)

    X_val_raw = validation["X"].astype(np.float32)
    y_val = validation["y"].astype(int)

    print("\nPreparing wrist-relative features...")
    X_train = make_features(X_train_raw)
    X_val = make_features(X_val_raw)

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    print("\nTraining baseline ExtraTrees...")
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_predictions)
    val_accuracy = accuracy_score(y_val, val_predictions)

    train_f1 = f1_score(
        y_train, train_predictions,
        average="macro", zero_division=0
    )
    val_f1 = f1_score(
        y_val, val_predictions,
        average="macro", zero_division=0
    )

    print("\n" + "=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    print(f"Training accuracy:   {train_accuracy:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Accuracy gap:        {train_accuracy - val_accuracy:.4f}")

    print(f"\nTraining macro F1:   {train_f1:.4f}")
    print(f"Validation macro F1: {val_f1:.4f}")
    print(f"Macro F1 gap:        {train_f1 - val_f1:.4f}")

    print("\nTRAINING CLASSIFICATION REPORT")
    print(classification_report(
        y_train,
        train_predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names.tolist(),
        zero_division=0,
    ))

    print("\nVALIDATION CLASSIFICATION REPORT")
    print(classification_report(
        y_val,
        val_predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names.tolist(),
        zero_division=0,
    ))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame([{
        "training_accuracy": train_accuracy,
        "validation_accuracy": val_accuracy,
        "accuracy_gap": train_accuracy - val_accuracy,
        "training_macro_f1": train_f1,
        "validation_macro_f1": val_f1,
        "macro_f1_gap": train_f1 - val_f1,
    }])

    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

    print("\nSaved:", OUTPUT_DIR / "summary.csv")
    print("Official test data was not loaded.")
    print("Existing candidate model was not modified.")


if __name__ == "__main__":
    main()
