
"""Compare position, wrist-relative, and combined features."""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]

CITIZEN_TRAIN = ROOT / "data/processed/dataset/train.npz"
MS_ASL_TRAIN = ROOT / "data/processed/ms_asl_dataset/train.npz"
CITIZEN_VAL = ROOT / "data/processed/dataset/val.npz"

OUTPUT_DIR = ROOT / "outputs/feature_representation_experiment"


def load_data(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=True) as data:
        return {key: data[key].copy() for key in data.files}


def make_feature_sets(X):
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

    position = X.reshape(n, -1)

    return {
        "Position only": position,
        "Wrist-relative only": relative,
        "Position + wrist-relative": np.concatenate(
            [position, relative], axis=1
        ),
    }


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def evaluate(model, X, y):
    predictions = model.predict(X)

    return {
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, predictions, average="weighted", zero_division=0
        ),
    }


def main():
    print("=" * 65)
    print("FEATURE REPRESENTATION EXPERIMENT")
    print("=" * 65)

    citizen = load_data(CITIZEN_TRAIN)
    msasl = load_data(MS_ASL_TRAIN)
    validation = load_data(CITIZEN_VAL)

    class_names = citizen["class_names"].astype(str)

    for name, data in [
        ("MS-ASL", msasl),
        ("Validation", validation),
    ]:
        if not np.array_equal(
            data["class_names"].astype(str), class_names
        ):
            raise ValueError(f"{name}: class order mismatch.")

    X_train_raw = np.concatenate([
        citizen["X"], msasl["X"]
    ]).astype(np.float32)

    y_train = np.concatenate([
        citizen["y"], msasl["y"]
    ]).astype(int)

    X_val_raw = validation["X"].astype(np.float32)
    y_val = validation["y"].astype(int)

    print("\nDataset sizes:")
    print("Combined training:", len(y_train))
    print("Citizen validation:", len(y_val))

    print("\nPreparing feature representations...")
    train_sets = make_feature_sets(X_train_raw)
    val_sets = make_feature_sets(X_val_raw)

    results = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name in train_sets:
        X_train = train_sets[name]
        X_val = val_sets[name]

        print("\n" + "=" * 65)
        print("RUNNING:", name)
        print("=" * 65)
        print("Training features:", X_train.shape)
        print("Validation features:", X_val.shape)

        model = create_model()

        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        train_metrics = evaluate(model, X_train, y_train)
        val_metrics = evaluate(model, X_val, y_val)

        print(f"\nTraining accuracy:   {train_metrics['accuracy']:.4f}")
        print(f"Validation accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Training macro F1:   {train_metrics['macro_f1']:.4f}")
        print(f"Validation macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Training time:       {elapsed:.2f}s")

        results.append({
            "feature_set": name,
            "feature_count": X_train.shape[1],
            "train_accuracy": train_metrics["accuracy"],
            "validation_accuracy": val_metrics["accuracy"],
            "accuracy_gap": (
                train_metrics["accuracy"] - val_metrics["accuracy"]
            ),
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "macro_f1_gap": (
                train_metrics["macro_f1"] - val_metrics["macro_f1"]
            ),
            "validation_weighted_f1": val_metrics["weighted_f1"],
            "training_seconds": elapsed,
        })

    comparison = pd.DataFrame(results)
    comparison.to_csv(
        OUTPUT_DIR / "feature_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)
    print(comparison.to_string(index=False))

    print("\nSaved:", OUTPUT_DIR / "feature_comparison.csv")
    print("Official test data was not loaded.")
    print("Existing candidate model was not modified.")


if __name__ == "__main__":
    main()
