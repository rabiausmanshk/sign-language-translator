
"""Compare baseline ExtraTrees, SMOTE and random oversampling.

Training: ASL Citizen train + MS-ASL train.
Validation: ASL Citizen validation only.
No official test data is loaded.
Existing candidate model is never modified.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler


ROOT = Path(__file__).resolve().parents[1]

CITIZEN_TRAIN = ROOT / "data/processed/dataset/train.npz"
MS_ASL_TRAIN = ROOT / "data/processed/ms_asl_dataset/train.npz"
CITIZEN_VAL = ROOT / "data/processed/dataset/val.npz"

OUTPUT_DIR = ROOT / "outputs/class_balancing_experiment"

RANDOM_STATE = 42


def load_npz(path):
    if not path.exists():
        raise FileNotFoundError(path)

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

    position = X.reshape(n, -1)
    return np.concatenate([position, relative], axis=1)


def create_classifier(class_weight):
    return ExtraTreesClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def create_experiments():
    return {
        "Baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", create_classifier("balanced")),
        ]),

        "SMOTE": ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("sampler", SMOTE(
                random_state=RANDOM_STATE,
                k_neighbors=3,
            )),
            ("classifier", create_classifier(None)),
        ]),

        "Random Oversampling": ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("sampler", RandomOverSampler(
                random_state=RANDOM_STATE,
            )),
            ("classifier", create_classifier(None)),
        ]),
    }


def main():
    print("=" * 65)
    print("CLASS BALANCING EXPERIMENT")
    print("=" * 65)

    citizen = load_npz(CITIZEN_TRAIN)
    msasl = load_npz(MS_ASL_TRAIN)
    validation = load_npz(CITIZEN_VAL)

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
    print("Citizen train:", len(citizen["y"]))
    print("MS-ASL train:", len(msasl["y"]))
    print("Combined train:", len(y_train))
    print("Citizen validation:", len(y_val))

    print("\nCreating wrist-relative features...")
    X_train = make_features(X_train_raw)
    X_val = make_features(X_val_raw)

    print("Training features:", X_train.shape)
    print("Validation features:", X_val.shape)

    experiments = create_experiments()
    results = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in experiments.items():
        print(f"\n{'=' * 65}")
        print("RUNNING:", name)
        print("=" * 65)

        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        macro_f1 = f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0,
        )
        weighted_f1 = f1_score(
            y_val, predictions,
            average="weighted",
            zero_division=0,
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"Training time: {elapsed:.2f}s")

        print("\nPer-class results:")
        print(classification_report(
            y_val,
            predictions,
            labels=np.arange(len(class_names)),
            target_names=class_names.tolist(),
            zero_division=0,
        ))

        results.append({
            "experiment": name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "training_seconds": elapsed,
        })

        pd.DataFrame({
            "expected": class_names[y_val],
            "predicted": class_names[predictions],
            "correct": predictions == y_val,
        }).to_csv(
            OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_predictions.csv",
            index=False,
        )

    comparison = pd.DataFrame(results)
    comparison.to_csv(
        OUTPUT_DIR / "balancing_comparison.csv",
        index=False,
    )

    print("\nFINAL COMPARISON")
    print("=" * 65)
    print(comparison.to_string(index=False))

    print("\nSaved results to:", OUTPUT_DIR)
    print("Official test data was not loaded.")
    print("Existing candidate model was not modified.")


if __name__ == "__main__":
    main()
