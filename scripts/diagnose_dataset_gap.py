
"""Compare in-sample performance across ASL Citizen and MS-ASL."""

from pathlib import Path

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

OUTPUT_DIR = ROOT / "outputs/dataset_gap_diagnostic"


def load_data(path):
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


def evaluate(model, name, X, y):
    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    macro_f1 = f1_score(
        y, predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y, predictions, average="weighted", zero_division=0
    )

    print(f"\n{name}")
    print("-" * 45)
    print(f"Samples:      {len(y)}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Macro F1:     {macro_f1:.4f}")
    print(f"Weighted F1:  {weighted_f1:.4f}")

    return {
        "dataset": name,
        "samples": len(y),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def main():
    print("=" * 60)
    print("DATASET PERFORMANCE COMPARISON")
    print("=" * 60)

    citizen = load_data(CITIZEN_TRAIN)
    msasl = load_data(MS_ASL_TRAIN)
    validation = load_data(CITIZEN_VAL)

    class_names = citizen["class_names"].astype(str)

    for name, data in [
        ("MS-ASL", msasl),
        ("Citizen validation", validation),
    ]:
        if not np.array_equal(
            data["class_names"].astype(str), class_names
        ):
            raise ValueError(f"{name}: class order mismatch.")

    # Fit on the same combined training data as the candidate model.
    X_citizen_raw = citizen["X"].astype(np.float32)
    y_citizen = citizen["y"].astype(int)

    X_msasl_raw = msasl["X"].astype(np.float32)
    y_msasl = msasl["y"].astype(int)

    X_val_raw = validation["X"].astype(np.float32)
    y_val = validation["y"].astype(int)

    X_combined_raw = np.concatenate([
        X_citizen_raw, X_msasl_raw
    ])
    y_combined = np.concatenate([y_citizen, y_msasl])

    print("\nDataset sizes:")
    print("Citizen train:", len(y_citizen))
    print("MS-ASL train:", len(y_msasl))
    print("Combined train:", len(y_combined))
    print("Citizen validation:", len(y_val))

    print("\nPreparing features...")
    X_citizen = make_features(X_citizen_raw)
    X_msasl = make_features(X_msasl_raw)
    X_val = make_features(X_val_raw)

    X_combined = np.concatenate([X_citizen, X_msasl])

    print("Feature count:", X_combined.shape[1])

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

    print("\nTraining on Citizen + MS-ASL...")
    model.fit(X_combined, y_combined)

    results = []

    results.append(evaluate(
        model, "ASL CITIZEN TRAIN (seen during fitting)",
        X_citizen, y_citizen
    ))

    results.append(evaluate(
        model, "MS-ASL TRAIN (seen during fitting)",
        X_msasl, y_msasl
    ))

    results.append(evaluate(
        model, "ASL CITIZEN VALIDATION (unseen during fitting)",
        X_val, y_val
    ))

    comparison = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "dataset_comparison.csv"
    comparison.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)
    print(comparison.to_string(index=False))

    print("\nSaved:", output_path)
    print("Official test data was not loaded.")
    print("Existing candidate model was not modified.")


if __name__ == "__main__":
    main()
