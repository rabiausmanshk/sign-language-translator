
"""5-fold participant-grouped CV on combined Citizen + MS-ASL training data.

Uses only the training splits of both datasets.
No official validation or test data is loaded.
Existing candidate model is not modified.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]

CITIZEN_TRAIN = ROOT / "data/processed/dataset/train.npz"
MS_ASL_TRAIN = ROOT / "data/processed/ms_asl_dataset/train.npz"

OUTPUT_DIR = ROOT / "outputs/combined_grouped_cv"

N_SPLITS = 5
RANDOM_STATE = 42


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
    print("COMBINED PARTICIPANT-GROUPED CROSS-VALIDATION")
    print("=" * 65)

    citizen = load_data(CITIZEN_TRAIN)
    msasl = load_data(MS_ASL_TRAIN)

    class_names = citizen["class_names"].astype(str)

    if not np.array_equal(
        msasl["class_names"].astype(str), class_names
    ):
        raise ValueError("Class order mismatch between datasets.")

    X_raw = np.concatenate([
        citizen["X"],
        msasl["X"],
    ]).astype(np.float32)

    y = np.concatenate([
        citizen["y"],
        msasl["y"],
    ]).astype(int)

    # Namespace participant IDs to avoid accidental collisions
    # between independently named datasets.
    citizen_groups = np.array([
        f"citizen:{p}" for p in citizen["participants"]
    ])

    msasl_groups = np.array([
        f"msasl:{p}" for p in msasl["participants"]
    ])

    groups = np.concatenate([
        citizen_groups,
        msasl_groups,
    ])

    if len(X_raw) != len(y) or len(y) != len(groups):
        raise ValueError("Sample, label, and participant counts differ.")

    if np.any(y < 0) or np.any(y >= len(class_names)):
        raise ValueError("Invalid class labels found.")

    if not np.isfinite(X_raw).all():
        raise ValueError("Non-finite input values found.")

    print("\nDataset information:")
    print("Citizen training samples:", len(citizen["y"]))
    print("MS-ASL training samples:", len(msasl["y"]))
    print("Combined samples:", len(y))
    print("Unique participants:", len(np.unique(groups)))
    print("Number of classes:", len(class_names))

    print("\nPreparing combined wrist-relative features...")
    X = make_features(X_raw)
    print("Feature shape:", X.shape)

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])

        if train_groups.intersection(test_groups):
            raise RuntimeError(
                f"Participant leakage detected in fold {fold}."
            )

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        print("\n" + "=" * 65)
        print(f"FOLD {fold}/{N_SPLITS}")
        print("=" * 65)

        print("Training samples:", len(train_idx))
        print("Held-out samples:", len(test_idx))
        print("Training participants:", len(train_groups))
        print("Held-out participants:", len(test_groups))
        print("Participant overlap: 0")

        model = create_model()

        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
        weighted_f1 = f1_score(
            y_test, predictions,
            average="weighted", zero_division=0
        )

        print(f"Accuracy:    {accuracy:.4f}")
        print(f"Macro F1:    {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"Time:        {elapsed:.2f}s")

        results.append({
            "fold": fold,
            "train_samples": len(train_idx),
            "held_out_samples": len(test_idx),
            "train_participants": len(train_groups),
            "held_out_participants": len(test_groups),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "training_seconds": elapsed,
        })

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        OUTPUT_DIR / "fold_results.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FIVE-FOLD RESULTS")
    print("=" * 65)
    print(comparison.to_string(index=False))

    print("\nMEAN AND STANDARD DEVIATION")
    print("-" * 65)

    for metric in ["accuracy", "macro_f1", "weighted_f1"]:
        print(
            f"{metric}: "
            f"{comparison[metric].mean():.4f} "
            f"+/- {comparison[metric].std():.4f}"
        )

    print("\nSaved:", OUTPUT_DIR / "fold_results.csv")
    print("Only Citizen and MS-ASL training splits were used.")
    print("Official validation and test splits were not loaded.")
    print("Existing candidate model was not modified.")


if __name__ == "__main__":
    main()
