
"""Evaluate a dedicated NO-vs-rest classifier.

Uses only train.npz and the same 5-fold participant-grouped
cross-validation configuration as the ExtraTrees experiment.

Does not modify the live model or use official validation/test data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "dataset" / "train.npz"
FULL_PREDICTIONS_PATH = (
    ROOT / "outputs" / "advanced_model_experiment"
    / "extra_trees_oof_predictions.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "no_vs_rest_experiment"

N_SPLITS = 5
RANDOM_STATE = 42


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            C=1,
            class_weight="balanced",
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
    )


def print_metrics(name, y_true, y_pred):
    print(f"\n===== {name} =====")

    print("Accuracy:", round(
        accuracy_score(y_true, y_pred), 4
    ))

    print("NO precision:", round(
        precision_score(y_true, y_pred, zero_division=0), 4
    ))

    print("NO recall:", round(
        recall_score(y_true, y_pred, zero_division=0), 4
    ))

    print("NO F1:", round(
        f1_score(y_true, y_pred, zero_division=0), 4
    ))

    print("\nConfusion matrix")
    print("Rows = actual [NO, OTHER]")
    print("Columns = predicted [NO, OTHER]")
    print(confusion_matrix(y_true, y_pred, labels=[1, 0]))

    print("\nClassification report")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["OTHER", "NO"],
        zero_division=0,
    ))


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not FULL_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(FULL_PREDICTIONS_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH, allow_pickle=False)

    X = data["X"].astype(np.float32).reshape(len(data["X"]), -1)
    labels = data["labels"]
    participants = data["participants"]
    sample_ids = data["sample_ids"]
    video_files = data["video_files"]

    # Binary target: NO = 1, every other sign = 0.
    y = (labels == "no").astype(np.int64)

    print("TOTAL TRAINING SAMPLES:", len(y))
    print("NO samples:", int(y.sum()))
    print("OTHER samples:", int((y == 0).sum()))
    print("PARTICIPANTS:", len(np.unique(participants)))
    print("FEATURE SHAPE:", X.shape)

    if y.sum() == 0:
        raise ValueError("No NO samples found.")

    # Load existing full-model out-of-fold predictions.
    full = pd.read_csv(FULL_PREDICTIONS_PATH)

    if full["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs in ExtraTrees predictions.")

    full = full.set_index("sample_id")

    if set(sample_ids) != set(full.index):
        raise ValueError(
            "ExtraTrees predictions do not match training sample IDs."
        )

    # Recreate the exact grouped folds.
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_predictions = np.full(len(y), -1, dtype=np.int64)
    oof_probabilities = np.full(len(y), np.nan, dtype=np.float64)
    fold_numbers = np.zeros(len(y), dtype=np.int64)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups=participants),
        start=1,
    ):
        train_groups = set(participants[train_idx])
        val_groups = set(participants[val_idx])

        if train_groups.intersection(val_groups):
            raise ValueError(f"Participant leakage in fold {fold}.")

        model = make_model()
        model.fit(X[train_idx], y[train_idx])

        predictions = model.predict(X[val_idx])
        probabilities = model.predict_proba(X[val_idx])

        no_column = list(model.classes_).index(1)

        oof_predictions[val_idx] = predictions
        oof_probabilities[val_idx] = probabilities[:, no_column]
        fold_numbers[val_idx] = fold

        print(
            f"Fold {fold}: "
            f"train={len(train_idx)}, "
            f"validation={len(val_idx)}, "
            f"NO in validation={int(y[val_idx].sum())}"
        )

    if np.any(oof_predictions == -1):
        raise ValueError("Some samples did not receive OOF predictions.")

    if not np.isfinite(oof_probabilities).all():
        raise ValueError("Non-finite probabilities found.")

    # Existing ExtraTrees predicts NO if its multiclass prediction is "no".
    full_labels = full.loc[sample_ids, "predicted_label"].to_numpy()
    full_binary_predictions = (full_labels == "no").astype(np.int64)

    print_metrics(
        "EXISTING EXTRATREES: NO VS REST",
        y,
        full_binary_predictions,
    )

    print_metrics(
        "NEW LOGISTIC REGRESSION: NO VS REST",
        y,
        oof_predictions,
    )

    results = pd.DataFrame({
        "sample_id": sample_ids,
        "video_file": video_files,
        "participant": participants,
        "true_label": labels,
        "true_is_no": y,
        "fold": fold_numbers,
        "full_model_prediction": full_labels,
        "specialist_prediction": oof_predictions,
        "specialist_no_probability": oof_probabilities,
    })

    output_path = OUTPUT_DIR / "no_vs_rest_oof_predictions.csv"
    results.to_csv(output_path, index=False)

    print("\nSaved predictions:", output_path)
    print("Rows:", len(results))

    print("\nNO-VS-REST EXPERIMENT COMPLETE.")
    print("Official validation used: False")
    print("Official test used: False")


if __name__ == "__main__":
    main()
