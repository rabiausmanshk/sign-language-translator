
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/dataset/train.npz"
OUTPUT_PATH = (
    ROOT
    / "outputs/advanced_model_experiment"
    / "extra_trees_oof_probabilities.csv"
)

N_SPLITS = 5
RANDOM_STATE = 42


def main():
    data = np.load(DATA_PATH, allow_pickle=False)

    X = data["X"].astype(np.float32).reshape(len(data["X"]), -1)
    y = data["y"].astype(np.int64)
    participants = data["participants"]

    class_names = data["class_names"].tolist()
    labels = data["labels"]
    sample_ids = data["sample_ids"]
    video_files = data["video_files"]

    if not (
        len(X) == len(y)
        == len(participants)
        == len(labels)
        == len(sample_ids)
        == len(video_files)
    ):
        raise ValueError("Dataset arrays have inconsistent lengths.")

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(cv.split(X, y, groups=participants))

    # Store one out-of-fold probability vector per sample.
    oof_probabilities = np.full(
        (len(X), len(class_names)),
        np.nan,
        dtype=np.float64,
    )

    fold_numbers = np.zeros(len(X), dtype=int)

    for fold_number, (train_idx, val_idx) in enumerate(
        folds, start=1
    ):
        train_groups = set(participants[train_idx])
        val_groups = set(participants[val_idx])

        if train_groups & val_groups:
            raise RuntimeError(
                f"Participant leakage in fold {fold_number}"
            )

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        )

        model.fit(X[train_idx], y[train_idx])

        probabilities = model.predict_proba(X[val_idx])

        classifier = model.named_steps["extratreesclassifier"]

        # Ensure probability columns correspond to class indices.
        if not np.array_equal(
            classifier.classes_,
            np.arange(len(class_names)),
        ):
            raise RuntimeError(
                f"Unexpected class order in fold {fold_number}"
            )

        oof_probabilities[val_idx] = probabilities
        fold_numbers[val_idx] = fold_number

        predictions = classifier.classes_[
            np.argmax(probabilities, axis=1)
        ]

        print(
            f"Fold {fold_number}: "
            f"{len(train_idx)} training, "
            f"{len(val_idx)} validation samples | "
            f"accuracy={accuracy_score(y[val_idx], predictions):.4f}"
        )

    if not np.isfinite(oof_probabilities).all():
        raise RuntimeError("Some OOF probabilities are missing.")

    # Build the output table.
    results = pd.DataFrame({
        "sample_id": sample_ids,
        "participant": participants,
        "video_file": video_files,
        "true_label": labels,
        "true_class_id": y,
        "fold": fold_numbers,
        "predicted_label": [
            class_names[i]
            for i in np.argmax(oof_probabilities, axis=1)
        ],
    })

    # Add one probability column for each of the 20 signs.
    for class_id, class_name in enumerate(class_names):
        results[f"prob_{class_name}"] = (
            oof_probabilities[:, class_id]
        )

    predictions = np.argmax(oof_probabilities, axis=1)

    print("\nOUT-OF-FOLD RESULTS")
    print(
        "Accuracy:",
        round(accuracy_score(y, predictions), 4),
    )
    print(
        "Macro F1:",
        round(
            f1_score(
                y,
                predictions,
                average="macro",
                zero_division=0,
            ),
            4,
        ),
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nSaved:", OUTPUT_PATH)
    print("Rows:", len(results))
    print("Probability columns:", len(class_names))


if __name__ == "__main__":
    main()
