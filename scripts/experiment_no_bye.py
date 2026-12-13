
import json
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
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/processed/dataset/train.npz")
OUTPUT_DIR = Path("outputs/no_bye_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(DATA_PATH, allow_pickle=False)

# Load labels and sample identity information
labels = data["labels"]
participants = data["participants"]
sample_ids = data["sample_ids"]
video_files = data["video_files"]

# Keep only NO and BYE samples
mask = np.isin(labels, ["no", "bye"])

X = data["X"][mask].reshape(mask.sum(), -1)
y = labels[mask]
groups = participants[mask]

# Preserve the exact identity of every selected sample
selected_sample_ids = sample_ids[mask]
selected_video_files = video_files[mask]

print("Samples:", len(y))
print("Class counts:", dict(zip(*np.unique(y, return_counts=True))))
print("Participants:", len(np.unique(groups)))

logo = LeaveOneGroupOut()

oof_predictions = np.empty(len(y), dtype=object)
fold_results = []

for fold, (train_idx, val_idx) in enumerate(
    logo.split(X, y, groups=groups), start=1
):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            C=1,
            class_weight="balanced",
            max_iter=3000,
            random_state=42,
        ),
    )

    model.fit(X[train_idx], y[train_idx])
    predictions = model.predict(X[val_idx])

    oof_predictions[val_idx] = predictions

    fold_results.append({
        "fold": fold,
        "held_out_participant": str(groups[val_idx][0]),
        "samples": len(val_idx),
        "accuracy": accuracy_score(y[val_idx], predictions),
        "macro_f1": f1_score(
            y[val_idx],
            predictions,
            average="macro",
            zero_division=0,
        ),
    })

    print(
        f"Fold {fold:02d}: "
        f"{groups[val_idx][0]} | "
        f"{len(val_idx)} samples"
    )

print("\nPOOLED OUT-OF-FOLD RESULTS")

print("Accuracy:", round(
    accuracy_score(y, oof_predictions), 4
))

print("Macro F1:", round(
    f1_score(y, oof_predictions, average="macro"), 4
))

print("\nCONFUSION MATRIX (rows=true, columns=predicted)")

print(confusion_matrix(
    y,
    oof_predictions,
    labels=["no", "bye"],
))

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y,
    oof_predictions,
    labels=["no", "bye"],
    zero_division=0,
))

# Save predictions with exact sample identifiers
results = pd.DataFrame({
    "sample_id": selected_sample_ids,
    "participant": groups,
    "video_file": selected_video_files,
    "true_label": y,
    "predicted_label": oof_predictions,
})

results.to_csv(
    OUTPUT_DIR / "no_bye_oof_predictions.csv",
    index=False,
)

pd.DataFrame(fold_results).to_csv(
    OUTPUT_DIR / "no_bye_fold_results.csv",
    index=False,
)

print("\nSaved results to:", OUTPUT_DIR)
