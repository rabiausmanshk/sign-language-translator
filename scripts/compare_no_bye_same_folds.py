
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/processed/dataset/train.npz")
FULL_PREDICTIONS_PATH = Path(
    "outputs/advanced_model_experiment/extra_trees_oof_predictions.csv"
)
OUTPUT_DIR = Path("outputs/no_bye_experiment")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load training data
data = np.load(DATA_PATH, allow_pickle=False)

X_all = data["X"].reshape(len(data["X"]), -1)
y_all = data["y"]
labels = data["labels"]
participants = data["participants"]
sample_ids = data["sample_ids"]

# Load full model's out-of-fold predictions
full = pd.read_csv(FULL_PREDICTIONS_PATH)

# Select NO and BYE samples
mask = np.isin(labels, ["no", "bye"])
selected_indices = np.flatnonzero(mask)

X = X_all[mask]
y = labels[mask]
groups = participants[mask]
selected_ids = sample_ids[mask]

# Recreate the exact 5-fold grouped split used by ExtraTrees
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

binary_oof = np.empty(len(y), dtype=object)
fold_numbers = np.zeros(len(y), dtype=int)

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_all, y_all, groups=participants),
    start=1,
):
    # Keep only NO/BYE samples inside each fold
    binary_train = np.isin(selected_indices, train_idx)
    binary_val = np.isin(selected_indices, val_idx)

    if not binary_val.any():
        continue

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

    model.fit(X[binary_train], y[binary_train])
    binary_oof[binary_val] = model.predict(X[binary_val])
    fold_numbers[binary_val] = fold

    print(
        f"Fold {fold}: "
        f"{len(y[binary_train])} binary training samples, "
        f"{binary_val.sum()} binary validation samples"
    )

# Build specialist prediction table
specialist = pd.DataFrame({
    "sample_id": selected_ids,
    "participant": groups,
    "true_label": y,
    "specialist_prediction": binary_oof,
    "fold": fold_numbers,
})

# Match full model by exact sample ID
comparison = specialist.merge(
    full[["sample_id", "predicted_label"]],
    on="sample_id",
    how="left",
    validate="one_to_one",
)

if comparison["predicted_label"].isna().any():
    raise ValueError("Some samples did not match the full model CSV.")

if not (comparison["true_label"] == comparison["true_label"]).all():
    raise ValueError("Invalid true labels found.")

# Specialist standalone results
print("\nSPECIALIST STANDALONE")
print("Accuracy:", round(
    accuracy_score(
        comparison["true_label"],
        comparison["specialist_prediction"],
    ), 4
))
print("Macro F1:", round(
    f1_score(
        comparison["true_label"],
        comparison["specialist_prediction"],
        labels=["no", "bye"],
        average="macro",
        zero_division=0,
    ), 4
))

# Apply specialist only when full model predicts NO or BYE
comparison["combined_prediction"] = comparison["predicted_label"]

routed = comparison["predicted_label"].isin(["no", "bye"])

comparison.loc[routed, "combined_prediction"] = comparison.loc[
    routed, "specialist_prediction"
]

print("\nFULL MODEL ON NO/BYE SAMPLES")
print("Accuracy:", round(
    accuracy_score(
        comparison["true_label"],
        comparison["predicted_label"],
    ), 4
))

print("\nCOMBINED MODEL ON NO/BYE SAMPLES")
print("Accuracy:", round(
    accuracy_score(
        comparison["true_label"],
        comparison["combined_prediction"],
    ), 4
))

print("\nROUTING")
print("Samples routed to specialist:", int(routed.sum()))
print("Samples not routed:", int((~routed).sum()))

print("\nCONFUSION MATRIX: FULL MODEL")
print(confusion_matrix(
    comparison["true_label"],
    comparison["predicted_label"],
    labels=["no", "bye"],
))

print("\nCONFUSION MATRIX: COMBINED MODEL")
print(confusion_matrix(
    comparison["true_label"],
    comparison["combined_prediction"],
    labels=["no", "bye"],
))

comparison.to_csv(
    OUTPUT_DIR / "same_fold_no_bye_comparison.csv",
    index=False,
)

print("\nSaved:", OUTPUT_DIR / "same_fold_no_bye_comparison.csv")
