
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "dataset" / "train.npz"
OUTPUT_DIR = ROOT / "outputs" / "wrist_relative_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5


# --------------------------------------------------
# 1. Load Citizen TRAINING data only
# --------------------------------------------------

data = np.load(DATA_PATH, allow_pickle=True)

X = data["X"].astype(np.float32)
y = data["y"].astype(int)
groups = data["participants"]

n_samples, seq_len, feature_dim = X.shape

print("TRAINING DATA")
print("Samples:", n_samples)
print("Sequence shape:", X.shape)
print("Participants:", len(np.unique(groups)))
print("Classes:", len(np.unique(y)))


# --------------------------------------------------
# 2. Recover landmark layout
# --------------------------------------------------

landmarks = X.reshape(n_samples, seq_len, 48, 3)

# Left hand: points 0-20
# Right hand: points 21-41
left_hand = landmarks[:, :, 0:21, :].copy()
right_hand = landmarks[:, :, 21:42, :].copy()

# Each hand's wrist is landmark 0.
left_wrist = left_hand[:, :, 0:1, :]
right_wrist = right_hand[:, :, 0:1, :]

# A landmark is present if its coordinates are nonzero.
left_valid = np.any(np.abs(left_hand) > 1e-8, axis=3)
right_valid = np.any(np.abs(right_hand) > 1e-8, axis=3)

left_wrist_valid = left_valid[:, :, 0:1]
right_wrist_valid = right_valid[:, :, 0:1]

# Calculate hand landmarks relative to their own wrist.
left_relative = left_hand - left_wrist
right_relative = right_hand - right_wrist

# Keep a relative landmark only if both it and its wrist exist.
left_pair_valid = left_valid & left_wrist_valid
right_pair_valid = right_valid & right_wrist_valid

left_relative[~left_pair_valid] = 0.0
right_relative[~right_pair_valid] = 0.0

# Exclude the wrist itself: it is always zero after subtraction.
left_relative = left_relative[:, :, 1:, :]
right_relative = right_relative[:, :, 1:, :]

relative_features = np.concatenate(
    [
        left_relative.reshape(n_samples, -1),
        right_relative.reshape(n_samples, -1),
    ],
    axis=1,
)

position_features = X.reshape(n_samples, -1)

combined_features = np.concatenate(
    [position_features, relative_features],
    axis=1,
)

print("\nFEATURE SHAPES")
print("Position only:", position_features.shape)
print("Wrist-relative:", relative_features.shape)
print("Position + wrist-relative:", combined_features.shape)

assert np.isfinite(position_features).all()
assert np.isfinite(relative_features).all()
assert np.isfinite(combined_features).all()


# --------------------------------------------------
# 3. Same participant-grouped folds
# --------------------------------------------------

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

folds = list(
    splitter.split(position_features, y, groups)
)


# --------------------------------------------------
# 4. Same ExtraTrees model for both experiments
# --------------------------------------------------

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


experiments = {
    "Position only": position_features,
    "Position + wrist-relative": combined_features,
}

results = []

for experiment_name, features in experiments.items():

    print(f"\nRUNNING: {experiment_name}")

    fold_accuracies = []
    fold_macro_f1 = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds, start=1
    ):

        model = create_model()

        model.fit(features[train_idx], y[train_idx])

        predictions = model.predict(features[val_idx])

        accuracy = accuracy_score(y[val_idx], predictions)

        macro_f1 = f1_score(
            y[val_idx],
            predictions,
            average="macro",
            zero_division=0,
        )

        fold_accuracies.append(accuracy)
        fold_macro_f1.append(macro_f1)

        print(
            f"Fold {fold_number}: "
            f"Accuracy={accuracy:.4f} | "
            f"Macro F1={macro_f1:.4f}"
        )

    results.append({
        "experiment": experiment_name,
        "features": features.shape[1],
        "mean_accuracy": np.mean(fold_accuracies),
        "std_accuracy": np.std(fold_accuracies),
        "mean_macro_f1": np.mean(fold_macro_f1),
        "std_macro_f1": np.std(fold_macro_f1),
    })


# --------------------------------------------------
# 5. Save comparison separately
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nFINAL COMPARISON")
print("=" * 75)
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "wrist_relative_results.csv",
    index=False,
)

print("\nSaved:")
print(OUTPUT_DIR / "wrist_relative_results.csv")

print("\nTraining data only.")
print("Participant-grouped cross-validation.")
print("Official validation and test data were not loaded.")
print("No existing model or application files were modified.")
