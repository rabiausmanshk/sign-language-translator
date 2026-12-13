import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = Path("data/processed/dataset/train.npz")
OUTPUT_DIR = Path("outputs/temporal_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load training data only.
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

# Reshape into (samples, frames, landmarks, coordinates).
landmarks = X.reshape(n_samples, seq_len, 48, 3)

# Build frame-to-frame movement features.
# A movement is retained only when that landmark exists
# in both consecutive frames.
valid = np.any(np.abs(landmarks) > 1e-8, axis=3)

deltas = landmarks[:, 1:] - landmarks[:, :-1]

valid_pairs = valid[:, 1:] & valid[:, :-1]

deltas[~valid_pairs] = 0.0

# First frame has no preceding frame.
velocity = np.zeros_like(landmarks)
velocity[:, 1:] = deltas

velocity_features = velocity.reshape(n_samples, -1)

# Experiment A: existing position features.
X_position = X.reshape(n_samples, -1)

# Experiment B: position + temporal movement features.
X_temporal = np.concatenate(
    [X_position, velocity_features],
    axis=1
)

print("\nFEATURE SHAPES")
print("Position:", X_position.shape)
print("Position + movement:", X_temporal.shape)

# Recreate the same participant-grouped folds.
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(splitter.split(X_position, y, groups))

# Same model configuration for both experiments.
def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])


experiments = {
    "Position only": X_position,
    "Position + movement": X_temporal,
}

results = []

for experiment_name, features in experiments.items():

    print(f"\nRUNNING: {experiment_name}")
    fold_accuracies = []
    fold_macro_f1 = []
    fold_weighted_f1 = []

    for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):

        model = create_model()

        model.fit(
            features[train_idx],
            y[train_idx]
        )

        predictions = model.predict(features[val_idx])

        accuracy = accuracy_score(y[val_idx], predictions)
        macro_f1 = f1_score(
            y[val_idx],
            predictions,
            average="macro",
            zero_division=0
        )
        weighted_f1 = f1_score(
            y[val_idx],
            predictions,
            average="weighted",
            zero_division=0
        )

        fold_accuracies.append(accuracy)
        fold_macro_f1.append(macro_f1)
        fold_weighted_f1.append(weighted_f1)

        print(
            f"  Fold {fold_number}: "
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
        "mean_weighted_f1": np.mean(fold_weighted_f1),
    })


results_df = pd.DataFrame(results)

print("\nFINAL COMPARISON")
print("=" * 80)
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "position_vs_temporal_results.csv",
    index=False
)

print("\nSaved results:")
print(OUTPUT_DIR / "position_vs_temporal_results.csv")
print("\nTraining data only. Official validation and test were not loaded.")
print("No existing model or application files were modified.")
