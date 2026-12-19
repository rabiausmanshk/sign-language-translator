
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "dataset" / "train.npz"
VAL_PATH = ROOT / "data" / "processed" / "dataset" / "val.npz"

OUTPUT_DIR = ROOT / "outputs" / "wrist_relative_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def make_features(X):
    n_samples, seq_len, _ = X.shape

    landmarks = X.reshape(n_samples, seq_len, 48, 3)

    left_hand = landmarks[:, :, 0:21, :].copy()
    right_hand = landmarks[:, :, 21:42, :].copy()

    left_wrist = left_hand[:, :, 0:1, :]
    right_wrist = right_hand[:, :, 0:1, :]

    left_valid = np.any(np.abs(left_hand) > 1e-8, axis=3)
    right_valid = np.any(np.abs(right_hand) > 1e-8, axis=3)

    left_wrist_valid = left_valid[:, :, 0:1]
    right_wrist_valid = right_valid[:, :, 0:1]

    left_relative = left_hand - left_wrist
    right_relative = right_hand - right_wrist

    left_relative[~(left_valid & left_wrist_valid)] = 0.0
    right_relative[~(right_valid & right_wrist_valid)] = 0.0

    left_relative = left_relative[:, :, 1:, :]
    right_relative = right_relative[:, :, 1:, :]

    relative = np.concatenate(
        [
            left_relative.reshape(n_samples, -1),
            right_relative.reshape(n_samples, -1),
        ],
        axis=1,
    )

    position = X.reshape(n_samples, -1)

    combined = np.concatenate([position, relative], axis=1)

    return position, combined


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


# Load separate splits.
train = np.load(TRAIN_PATH, allow_pickle=True)
val = np.load(VAL_PATH, allow_pickle=True)

X_train = train["X"].astype(np.float32)
y_train = train["y"].astype(int)

X_val = val["X"].astype(np.float32)
y_val = val["y"].astype(int)

class_names = train["class_names"].tolist()

assert train["class_names"].tolist() == val["class_names"].tolist()

print("TRAINING:", X_train.shape)
print("VALIDATION:", X_val.shape)
print("Classes:", len(class_names))

# Construct features separately using the same transformation.
train_position, train_combined = make_features(X_train)
val_position, val_combined = make_features(X_val)

experiments = {
    "Position only": (train_position, val_position),
    "Position + wrist-relative": (train_combined, val_combined),
}

results = []
predictions_by_model = {}

for name, (Xtr, Xva) in experiments.items():

    print(f"\nTRAINING AND EVALUATING: {name}")

    model = create_model()
    model.fit(Xtr, y_train)

    predictions = model.predict(Xva)
    predictions_by_model[name] = predictions

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val, predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_val, predictions, average="weighted", zero_division=0
    )

    results.append({
        "experiment": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "correct": int(np.sum(predictions == y_val)),
        "total": len(y_val),
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Correct: {np.sum(predictions == y_val)}/{len(y_val)}")

    print("\nPER-CLASS REPORT")
    print(classification_report(
        y_val,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    ))


results_df = pd.DataFrame(results)

print("\nFINAL VALIDATION COMPARISON")
print("=" * 75)
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "wrist_relative_validation_results.csv",
    index=False,
)

# Save predictions for later error analysis.
prediction_df = pd.DataFrame({
    "expected": [class_names[i] for i in y_val],
    "position_only": [
        class_names[i] for i in predictions_by_model["Position only"]
    ],
    "wrist_relative": [
        class_names[i]
        for i in predictions_by_model["Position + wrist-relative"]
    ],
})

prediction_df.to_csv(
    OUTPUT_DIR / "wrist_relative_validation_predictions.csv",
    index=False,
)

print("\nSaved validation results and predictions.")
print("Training split used for fitting.")
print("Validation split used only for evaluation.")
print("Official test split was not loaded.")
print("No application files or existing models were modified.")
