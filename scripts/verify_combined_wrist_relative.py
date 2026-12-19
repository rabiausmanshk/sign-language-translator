
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "outputs" / "combined_wrist_relative_experiment" / "candidate_model.joblib"
VAL_PATH = ROOT / "data" / "processed" / "dataset" / "val.npz"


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

    relative = np.concatenate([
        left_relative.reshape(n_samples, -1),
        right_relative.reshape(n_samples, -1),
    ], axis=1)

    position = X.reshape(n_samples, -1)

    return np.concatenate([position, relative], axis=1)


print("Loading candidate model...")
model = joblib.load(MODEL_PATH)

print("Loading Citizen validation data...")
val = np.load(VAL_PATH, allow_pickle=True)

X_val = val["X"].astype(np.float32)
y_val = val["y"].astype(int)
class_names = val["class_names"].tolist()

print("Validation samples:", len(y_val))
print("Classes:", len(class_names))

X_features = make_features(X_val)

print("Feature shape:", X_features.shape)
print("Model expected features:", model.n_features_in_)

assert X_features.shape[1] == model.n_features_in_, \
    "Feature count does not match candidate model."

predictions = model.predict(X_features)

accuracy = accuracy_score(y_val, predictions)
macro_f1 = f1_score(
    y_val, predictions, average="macro", zero_division=0
)

print("\n--- CANDIDATE MODEL VERIFICATION ---")
print("Correct:", int(np.sum(predictions == y_val)), "/", len(y_val))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))

print("\nVerification complete.")
