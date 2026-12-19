import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np

from common.config import LABELS
from vision.features import preprocess

MODEL_PATH = ROOT / "outputs" / "combined_wrist_relative_experiment" / "candidate_model.joblib"
RECORDINGS_DIR = ROOT / "data" / "my_recordings" / "thankyou"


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

files = sorted(RECORDINGS_DIR.rglob("*.npy"))

if not files:
    raise FileNotFoundError("No HELLO recordings found.")

print(f"\nTesting {len(files)} THANKYOU recordings\n")

correct = 0

for path in files:
    raw = np.load(path).astype(np.float32)

    processed = preprocess(raw)
    features = make_features(processed[np.newaxis, ...])

    probabilities = model.predict_proba(features)[0]
    top_indices = np.argsort(probabilities)[::-1][:3]

    predicted_id = int(model.classes_[top_indices[0]])
    predicted_sign = LABELS[predicted_id]
    confidence = float(probabilities[top_indices[0]])

    if predicted_sign == "thankyou":
        correct += 1

    top3 = [
        (LABELS[int(model.classes_[i])], round(float(probabilities[i]) * 100, 2))
        for i in top_indices
    ]

    print(f"File: {path.name}")
    print(f"Prediction: {predicted_sign}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Top 3: {top3}")
    print("-" * 45)

print(f"\nCorrect THANKYOU predictions: {correct}/{len(files)}")
print("Note: These are personal recordings, not independent test data.")
