
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import log_loss, accuracy_score


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "outputs/combined_wrist_relative_experiment/candidate_model.joblib"
VAL_PATH = ROOT / "data/processed/dataset/val.npz"
OUTPUT_DIR = ROOT / "outputs/calibration_experiment"

RANDOM_STATE = 42
N_BINS = 5


def make_features(X):
    n_samples, seq_len, _ = X.shape
    landmarks = X.reshape(n_samples, seq_len, 48, 3)

    left = landmarks[:, :, 0:21, :].copy()
    right = landmarks[:, :, 21:42, :].copy()

    left_valid = np.any(np.abs(left) > 1e-8, axis=3)
    right_valid = np.any(np.abs(right) > 1e-8, axis=3)

    left_wrist = left[:, :, 0:1, :]
    right_wrist = right[:, :, 0:1, :]

    left_relative = left - left_wrist
    right_relative = right - right_wrist

    left_relative[~(left_valid & left_valid[:, :, 0:1])] = 0
    right_relative[~(right_valid & right_valid[:, :, 0:1])] = 0

    relative = np.concatenate([
        left_relative[:, :, 1:, :].reshape(n_samples, -1),
        right_relative[:, :, 1:, :].reshape(n_samples, -1),
    ], axis=1)

    return np.concatenate([
        X.reshape(n_samples, -1),
        relative,
    ], axis=1)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PROBABILITY CALIBRATION DIAGNOSTIC")
    print("=" * 65)

    model = joblib.load(MODEL_PATH)

    with np.load(VAL_PATH, allow_pickle=True) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(int)
        class_names = data["class_names"].astype(str)

    X_features = make_features(X)

    # Use the saved pipeline, including its original fitted imputer.
    probabilities = model.predict_proba(X_features)
    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    correct = predictions == y

    accuracy = accuracy_score(y, predictions)

    # Multiclass Brier score: mean sum of squared class errors.
    one_hot = np.eye(len(class_names))[y]
    brier = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))

    loss = log_loss(
        y,
        probabilities,
        labels=np.arange(len(class_names)),
    )

    # Equal-width confidence bins.
    edges = np.linspace(0, 1, N_BINS + 1)
    bin_ids = np.minimum(
        np.digitize(confidence, edges[1:-1]),
        N_BINS - 1,
    )

    rows = []
    ece = 0.0

    for i in range(N_BINS):
        mask = bin_ids == i
        count = int(mask.sum())

        if count == 0:
            rows.append({
                "confidence_range": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
                "samples": 0,
                "mean_confidence": np.nan,
                "actual_accuracy": np.nan,
                "calibration_gap": np.nan,
            })
            continue

        mean_conf = float(confidence[mask].mean())
        actual_acc = float(correct[mask].mean())
        gap = abs(mean_conf - actual_acc)

        ece += (count / len(y)) * gap

        rows.append({
            "confidence_range": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
            "samples": count,
            "mean_confidence": mean_conf,
            "actual_accuracy": actual_acc,
            "calibration_gap": gap,
        })

    calibration_df = pd.DataFrame(rows)
    calibration_df.to_csv(
        OUTPUT_DIR / "calibration_bins.csv",
        index=False,
    )

    prediction_df = pd.DataFrame({
        "expected": class_names[y],
        "predicted": class_names[predictions],
        "correct": correct,
        "top_confidence": confidence,
        "expected_class_probability": probabilities[
            np.arange(len(y)), y
        ],
    })

    prediction_df.to_csv(
        OUTPUT_DIR / "calibration_predictions.csv",
        index=False,
    )

    print("\nOVERALL RESULTS")
    print("-" * 65)
    print(f"Samples:              {len(y)}")
    print(f"Accuracy:             {accuracy:.4f}")
    print(f"Mean top confidence:  {confidence.mean():.4f}")
    print(f"ECE (5 bins):         {ece:.4f}")
    print(f"Multiclass Brier:     {brier:.4f}")
    print(f"Log loss:             {loss:.4f}")

    print("\nCONFIDENCE VS ACTUAL ACCURACY")
    print("-" * 65)
    print(calibration_df.to_string(index=False))

    print("\nSaved to:", OUTPUT_DIR)
    print("Saved candidate model was not modified.")
    print("Official test data was not loaded.")


if __name__ == "__main__":
    main()
