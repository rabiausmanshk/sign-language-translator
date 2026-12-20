
"""Candidate sign predictor using position and wrist-relative features."""

import json
import time
from pathlib import Path

import joblib
import numpy as np

from common.vocabulary import LABELS
from common.contracts import make_prediction
from vision.features import preprocess, FEAT_DIM, SEQ_LEN


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "combined_wrist_relative_experiment"
    / "candidate_model.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "combined_wrist_relative_experiment"
    / "metadata.json"
)

# Written by: python -m scripts.calibrate_confidence
CALIBRATION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "combined_wrist_relative_experiment"
    / "calibration.json"
)


def load_temperature():
    """Return (T, eps) from calibration.json, or (None, None) if it is missing."""
    if not CALIBRATION_PATH.is_file():
        return None, None

    with CALIBRATION_PATH.open("r", encoding="utf-8") as file:
        calibration = json.load(file)

    temperature = float(calibration["temperature"])

    if temperature <= 0:
        raise ValueError("Calibration temperature must be positive.")

    return temperature, float(calibration.get("eps", 1e-3))


def apply_temperature(probabilities, temperature, eps):
    """Turn tree vote shares into calibrated confidences (same winner)."""
    logits = np.log(probabilities + eps) / temperature
    logits -= logits.max()
    exp = np.exp(logits)
    return exp / exp.sum()


def make_wrist_relative_features(X):
    """Append wrist-relative hand coordinates to position features."""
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

    return np.concatenate([position, relative], axis=1)


class SignPredictor:
    """Drop-in candidate predictor for SignRecognition."""

    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        if not METADATA_PATH.is_file():
            raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

        with METADATA_PATH.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        if metadata.get("class_names") != LABELS:
            raise ValueError("Candidate model class order does not match LABELS.")

        if metadata.get("features") != 8448:
            raise ValueError("Unexpected candidate feature count in metadata.")

        self.model = joblib.load(MODEL_PATH)

        if not hasattr(self.model, "predict_proba"):
            raise TypeError("Candidate model must support predict_proba().")

        if self.model.n_features_in_ != 8448:
            raise ValueError(
                f"Expected 8448 model features, found {self.model.n_features_in_}."
            )

        expected_classes = list(range(len(LABELS)))

        if self.model.classes_.tolist() != expected_classes:
            raise ValueError("Candidate model class IDs do not match LABELS.")

        # Without calibration.json the app shows the raw vote share, as before.
        self.temperature, self.eps = load_temperature()

    def predict(self, raw_sequence):
        """Predict from raw landmark frames shaped (T, 144)."""
        sequence = np.asarray(raw_sequence, dtype=np.float32)

        if sequence.ndim != 2 or sequence.shape[1] != FEAT_DIM:
            raise ValueError(
                f"Expected sequence shape (T, {FEAT_DIM}), "
                f"received {sequence.shape}."
            )

        if len(sequence) == 0:
            raise ValueError("Cannot predict from an empty sequence.")

        processed = preprocess(sequence)

        if processed.shape != (SEQ_LEN, FEAT_DIM):
            raise ValueError(
                f"Unexpected preprocessing shape: {processed.shape}"
            )

        model_input = make_wrist_relative_features(
            processed.reshape(1, SEQ_LEN, FEAT_DIM)
        )

        probabilities = self.model.predict_proba(model_input)[0]

        if not np.isfinite(probabilities).all():
            raise ValueError("Model returned non-finite probabilities.")

        if self.temperature is not None:
            probabilities = apply_temperature(
                probabilities, self.temperature, self.eps
            )

        top_indices = np.argsort(probabilities)[::-1][:3]

        top3 = [
            (LABELS[int(index)], float(probabilities[index]))
            for index in top_indices
        ]

        best_index = int(top_indices[0])

        return make_prediction(
            sign=LABELS[best_index],
            confidence=float(probabilities[best_index]),
            top3=top3,
            timestamp=time.monotonic(),
        )
