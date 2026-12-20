
"""Load the trained sign classifier and predict from landmark sequences."""

import json
import time
from pathlib import Path

import joblib
import numpy as np

from common.vocabulary import LABELS
from common.contracts import make_prediction
from vision.features import preprocess, FEAT_DIM, SEQ_LEN


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "outputs" / "baseline_experiment" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "outputs" / "baseline_experiment" / "model_metadata.json"


class SignPredictor:
    """Convert a sequence of raw landmark frames into a sign prediction."""

    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        if not METADATA_PATH.is_file():
            raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")

        with METADATA_PATH.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        if metadata.get("class_names") != LABELS:
            raise ValueError(
                "Model metadata class order does not match common.vocabulary.LABELS."
            )

        self.model = joblib.load(MODEL_PATH)

        if not hasattr(self.model, "predict_proba"):
            raise TypeError("The loaded model does not support predict_proba().")

        if self.model.n_features_in_ != SEQ_LEN * FEAT_DIM:
            raise ValueError(
                f"Expected {SEQ_LEN * FEAT_DIM} model features, "
                f"but found {self.model.n_features_in_}."
            )

        model_classes = self.model.classes_.tolist()
        expected_classes = list(range(len(LABELS)))

        if model_classes != expected_classes:
            raise ValueError(
                f"Unexpected model classes: {model_classes}"
            )

    def predict(self, raw_sequence):
        """
        Predict from raw landmark frames shaped (T, 144).

        Returns the shared prediction contract:
        sign, confidence, top3, timestamp.
        """
        sequence = np.asarray(raw_sequence, dtype=np.float32)

        if sequence.ndim != 2 or sequence.shape[1] != FEAT_DIM:
            raise ValueError(
                f"Expected raw sequence shape (T, {FEAT_DIM}), "
                f"received {sequence.shape}."
            )

        if len(sequence) == 0:
            raise ValueError("Cannot predict from an empty sequence.")

        processed = preprocess(sequence)

        if processed.shape != (SEQ_LEN, FEAT_DIM):
            raise ValueError(
                f"Preprocessing returned unexpected shape: {processed.shape}"
            )

        model_input = processed.reshape(1, -1)
        probabilities = self.model.predict_proba(model_input)[0]

        if not np.isfinite(probabilities).all():
            raise ValueError("Model returned non-finite probabilities.")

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
