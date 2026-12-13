
"""Coordinate landmark buffering and sign-model inference."""

import numpy as np

from app.inference import SignPredictor
from app.sequence_buffer import SequenceBuffer
from vision.features import FEAT_DIM


class SignRecognition:
    """Collect landmark frames and produce predictions when ready."""

    def __init__(self, predictor=None, inference_stride=8):
        if inference_stride < 1:
            raise ValueError("inference_stride must be at least 1.")

        self.predictor = predictor or SignPredictor()
        self.buffer = SequenceBuffer()
        self.inference_stride = inference_stride
        self.frames_since_prediction = 0

    def add_frame(self, frame):
        """
        Add one raw (144,) landmark frame.

        Returns None until 32 frames are collected.
        Then returns a prediction every inference_stride frames.
        """
        frame = np.asarray(frame, dtype=np.float32)

        if frame.shape != (FEAT_DIM,):
            raise ValueError(
                f"Expected frame shape ({FEAT_DIM},), received {frame.shape}."
            )

        self.buffer.add(frame)
        self.frames_since_prediction += 1

        if not self.buffer.is_ready:
            return None

        if self.frames_since_prediction < self.inference_stride:
            return None

        sequence = self.buffer.get_sequence()
        prediction = self.predictor.predict(sequence)

        self.frames_since_prediction = 0

        return prediction

    def reset(self):
        """Clear the current landmark sequence and inference counter."""
        self.buffer.reset()
        self.frames_since_prediction = 0
