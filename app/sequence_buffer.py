
"""Maintain a rolling buffer of raw landmark frames for sign inference."""

from collections import deque

import numpy as np

from vision.features import FEAT_DIM, SEQ_LEN


class SequenceBuffer:
    """Store the most recent SEQ_LEN raw landmark frames."""

    def __init__(self):
        self.frames = deque(maxlen=SEQ_LEN)

    def add(self, frame):
        """Add one raw landmark frame shaped (144,)."""
        frame = np.asarray(frame, dtype=np.float32)

        if frame.shape != (FEAT_DIM,):
            raise ValueError(
                f"Expected frame shape ({FEAT_DIM},), received {frame.shape}."
            )

        self.frames.append(frame.copy())

    @property
    def is_ready(self):
        """True when the buffer contains enough frames for inference."""
        return len(self.frames) == SEQ_LEN

    @property
    def size(self):
        return len(self.frames)

    def get_sequence(self):
        """Return a copy of the buffered sequence shaped (32, 144)."""
        if not self.is_ready:
            raise RuntimeError(
                f"Need {SEQ_LEN} frames; currently have {self.size}."
            )

        return np.stack(self.frames).astype(np.float32)

    def reset(self):
        """Remove all buffered frames."""
        self.frames.clear()
