"""Cut the live landmark stream into whole signs and classify each sign once.

Why: the model was trained on WHOLE sign clips (hands come up, sign, hands go
down) squeezed to 32 frames. The old version classified the last 32 camera
frames (about 1 second) every 8 frames, so the model saw half-signs and
in-between movement, and it produced a guess every quarter second even when
nobody was signing.

How it works now:
    idle      -> a hand appears: start a sign (keep a few frames from before)
    recording -> hands gone for END_AFTER_MISSING frames: the sign is over,
                 classify it ONCE and return the prediction
    too long  -> hands stayed in view for more than MAX_SIGN_FRAMES: this is
                 not one sign (e.g. hands resting in view); drop it silently
                 and wait until the hands leave the picture

The user must lower their hands briefly between signs.
"""

from collections import deque

import numpy as np

from app.inference_wrist_relative import SignPredictor
from vision.features import FEAT_DIM

HAND_COLUMNS = slice(0, 126)   # left hand (63) + right hand (63); NaN = not seen

FRAMES_BEFORE = 8        # frames kept from just before the hand appears
END_AFTER_MISSING = 8    # this many frames with no hand = sign finished (~0.3 s)
MIN_HAND_FRAMES = 5      # fewer hand frames than this = a flicker, not a sign
MAX_SIGN_FRAMES = 120    # longer than this (~4 s) = not a single sign


class SignRecognition:
    """Collect landmark frames and return one prediction per finished sign."""

    def __init__(self, predictor=None, inference_stride=None):
        # inference_stride is ignored; kept so old calls still work.
        self.predictor = predictor or SignPredictor()
        self.before = deque(maxlen=FRAMES_BEFORE)
        self.reset()

    def add_frame(self, frame):
        """
        Add one raw (144,) landmark frame.

        Returns None while a sign is going on or nobody is signing.
        Returns a prediction once, right after a sign has finished.
        """
        frame = np.asarray(frame, dtype=np.float32)

        if frame.shape != (FEAT_DIM,):
            raise ValueError(
                f"Expected frame shape ({FEAT_DIM},), received {frame.shape}."
            )

        has_hand = not np.isnan(frame[HAND_COLUMNS]).all()

        # Hands stayed up too long: wait until they leave the picture.
        if self.waiting_for_hands_down:
            if not has_hand:
                self.missing += 1
                if self.missing >= END_AFTER_MISSING:
                    self.waiting_for_hands_down = False
                    self.missing = 0
            else:
                self.missing = 0
            self.before.append(frame)
            return None

        # Idle: start recording when a hand appears.
        if self.sign is None:
            if has_hand:
                self.sign = list(self.before) + [frame]
                self.hand_frames = 1
                self.missing = 0
            self.before.append(frame)
            return None

        # Recording a sign.
        self.sign.append(frame)
        self.before.append(frame)

        if has_hand:
            self.hand_frames += 1
            self.missing = 0
        else:
            self.missing += 1

        if len(self.sign) > MAX_SIGN_FRAMES:
            self.sign = None
            self.waiting_for_hands_down = has_hand
            self.missing = 0
            return None

        if self.missing < END_AFTER_MISSING:
            return None

        # The sign is over.
        sign, hand_frames = self.sign, self.hand_frames
        self.sign = None
        self.missing = 0

        if hand_frames < MIN_HAND_FRAMES:
            return None

        return self.predictor.predict(np.stack(sign))

    @property
    def is_recording(self):
        return self.sign is not None

    def reset(self):
        """Forget the current sign (the frames from before are kept)."""
        self.sign = None
        self.hand_frames = 0
        self.missing = 0
        self.waiting_for_hands_down = False
