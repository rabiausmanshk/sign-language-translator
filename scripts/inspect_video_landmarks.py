
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from vision.features import frame_from_holistic, preprocess


video_path = Path(os.environ["TEST_VIDEO"])

if not video_path.exists():
    raise FileNotFoundError(f"Video not found: {video_path}")

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

total_frames = 0
left_detected = 0
right_detected = 0
pose_detected = 0
any_hand_detected = 0
features = []

with mp.solutions.holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while True:
        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        total_frames += 1

        has_left = results.left_hand_landmarks is not None
        has_right = results.right_hand_landmarks is not None

        if has_left:
            left_detected += 1

        if has_right:
            right_detected += 1

        if has_left or has_right:
            any_hand_detected += 1

        if results.pose_landmarks:
            pose_detected += 1

        features.append(frame_from_holistic(results))

cap.release()

print("\n========== VIDEO INFORMATION ==========")
print("Video:", video_path.name)
print("Full path:", video_path)

print("\n========== LANDMARK DETECTION RESULTS ==========")
print("Total frames:", total_frames)
print("Left hand detected:", left_detected)
print("Right hand detected:", right_detected)
print("Any hand detected:", any_hand_detected)
print("Pose detected:", pose_detected)

if total_frames > 0:
    print("\n========== DETECTION FRACTIONS ==========")
    print("Left hand fraction:", round(left_detected / total_frames, 3))
    print("Right hand fraction:", round(right_detected / total_frames, 3))
    print("Any hand fraction:", round(any_hand_detected / total_frames, 3))
    print("Pose fraction:", round(pose_detected / total_frames, 3))

    raw = np.asarray(features, dtype=np.float32)
    processed = preprocess(raw)

    print("\n========== FEATURE RESULTS ==========")
    print("Raw shape:", raw.shape)
    print("Processed shape:", processed.shape)
    print("All values finite:", np.isfinite(processed).all())
    print("Non-zero values:", np.count_nonzero(processed))
    print("Feature minimum:", processed.min())
    print("Feature maximum:", processed.max())
else:
    print("\nERROR: No frames were processed.")
