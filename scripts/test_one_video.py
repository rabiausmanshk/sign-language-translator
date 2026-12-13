import os
import cv2
import mediapipe as mp
import numpy as np

from vision.features import frame_from_holistic, preprocess

video_path = os.environ["TEST_VIDEO"]

cap = cv2.VideoCapture(video_path)

total_frames = 0
left_detected = 0
right_detected = 0
pose_detected = 0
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

        if results.left_hand_landmarks:
            left_detected += 1

        if results.right_hand_landmarks:
            right_detected += 1

        if results.pose_landmarks:
            pose_detected += 1

        features.append(frame_from_holistic(results))

cap.release()

print("\n--- LANDMARK DETECTION RESULTS ---")
print("Total frames:", total_frames)
print("Left hand detected:", left_detected)
print("Right hand detected:", right_detected)
print("Pose detected:", pose_detected)

if total_frames > 0:
    raw = np.asarray(features, dtype=np.float32)
    processed = preprocess(raw)

    print("\n--- FEATURE RESULTS ---")
    print("Raw shape:", raw.shape)
    print("Processed shape:", processed.shape)
    print("All values finite:", np.isfinite(processed).all())
    print("Non-zero values:", np.count_nonzero(processed))
    print("Feature minimum:", processed.min())
    print("Feature maximum:", processed.max())
else:
    print("ERROR: No frames were processed.")
