from pathlib import Path
import argparse

import cv2
import numpy as np
import mediapipe as mp


ROOT = Path(__file__).resolve().parents[1]

HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)

# Six pose landmarks:
# 0 = left shoulder, 1 = right shoulder
# 2 = left elbow,    3 = right elbow
# 4 = left wrist,    5 = right wrist
POSE_CONNECTIONS = [
    (0, 1),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
]

WIDTH = 900
HEIGHT = 700


def point_xy(point):
    x, y, z = point

    if not np.isfinite(x) or not np.isfinite(y):
        return None

    # Missing landmarks are represented by all-zero coordinates.
    if np.allclose(point, 0):
        return None

    # Features are shoulder-centred and shoulder-width-scaled,
    # not ordinary image coordinates in the range [0, 1].
    scale = min((WIDTH - 100) / 3.0, (HEIGHT - 100) / 3.5)

    px = int(round(WIDTH / 2 + x * scale))
    py = int(round(HEIGHT / 2 + (y - 0.25) * scale))

    return px, py


def draw_hand(canvas, hand, color):
    points = [point_xy(p) for p in hand]

    # Draw connections between finger landmarks.
    for a, b in HAND_CONNECTIONS:
        if points[a] is not None and points[b] is not None:
            cv2.line(
                canvas, points[a], points[b],
                color, 2, cv2.LINE_AA
            )

    # Draw individual landmarks.
    for p in points:
        if p is not None:
            cv2.circle(canvas, p, 4, color, -1, cv2.LINE_AA)


def draw_pose(canvas, pose):
    points = [point_xy(p) for p in pose]

    for a, b in POSE_CONNECTIONS:
        if points[a] is not None and points[b] is not None:
            cv2.line(
                canvas, points[a], points[b],
                (255, 255, 255), 3, cv2.LINE_AA
            )

    for p in points:
        if p is not None:
            cv2.circle(canvas, p, 6, (255, 255, 255), -1)


def visualize(input_path, output_path):
    data = np.load(input_path).astype(np.float32)

    if data.ndim != 2 or data.shape[1] != 144:
        raise ValueError(
            f"Expected shape (frames, 144), got {data.shape}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path), fourcc, 8, (WIDTH, HEIGHT)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output MP4.")

    for frame_index, frame in enumerate(data):
        canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        # Landmark layout: 21 left hand, 21 right hand, 6 pose.
        landmarks = frame.reshape(48, 3)

        left_hand = landmarks[0:21]
        right_hand = landmarks[21:42]
        pose = landmarks[42:48]

        draw_hand(canvas, left_hand, (255, 120, 0))
        draw_hand(canvas, right_hand, (0, 220, 0))
        draw_pose(canvas, pose)

        cv2.putText(
            canvas,
            f"Frame: {frame_index + 1}/{len(data)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255, 255, 255), 2
        )

        cv2.putText(
            canvas,
            "Left hand: BLUE | Right hand: GREEN | Pose: WHITE",
            (20, HEIGHT - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 1
        )

        writer.write(canvas)

    writer.release()

    print("Visualization saved:", output_path)
    print("Frames:", len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/my_recordings/thankyou/rabia_1796119135.npy"
    )
    parser.add_argument(
        "--output",
        default="outputs/diagnostics/rabia_thankyou_9135.mp4"
    )

    args = parser.parse_args()

    input_path = ROOT / args.input
    output_path = ROOT / args.output

    visualize(input_path, output_path)
