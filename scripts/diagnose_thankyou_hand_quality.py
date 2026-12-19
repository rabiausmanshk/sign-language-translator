
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS_DIR = ROOT / "data" / "my_recordings" / "thankyou"

files = sorted(RECORDINGS_DIR.glob("*.npy"))

print(f"\nChecking {len(files)} THANKYOU recordings\n")

for path in files:
    X = np.load(path).astype(np.float32)

    # Feature layout: left hand (63), right hand (63), pose (18)
    left_hand = X[:, 0:63].reshape(-1, 21, 3)
    right_hand = X[:, 63:126].reshape(-1, 21, 3)

    left_visible = np.any(np.abs(left_hand) > 1e-8, axis=2)
    right_visible = np.any(np.abs(right_hand) > 1e-8, axis=2)

    left_frames = np.any(left_visible, axis=1)
    right_frames = np.any(right_visible, axis=1)

    total = len(X)
    right_count = int(right_frames.sum())
    left_count = int(left_frames.sum())

    right_pct = right_count / total * 100 if total else 0
    left_pct = left_count / total * 100 if total else 0

    print(f"File: {path.name}")
    print(f"Frames: {total}")
    print(f"Right hand detected: {right_count}/{total} ({right_pct:.1f}%)")
    print(f"Left hand detected:  {left_count}/{total} ({left_pct:.1f}%)")
    print("-" * 45)
