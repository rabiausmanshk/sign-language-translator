import numpy as np
from pathlib import Path

DATA_PATH = Path("data/processed/dataset/train.npz")

data = np.load(DATA_PATH, allow_pickle=True)

X = data["X"].astype(np.float32)
y = data["y"].astype(int)
class_names = data["class_names"].tolist()
participants = data["participants"]

# (samples, 32 frames, 48 landmarks, 3 coordinates)
landmarks = X.reshape(-1, 32, 48, 3)

def movement_metrics(hand):
    """
    hand shape: (32, 21, 3)
    Measures displacement between consecutive frames,
    using only landmarks detected in both frames.
    """
    valid = np.any(np.abs(hand) > 1e-8, axis=2)

    pair_valid = valid[:-1] & valid[1:]

    displacement = np.linalg.norm(
        hand[1:] - hand[:-1], axis=2
    )

    values = displacement[pair_valid]

    # Wrist is landmark 0.
    wrist_valid = pair_valid[:, 0]
    wrist_values = displacement[:-0 or None, 0][wrist_valid]

    return {
        "motion": float(values.mean()) if len(values) else 0.0,
        "wrist": float(wrist_values.mean()) if len(wrist_values) else 0.0,
        "valid_pairs": int(pair_valid.sum()),
    }


records = []

for i in range(len(X)):
    left = movement_metrics(landmarks[i, :, 0:21, :])
    right = movement_metrics(landmarks[i, :, 21:42, :])

    records.append({
        "sign": class_names[y[i]],
        "participant": str(participants[i]),
        "left_motion": left["motion"],
        "right_motion": right["motion"],
        "left_wrist": left["wrist"],
        "right_wrist": right["wrist"],
        "left_pairs": left["valid_pairs"],
        "right_pairs": right["valid_pairs"],
    })


print("\nMOVEMENT SUMMARY BY SIGN")
print("=" * 90)

for sign in ["no", "bye", "yes", "please", "sorry"]:
    rows = [r for r in records if r["sign"] == sign]

    if not rows:
        continue

    print(f"\n{sign.upper()} ({len(rows)} samples)")

    for key in [
        "left_motion", "right_motion",
        "left_wrist", "right_wrist",
    ]:
        values = np.array([r[key] for r in rows])

        print(
            f"  {key:15s} "
            f"mean={values.mean():.5f} "
            f"median={np.median(values):.5f}"
        )


print("\nINDIVIDUAL NO SAMPLES")
print("=" * 90)

for r in records:
    if r["sign"] == "no":
        print(
            f'{r["participant"]:5s} | '
            f'L motion={r["left_motion"]:.5f} | '
            f'R motion={r["right_motion"]:.5f} | '
            f'L wrist={r["left_wrist"]:.5f} | '
            f'R wrist={r["right_wrist"]:.5f} | '
            f'L pairs={r["left_pairs"]:3d} | '
            f'R pairs={r["right_pairs"]:3d}'
        )

print("\nAnalysis completed. Training data only; no model was trained.")
