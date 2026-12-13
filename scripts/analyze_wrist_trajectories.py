import numpy as np
import pandas as pd
from pathlib import Path

data = np.load("data/processed/dataset/train.npz", allow_pickle=True)

X = data["X"].astype(np.float32)
y = data["y"].astype(int)
class_names = data["class_names"].tolist()
participants = data["participants"]
video_files = data["video_files"]

landmarks = X.reshape(-1, 32, 48, 3)

records = []

for i in range(len(X)):
    # Right wrist = first landmark of the right hand.
    wrist = landmarks[i, :, 21, :2]

    # A missing landmark is represented by zero coordinates.
    valid = np.any(np.abs(wrist) > 1e-8, axis=1)
    positions = wrist[valid]

    if len(positions) < 2:
        continue

    # Only count movement between consecutive detected frames.
    consecutive = valid[:-1] & valid[1:]
    deltas = wrist[1:] - wrist[:-1]
    steps = deltas[consecutive]

    if len(steps) == 0:
        continue

    path_length = np.linalg.norm(steps, axis=1).sum()

    net_displacement = np.linalg.norm(
        positions[-1] - positions[0]
    )

    direction_consistency = (
        net_displacement / path_length
        if path_length > 1e-8 else 0.0
    )

    records.append({
        "sign": class_names[y[i]],
        "participant": str(participants[i]),
        "video": str(video_files[i]),
        "visible_frames": int(valid.sum()),
        "horizontal_range": float(np.ptp(positions[:, 0])),
        "vertical_range": float(np.ptp(positions[:, 1])),
        "path_length": float(path_length),
        "net_displacement": float(net_displacement),
        "direction_consistency": float(direction_consistency),
    })

df = pd.DataFrame(records)

print("\nRIGHT WRIST TRAJECTORY SUMMARY")
print("=" * 85)

for sign in ["no", "bye", "yes", "please", "sorry"]:
    subset = df[df["sign"] == sign]

    print(f"\n{sign.upper()} ({len(subset)} usable samples)")

    for metric in [
        "horizontal_range",
        "vertical_range",
        "path_length",
        "net_displacement",
        "direction_consistency",
    ]:
        print(
            f"  {metric:24s} "
            f"mean={subset[metric].mean():.5f} "
            f"median={subset[metric].median():.5f}"
        )

output = Path("outputs/no_vs_rest_experiment")
output.mkdir(parents=True, exist_ok=True)

df.to_csv(output / "right_wrist_trajectories.csv", index=False)

print("\nSaved: outputs/no_vs_rest_experiment/right_wrist_trajectories.csv")
print("Training data only. No model was trained.")
