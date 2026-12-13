
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = ROOT / "data/raw/asl_citizen_subset/manifest_core20.csv"
QUALITY_PATH = ROOT / "data/processed/landmark_quality.csv"

OUTPUT_DIR = ROOT / "outputs/landmark_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["split", "label", "participant", "video_file"]

manifest = pd.read_csv(MANIFEST_PATH)
quality = pd.read_csv(QUALITY_PATH)

print("Manifest rows:", len(manifest))
print("Quality rows:", len(quality))

# Check whether the join keys are unique.
print("\nDuplicate manifest keys:", manifest.duplicated(KEYS).sum())
print("Duplicate quality keys:", quality.duplicated(KEYS).sum())

if manifest.duplicated(KEYS).any() or quality.duplicated(KEYS).any():
    raise ValueError("Duplicate join keys found. Investigate before merging.")

# Join the manifest and landmark quality report.
df = manifest.merge(
    quality,
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\n========== JOIN CHECK ==========")
print(df["_merge"].value_counts())

if not (df["_merge"] == "both").all():
    raise ValueError("Some manifest videos have no matching quality record.")

df = df.drop(columns="_merge")

# Convert detection measurements to numeric values.
metrics = [
    "any_hand_frac",
    "left_hand_frac",
    "right_hand_frac",
    "pose_frac",
]

for col in metrics:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Overall quality by split.
print("\n========== QUALITY BY SPLIT ==========")
print(
    df.groupby("split")[metrics]
    .mean()
    .round(3)
    .to_string()
)

# Quality for each sign in each split.
summary = (
    df.groupby(["split", "label"])
    .agg(
        samples=("video_file", "count"),
        mean_any_hand=("any_hand_frac", "mean"),
        median_any_hand=("any_hand_frac", "median"),
        min_any_hand=("any_hand_frac", "min"),
        mean_left_hand=("left_hand_frac", "mean"),
        mean_right_hand=("right_hand_frac", "mean"),
        mean_pose=("pose_frac", "mean"),
    )
    .reset_index()
)

summary = summary.round(3)

print("\n========== VALIDATION QUALITY BY SIGN ==========")
print(
    summary[summary["split"] == "val"]
    .sort_values("mean_any_hand")
    .to_string(index=False)
)

# Count videos with very low hand detection.
df["low_hand_detection"] = df["any_hand_frac"] < 0.30

print("\n========== LOW HAND-DETECTION COUNTS ==========")
print(
    df.groupby(["split", "label"])["low_hand_detection"]
    .sum()
    .unstack(0)
    .to_string()
)

# Inspect the specific GO video we just analyzed.
print("\n========== INSPECTED GO VIDEO ==========")
go_video = df[
    (df["split"] == "val")
    & (df["label"] == "go")
    & (df["video_file"] == "6721385997956766-GO.mp4")
]

if len(go_video):
    print(
        go_video[
            ["video_file", "any_hand_frac", "left_hand_frac",
             "right_hand_frac", "pose_frac"]
        ].to_string(index=False)
    )
else:
    print("Video not found in the joined quality report.")

# Save complete per-sign summary.
output_file = OUTPUT_DIR / "quality_by_sign.csv"
summary.to_csv(output_file, index=False)

print("\nSaved summary:", output_file)
print("\nANALYSIS COMPLETED")
