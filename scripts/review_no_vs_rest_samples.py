
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

path = (
    ROOT / "outputs" / "no_vs_rest_experiment"
    / "no_vs_rest_oof_predictions.csv"
)

df = pd.read_csv(path)

THRESHOLD = 0.35

df["threshold_prediction"] = (
    df["specialist_no_probability"] >= THRESHOLD
).astype(int)

false_positives = df[
    (df["true_is_no"] == 0)
    & (df["threshold_prediction"] == 1)
].sort_values("specialist_no_probability", ascending=False)

actual_no = df[df["true_is_no"] == 1].copy()

columns = [
    "sample_id",
    "video_file",
    "participant",
    "true_label",
    "specialist_no_probability",
    "full_model_prediction",
]

print("\nTOP 10 FALSE POSITIVES")
print(false_positives[columns].head(10).to_string(index=False))

print("\nALL ACTUAL NO SAMPLES")
print(
    actual_no[columns]
    .sort_values("specialist_no_probability")
    .to_string(index=False)
)

print("\nReview report complete.")
