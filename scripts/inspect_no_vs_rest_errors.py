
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
]

true_positives = df[
    (df["true_is_no"] == 1)
    & (df["threshold_prediction"] == 1)
]

missed_no = df[
    (df["true_is_no"] == 1)
    & (df["threshold_prediction"] == 0)
]

print("\nFALSE POSITIVES BY ACTUAL SIGN")
print(false_positives["true_label"].value_counts().to_string())

print("\nFALSE POSITIVE DETAILS")
print(
    false_positives[
        ["participant", "true_label", "specialist_no_probability",
         "full_model_prediction"]
    ].sort_values("specialist_no_probability", ascending=False)
    .to_string(index=False)
)

print("\nCORRECTLY DETECTED NO SAMPLES")
print(
    true_positives[
        ["participant", "specialist_no_probability"]
    ].to_string(index=False)
)

print("\nMISSED NO SAMPLES")
print(
    missed_no[
        ["participant", "specialist_no_probability",
         "full_model_prediction"]
    ].to_string(index=False)
)
