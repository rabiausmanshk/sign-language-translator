
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "outputs/baseline_experiment/best_model.joblib"
VAL_PATH = ROOT / "data/processed/dataset/val.npz"
QUALITY_PATH = ROOT / "data/processed/landmark_quality.csv"

OUTPUT_DIR = ROOT / "outputs/validation_error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load the saved model and validation dataset
# --------------------------------------------------

print("Loading saved model...")
model = joblib.load(MODEL_PATH)

print("Loading validation dataset...")
data = np.load(VAL_PATH)

X = data["X"]
y = data["y"]
class_names = data["class_names"]
participants = data["participants"]
video_files = data["video_files"]

print("\n========== DATASET CHECK ==========")
print("Validation samples:", len(y))
print("Feature shape:", X.shape)
print("Number of classes:", len(class_names))

if X.shape != (len(y), 32, 144):
    raise ValueError(f"Unexpected validation feature shape: {X.shape}")

if not np.isfinite(X).all():
    raise ValueError("Validation features contain non-finite values.")

if not np.all((y >= 0) & (y < len(class_names))):
    raise ValueError("Invalid class IDs found.")

# Convert numeric class IDs into sign names.
true_labels = class_names[y]

# Check the additional labels field, if present.
if "labels" in data.files:
    stored_labels = data["labels"].astype(str)

    if not np.array_equal(stored_labels, true_labels):
        raise ValueError("Stored labels do not match class_names[y].")

print("Label encoding check: PASSED")


# --------------------------------------------------
# 3. Predict validation samples
# --------------------------------------------------

print("\nRunning predictions...")
predicted_ids = model.predict(X.reshape(len(X), -1)).astype(int)
predicted_labels = class_names[predicted_ids]

probabilities = model.predict_proba(X.reshape(len(X), -1))
confidence = probabilities.max(axis=1)

correct = predicted_ids == y

print("\n========== VALIDATION PERFORMANCE ==========")
print("Accuracy:", round(accuracy_score(y, predicted_ids), 4))
print("Correct predictions:", int(correct.sum()))
print("Incorrect predictions:", int((~correct).sum()))

print("\n========== CLASSIFICATION REPORT ==========")
print(
    classification_report(
        y,
        predicted_ids,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)

# Save confusion matrix with readable class names.
cm = confusion_matrix(
    y,
    predicted_ids,
    labels=np.arange(len(class_names))
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.index.name = "actual"
cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")


# --------------------------------------------------
# 4. Build one row per validation video
# --------------------------------------------------

results = pd.DataFrame({
    "split": "val",
    "label": true_labels.astype(str),
    "participant": participants.astype(str),
    "video_file": video_files.astype(str),
    "true_id": y,
    "predicted_id": predicted_ids,
    "true_label": true_labels.astype(str),
    "predicted_label": predicted_labels.astype(str),
    "correct": correct,
    "confidence": confidence,
})

# Check the landmark quality report before joining.
quality = pd.read_csv(QUALITY_PATH)

keys = ["split", "label", "participant", "video_file"]

if results.duplicated(keys).any():
    raise ValueError("Duplicate validation sample keys found.")

if quality.duplicated(keys).any():
    raise ValueError("Duplicate landmark quality keys found.")

results = results.merge(
    quality,
    on=keys,
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\n========== QUALITY JOIN CHECK ==========")
print(results["_merge"].value_counts())

if not (results["_merge"] == "both").all():
    raise ValueError("Some validation videos did not match the quality report.")

results = results.drop(columns="_merge")


# --------------------------------------------------
# 5. Compare landmark quality for correct/incorrect
# --------------------------------------------------

quality_metrics = [
    "any_hand_frac",
    "left_hand_frac",
    "right_hand_frac",
    "pose_frac",
]

for col in quality_metrics:
    results[col] = pd.to_numeric(results[col], errors="coerce")

print("\n========== QUALITY: CORRECT VS INCORRECT ==========")

quality_comparison = (
    results.groupby("correct")[quality_metrics]
    .agg(["count", "mean", "median"])
    .round(3)
)

print(quality_comparison.to_string())

print("\n========== LOW HAND DETECTION ==========")

results["low_hand_detection"] = results["any_hand_frac"] < 0.30

low_detection_summary = (
    results.groupby("correct")["low_hand_detection"]
    .agg(["sum", "count", "mean"])
    .round(3)
)

print(low_detection_summary.to_string())


# --------------------------------------------------
# 6. Per-sign error analysis
# --------------------------------------------------

print("\n========== ERRORS BY TRUE SIGN ==========")

per_sign = (
    results.groupby("true_label")
    .agg(
        samples=("correct", "size"),
        correct=("correct", "sum"),
        mean_hand_detection=("any_hand_frac", "mean"),
        mean_confidence=("confidence", "mean"),
    )
)

per_sign["errors"] = per_sign["samples"] - per_sign["correct"]
per_sign["accuracy"] = per_sign["correct"] / per_sign["samples"]

per_sign = per_sign.sort_values(
    ["accuracy", "mean_hand_detection"]
).round(3)

print(per_sign.to_string())


# --------------------------------------------------
# 7. Show individual incorrect predictions
# --------------------------------------------------

errors = results[~results["correct"]].copy()

print("\n========== INCORRECT PREDICTIONS ==========")

columns_to_show = [
    "video_file",
    "participant",
    "true_label",
    "predicted_label",
    "confidence",
    "any_hand_frac",
    "left_hand_frac",
    "right_hand_frac",
]

print(
    errors[columns_to_show]
    .sort_values("any_hand_frac")
    .round(3)
    .to_string(index=False)
)


# --------------------------------------------------
# 8. Save analysis files
# --------------------------------------------------

results.to_csv(OUTPUT_DIR / "all_validation_predictions.csv", index=False)

errors[columns_to_show].to_csv(
    OUTPUT_DIR / "misclassified_videos.csv",
    index=False
)

per_sign.to_csv(OUTPUT_DIR / "per_sign_analysis.csv")

quality_comparison.to_csv(
    OUTPUT_DIR / "quality_correct_vs_incorrect.csv"
)

print("\n========== SAVED FILES ==========")
print("All predictions:", OUTPUT_DIR / "all_validation_predictions.csv")
print("Misclassified videos:", OUTPUT_DIR / "misclassified_videos.csv")
print("Per-sign analysis:", OUTPUT_DIR / "per_sign_analysis.csv")
print("Quality comparison:", OUTPUT_DIR / "quality_correct_vs_incorrect.csv")
print("Confusion matrix:", OUTPUT_DIR / "confusion_matrix.csv")

print("\nVALIDATION ERROR ANALYSIS COMPLETED")
