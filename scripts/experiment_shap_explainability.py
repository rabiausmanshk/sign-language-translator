
"""SHAP explainability experiment for the saved sign-language model.

Uses:
- Existing combined ExtraTrees candidate model.
- Citizen validation data.
- Combined training data for model context and predictions.

Does not retrain or modify the saved model.
Does not load official test data.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "outputs/combined_wrist_relative_experiment/candidate_model.joblib"
)

CITIZEN_TRAIN = ROOT / "data/processed/dataset/train.npz"
MS_ASL_TRAIN = ROOT / "data/processed/ms_asl_dataset/train.npz"
CITIZEN_VAL = ROOT / "data/processed/dataset/val.npz"

OUTPUT_DIR = ROOT / "outputs/shap_experiment"

EXPECTED_SHAPE = (32, 144)
MAX_EXPLANATIONS = 8
RANDOM_STATE = 42


def load_npz(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        return {key: data[key].copy() for key in data.files}


def make_features(X):
    n_samples, seq_len, _ = X.shape
    landmarks = X.reshape(n_samples, seq_len, 48, 3)

    left_hand = landmarks[:, :, 0:21, :].copy()
    right_hand = landmarks[:, :, 21:42, :].copy()

    left_wrist = left_hand[:, :, 0:1, :]
    right_wrist = right_hand[:, :, 0:1, :]

    left_valid = np.any(np.abs(left_hand) > 1e-8, axis=3)
    right_valid = np.any(np.abs(right_hand) > 1e-8, axis=3)

    left_wrist_valid = left_valid[:, :, 0:1]
    right_wrist_valid = right_valid[:, :, 0:1]

    left_relative = left_hand - left_wrist
    right_relative = right_hand - right_wrist

    left_relative[~(left_valid & left_wrist_valid)] = 0.0
    right_relative[~(right_valid & right_wrist_valid)] = 0.0

    left_relative = left_relative[:, :, 1:, :]
    right_relative = right_relative[:, :, 1:, :]

    relative = np.concatenate(
        [
            left_relative.reshape(n_samples, -1),
            right_relative.reshape(n_samples, -1),
        ],
        axis=1,
    )

    position = X.reshape(n_samples, -1)

    return np.concatenate([position, relative], axis=1)


def make_feature_names():
    names = []

    axes = ["x", "y", "z"]

    hand_landmarks = [
        "wrist",
        "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
        "index_mcp", "index_pip", "index_dip", "index_tip",
        "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
        "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
        "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
    ]

    pose_landmarks = [
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
    ]

    # Original position features: 32 frames x 144 values.
    for frame in range(32):
        for hand in ["left_hand", "right_hand"]:
            for landmark in hand_landmarks:
                for axis in axes:
                    names.append(
                        f"position.frame{frame:02d}.{hand}.{landmark}.{axis}"
                    )

        for landmark in pose_landmarks:
            for axis in axes:
                names.append(
                    f"position.frame{frame:02d}.pose.{landmark}.{axis}"
                )

    # Wrist-relative features: 32 frames x 120 values.
    for frame in range(32):
        for hand in ["left_hand", "right_hand"]:
            for landmark in hand_landmarks[1:]:
                for axis in axes:
                    names.append(
                        f"relative.frame{frame:02d}.{hand}."
                        f"{landmark}_from_wrist.{axis}"
                    )

    if len(names) != 8448:
        raise ValueError(f"Expected 8448 feature names, got {len(names)}")

    return names


def get_shap_array(values, n_samples, n_features, n_classes):
    """Normalize SHAP output to (samples, features, classes)."""

    if isinstance(values, list):
        result = np.stack(values, axis=-1)
    else:
        result = np.asarray(values)

    if result.shape == (n_samples, n_features, n_classes):
        return result

    if result.shape == (n_classes, n_samples, n_features):
        return np.transpose(result, (1, 2, 0))

    raise ValueError(f"Unexpected SHAP output shape: {result.shape}")


def main():
    print("=" * 65)
    print("SHAP EXPLAINABILITY EXPERIMENT")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading saved model...")
    model = joblib.load(MODEL_PATH)

    imputer = model.named_steps["imputer"]
    classifier = model.named_steps["classifier"]

    print("Model:", type(classifier).__name__)
    print("Trees:", len(classifier.estimators_))
    print("Features:", model.n_features_in_)

    print("\nLoading datasets...")
    citizen_train = load_npz(CITIZEN_TRAIN)
    msasl_train = load_npz(MS_ASL_TRAIN)
    validation = load_npz(CITIZEN_VAL)

    class_names = citizen_train["class_names"].astype(str)

    if not np.array_equal(
        class_names, validation["class_names"].astype(str)
    ):
        raise ValueError("Validation class order mismatch.")

    X_citizen = citizen_train["X"].astype(np.float32)
    X_msasl = msasl_train["X"].astype(np.float32)
    X_val = validation["X"].astype(np.float32)

    y_val = validation["y"].astype(np.int64)

    for name, X in [
        ("Citizen train", X_citizen),
        ("MS-ASL train", X_msasl),
        ("Citizen validation", X_val),
    ]:
        if X.ndim != 3 or X.shape[1:] != EXPECTED_SHAPE:
            raise ValueError(f"{name}: unexpected shape {X.shape}")

    print("Citizen train:", X_citizen.shape)
    print("MS-ASL train:", X_msasl.shape)
    print("Citizen validation:", X_val.shape)

    print("\nPreparing model features...")
    X_train_raw = np.concatenate(
        [make_features(X_citizen), make_features(X_msasl)],
        axis=0,
    )
    X_val_raw = make_features(X_val)

    if X_train_raw.shape[1] != 8448:
        raise ValueError("Unexpected training feature dimension.")

    # Apply the original fitted imputer.
    X_val_ready = imputer.transform(X_val_raw)

    print("\nGenerating predictions...")
    predictions = classifier.predict(X_val_ready)
    probabilities = classifier.predict_proba(X_val_ready)

    correct = predictions == y_val
    accuracy = accuracy_score(y_val, predictions)

    print(f"\nValidation accuracy: {accuracy:.4f}")
    print(f"Correct predictions: {correct.sum()}/{len(correct)}")
    print(f"Incorrect predictions: {(~correct).sum()}")

    prediction_df = pd.DataFrame({
        "sample_index": np.arange(len(y_val)),
        "expected": class_names[y_val],
        "predicted": class_names[predictions],
        "correct": correct,
        "predicted_class_probability": probabilities[
            np.arange(len(y_val)), predictions
        ],
        "expected_class_probability": probabilities[
            np.arange(len(y_val)), y_val
        ],
    })

    prediction_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    # Select up to four correct and four incorrect predictions.
    rng = np.random.default_rng(RANDOM_STATE)

    correct_indices = np.where(correct)[0]
    incorrect_indices = np.where(~correct)[0]

    selected_correct = rng.choice(
        correct_indices,
        size=min(4, len(correct_indices)),
        replace=False,
    ) if len(correct_indices) else np.array([], dtype=int)

    selected_incorrect = rng.choice(
        incorrect_indices,
        size=min(4, len(incorrect_indices)),
        replace=False,
    ) if len(incorrect_indices) else np.array([], dtype=int)

    selected = np.concatenate(
        [selected_correct, selected_incorrect]
    )

    if len(selected) == 0:
        raise RuntimeError("No validation samples selected.")

    print("\nSelected samples for SHAP:")
    print("Correct:", selected_correct.tolist())
    print("Incorrect:", selected_incorrect.tolist())

    # TreeExplainer explains the fitted classifier directly.
    # tree_path_dependent avoids a large interventional background matrix.
    print("\nCreating SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(
        classifier,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )

    print("Calculating SHAP values...")
    shap_values = explainer.shap_values(
        X_val_ready[selected],
        check_additivity=False,
    )

    shap_array = get_shap_array(
        shap_values,
        len(selected),
        X_val_ready.shape[1],
        len(class_names),
    )

    feature_names = make_feature_names()

    # Global importance over the selected examples and all classes.
    print("\nCalculating global feature importance...")
    global_importance = np.mean(np.abs(shap_array), axis=(0, 2))

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": global_importance,
    }).sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    importance_df.to_csv(
        OUTPUT_DIR / "global_feature_importance.csv",
        index=False,
    )

    print("\nTOP 20 GLOBAL FEATURES")
    print(importance_df.head(20).to_string(index=False))

    # Explain the predicted class and the actual class for each sample.
    individual_rows = []

    for local_index, sample_index in enumerate(selected):
        predicted_class = int(predictions[sample_index])
        actual_class = int(y_val[sample_index])

        for explanation_type, class_id in [
            ("predicted_class", predicted_class),
            ("actual_class", actual_class),
        ]:
            values = shap_array[local_index, :, class_id]
            top_indices = np.argsort(np.abs(values))[-15:][::-1]

            for rank, feature_index in enumerate(top_indices, start=1):
                individual_rows.append({
                    "sample_index": int(sample_index),
                    "expected": class_names[actual_class],
                    "predicted": class_names[predicted_class],
                    "correct": bool(correct[sample_index]),
                    "explanation_type": explanation_type,
                    "explained_class": class_names[class_id],
                    "rank": rank,
                    "feature": feature_names[feature_index],
                    "shap_value": float(values[feature_index]),
                    "absolute_shap": float(abs(values[feature_index])),
                })

    individual_df = pd.DataFrame(individual_rows)

    individual_df.to_csv(
        OUTPUT_DIR / "individual_shap_explanations.csv",
        index=False,
    )

    # Aggregate importance by broad feature group.
    group_rows = []

    for feature_name, importance in zip(feature_names, global_importance):
        if feature_name.startswith("position."):
            group = "Position"
        elif ".left_hand." in feature_name:
            group = "Left hand relative"
        elif ".right_hand." in feature_name:
            group = "Right hand relative"
        else:
            group = "Other"

        group_rows.append({
            "group": group,
            "importance": float(importance),
        })

    group_df = pd.DataFrame(group_rows)
    group_summary = (
        group_df.groupby("group")["importance"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    group_summary.to_csv(
        OUTPUT_DIR / "feature_group_importance.csv",
        index=False,
    )

    print("\nFEATURE GROUP IMPORTANCE")
    print(group_summary.to_string(index=False))

    # Save a compact plot of the top 20 features.
    top = importance_df.head(20).sort_values(
        "mean_absolute_shap",
        ascending=True,
    )

    plt.figure(figsize=(11, 8))
    plt.barh(top["feature"], top["mean_absolute_shap"])
    plt.xlabel("Mean absolute SHAP value")
    plt.title("Top 20 Features Influencing Model Predictions")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "top_20_shap_features.png",
        dpi=180,
    )
    plt.close()

    print("\nSaved outputs to:", OUTPUT_DIR)
    print("Official test data was not loaded.")
    print("Saved candidate model was not modified.")
    print("Application files were not modified.")

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
