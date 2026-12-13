
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATA_PATH = Path("data/processed/dataset/val.npz")

FULL_MODEL_PATH = Path(
    "outputs/baseline_experiment/best_model.joblib"
)

METADATA_PATH = Path(
    "outputs/baseline_experiment/model_metadata.json"
)

SPECIALIST_PATH = Path(
    "outputs/please_sorry_experiment/please_sorry_model.joblib"
)

SPECIAL_SIGNS = {"please", "sorry"}


def main():
    print("=" * 65)
    print("20-CLASS MODEL VS SPECIALIST COMBINATION")
    print("=" * 65)

    # Load validation data only.
    data = np.load(DATA_PATH, allow_pickle=True)

    X = data["X"].astype(np.float32)
    y_true = data["labels"].astype(str)

    X_flat = X.reshape(len(X), -1)

    # Load original model and class mapping.
    full_model = joblib.load(FULL_MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    class_names = np.array(metadata["class_names"])

    # Load isolated PLEASE/SORRY specialist.
    specialist = joblib.load(SPECIALIST_PATH)

    # Original predictions.
    full_ids = full_model.predict(X_flat)
    full_predictions = class_names[full_ids]

    # Specialist predictions for every validation sample.
    specialist_predictions = specialist.predict(X_flat)

    # Conservative routing:
    # Only replace original PLEASE/SORRY predictions.
    combined_predictions = full_predictions.copy()

    routed_mask = np.isin(
        full_predictions,
        list(SPECIAL_SIGNS),
    )

    combined_predictions[routed_mask] = (
        specialist_predictions[routed_mask]
    )

    # ----------------------------------------
    # OVERALL RESULTS
    # ----------------------------------------

    print("\nTOTAL VALIDATION SAMPLES:", len(y_true))
    print("Samples routed to specialist:", routed_mask.sum())

    print("\nORIGINAL 20-CLASS MODEL")
    print("-" * 45)

    print(
        "Accuracy:",
        round(accuracy_score(y_true, full_predictions), 4),
    )

    print("\nCOMBINED MODEL")
    print("-" * 45)

    print(
        "Accuracy:",
        round(accuracy_score(y_true, combined_predictions), 4),
    )

    # ----------------------------------------
    # PLEASE/SORRY RESULTS
    # ----------------------------------------

    pair_mask = np.isin(
        y_true,
        ["please", "sorry"],
    )

    print("\nPLEASE/SORRY SUBSET")
    print("-" * 45)

    print(
        "Original accuracy:",
        round(
            accuracy_score(
                y_true[pair_mask],
                full_predictions[pair_mask],
            ),
            4,
        ),
    )

    print(
        "Combined accuracy:",
        round(
            accuracy_score(
                y_true[pair_mask],
                combined_predictions[pair_mask],
            ),
            4,
        ),
    )

    print("\nCombined PLEASE/SORRY confusion matrix:")
    print(
        confusion_matrix(
            y_true[pair_mask],
            combined_predictions[pair_mask],
            labels=["please", "sorry"],
        )
    )

    # ----------------------------------------
    # OTHER 18 SIGNS
    # ----------------------------------------

    other_mask = ~pair_mask

    print("\nOTHER 18 SIGNS")
    print("-" * 45)

    print("Samples:", other_mask.sum())

    print(
        "Original accuracy:",
        round(
            accuracy_score(
                y_true[other_mask],
                full_predictions[other_mask],
            ),
            4,
        ),
    )

    print(
        "Combined accuracy:",
        round(
            accuracy_score(
                y_true[other_mask],
                combined_predictions[other_mask],
            ),
            4,
        ),
    )

    # ----------------------------------------
    # CLASSIFICATION REPORT
    # ----------------------------------------

    print("\nCOMBINED CLASSIFICATION REPORT")
    print("-" * 45)

    print(
        classification_report(
            y_true,
            combined_predictions,
            labels=class_names,
            zero_division=0,
        )
    )

    # ----------------------------------------
    # CHANGED PREDICTIONS
    # ----------------------------------------

    print("\nCHANGED PREDICTIONS")
    print("-" * 45)

    changed = full_predictions != combined_predictions

    if not np.any(changed):
        print("No predictions changed.")
    else:
        for actual, original, specialist_prediction, combined in zip(
            y_true[changed],
            full_predictions[changed],
            specialist_predictions[changed],
            combined_predictions[changed],
        ):
            print(
                f"Actual: {actual:9s} | "
                f"Original: {original:9s} | "
                f"Specialist: {specialist_prediction:9s} | "
                f"Combined: {combined}"
            )

    print("\nOriginal model was not modified.")
    print("Specialist model was not modified.")
    print("Official test dataset was not loaded.")


if __name__ == "__main__":
    main()
