
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

DATA_PATH = "data/processed/dataset/train.npz"

SIGNS = ["please", "sorry"]


def main():
    data = np.load(DATA_PATH, allow_pickle=True)

    X = data["X"].astype(np.float32)
    labels = data["labels"].astype(str)
    participants = data["participants"].astype(str)

    # Keep only PLEASE and SORRY.
    mask = np.isin(labels, SIGNS)

    X = X[mask].reshape(mask.sum(), -1)
    y = labels[mask]
    groups = participants[mask]

    unique_participants = np.unique(groups)

    print("=" * 60)
    print("PLEASE/SORRY LEAVE-ONE-PARTICIPANT-OUT EVALUATION")
    print("=" * 60)

    print("Total samples:", len(y))
    print("Unique participants:", len(unique_participants))
    print("PLEASE samples:", np.sum(y == "please"))
    print("SORRY samples:", np.sum(y == "sorry"))

    logo = LeaveOneGroupOut()

    all_actual = []
    all_predictions = []

    for train_idx, test_idx in logo.split(X, y, groups):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        held_out = groups[test_idx][0]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="linear",
                C=1.0,
                random_state=42,
            )),
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        all_actual.extend(y_test)
        all_predictions.extend(predictions)

        participant_accuracy = accuracy_score(
            y_test,
            predictions,
        )

        print(
            f"{held_out:5s} | "
            f"Samples: {len(y_test):2d} | "
            f"Accuracy: {participant_accuracy:.4f}"
        )

    all_actual = np.array(all_actual)
    all_predictions = np.array(all_predictions)

    print("\n" + "=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)

    print(
        "Accuracy:",
        round(accuracy_score(all_actual, all_predictions), 4),
    )

    print("\nConfusion matrix:")
    print(confusion_matrix(
        all_actual,
        all_predictions,
        labels=SIGNS,
    ))

    print("\nClassification report:")
    print(classification_report(
        all_actual,
        all_predictions,
        labels=SIGNS,
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
