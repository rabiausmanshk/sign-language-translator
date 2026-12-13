
"""Compare models using 5-fold participant-grouped cross-validation.

Uses ONLY the training split.
Does not modify the baseline model or official test set.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "dataset" / "train.npz"
OUTPUT_DIR = ROOT / "outputs" / "advanced_model_experiment"

RANDOM_STATE = 42
N_SPLITS = 5


def make_candidates():
    candidates = {}

    # SVM: tune regularization and kernel parameters.
    for c in [0.01, 0.1, 1, 10, 100]:
        candidates[f"LinearSVM_C{c}"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="linear",
                C=c,
                class_weight="balanced",
            )),
        ])

    for c in [0.1, 1, 10, 100]:
        for gamma in ["scale", 0.001, 0.01]:
            candidates[f"RBFSVM_C{c}_G{gamma}"] = Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(
                    kernel="rbf",
                    C=c,
                    gamma=gamma,
                    class_weight="balanced",
                )),
            ])

    # KNN.
    for k in [3, 5, 7, 11]:
        for weights in ["uniform", "distance"]:
            candidates[f"KNN_k{k}_{weights}"] = Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(
                    n_neighbors=k,
                    weights=weights,
                )),
            ])

    # Logistic Regression.
    for c in [0.01, 0.1, 1, 10, 100]:
        candidates[f"LogisticRegression_C{c}"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=c,
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ])

    # Tree-based models.
    for trees in [200, 500]:
        for leaf in [1, 2, 4]:
            candidates[f"RandomForest_{trees}_leaf{leaf}"] = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(
                    n_estimators=trees,
                    min_samples_leaf=leaf,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ])

            candidates[f"ExtraTrees_{trees}_leaf{leaf}"] = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ExtraTreesClassifier(
                    n_estimators=trees,
                    min_samples_leaf=leaf,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ])

    # Small neural networks.
    for hidden in [(64,), (128,), (128, 64)]:
        candidates[f"MLP_{hidden}"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=hidden,
                alpha=0.001,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=RANDOM_STATE,
            )),
        ])

    return candidates


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH, allow_pickle=False)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    participants = data["participants"]
    class_names = data["class_names"].tolist()

    if X.shape[1:] != (32, 144):
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if len(X) != len(y) or len(y) != len(participants):
        raise ValueError("X, y, and participant lengths do not match.")

    if not np.isfinite(X).all():
        raise ValueError("Training features contain non-finite values.")

    if set(np.unique(y)) != set(range(len(class_names))):
        raise ValueError("Training labels do not match class_names.")

    X = X.reshape(len(X), -1)

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(cv.split(X, y, groups=participants))

    # Verify participant isolation and class coverage.
    for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):
        train_groups = set(participants[train_idx])
        val_groups = set(participants[val_idx])

        if train_groups & val_groups:
            raise RuntimeError(f"Participant leakage in fold {fold_number}.")

        if set(y[train_idx]) != set(range(len(class_names))):
            raise RuntimeError(f"Missing training class in fold {fold_number}.")

        if set(y[val_idx]) != set(range(len(class_names))):
            raise RuntimeError(f"Missing validation class in fold {fold_number}.")

    print(f"Training samples: {len(y)}")
    print(f"Participants: {len(np.unique(participants))}")
    print(f"Features per sample: {X.shape[1]}")
    print(f"Grouped folds: {len(folds)}")

    candidates = make_candidates()
    print(f"Model configurations: {len(candidates)}")

    results = []
    per_class_results = []

    for model_number, (name, estimator) in enumerate(candidates.items(), start=1):
        print(f"\n[{model_number}/{len(candidates)}] {name}", flush=True)

        fold_scores = []
        total_time = 0.0

        for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):
            model = clone(estimator)

            start = time.perf_counter()
            model.fit(X[train_idx], y[train_idx])
            elapsed = time.perf_counter() - start
            total_time += elapsed

            predictions = model.predict(X[val_idx])

            accuracy = accuracy_score(y[val_idx], predictions)
            macro_f1 = f1_score(
                y[val_idx], predictions,
                labels=np.arange(len(class_names)),
                average="macro",
                zero_division=0,
            )
            weighted_f1 = f1_score(
                y[val_idx], predictions,
                average="weighted",
                zero_division=0,
            )

            fold_scores.append({
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
            })

            recalls = recall_score(
                y[val_idx],
                predictions,
                labels=np.arange(len(class_names)),
                average=None,
                zero_division=0,
            )

            for class_name, class_recall in zip(class_names, recalls):
                per_class_results.append({
                    "model": name,
                    "fold": fold_number,
                    "class": class_name,
                    "recall": float(class_recall),
                })

        row = {
            "model": name,
            "mean_accuracy": np.mean([s["accuracy"] for s in fold_scores]),
            "std_accuracy": np.std([s["accuracy"] for s in fold_scores]),
            "mean_macro_f1": np.mean([s["macro_f1"] for s in fold_scores]),
            "std_macro_f1": np.std([s["macro_f1"] for s in fold_scores]),
            "mean_weighted_f1": np.mean([s["weighted_f1"] for s in fold_scores]),
            "std_weighted_f1": np.std([s["weighted_f1"] for s in fold_scores]),
            "total_fit_seconds": total_time,
        }
        results.append(row)

        print(
            f"  Macro F1: {row['mean_macro_f1']:.4f} "
            f"+/- {row['std_macro_f1']:.4f} | "
            f"Accuracy: {row['mean_accuracy']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        ["mean_macro_f1", "mean_accuracy"],
        ascending=False,
    )

    results_df.to_csv(OUTPUT_DIR / "grouped_cv_model_comparison.csv", index=False)
    pd.DataFrame(per_class_results).to_csv(
        OUTPUT_DIR / "grouped_cv_per_class_recall.csv",
        index=False,
    )

    best = results_df.iloc[0]

    summary = {
        "selection_metric": "mean_macro_f1",
        "tie_breaker": "mean_accuracy",
        "folds": N_SPLITS,
        "participant_grouped": True,
        "official_test_used": False,
        "training_samples": len(y),
        "unique_participants": len(np.unique(participants)),
        "best_model_configuration": best["model"],
        "best_mean_macro_f1": float(best["mean_macro_f1"]),
        "best_mean_accuracy": float(best["mean_accuracy"]),
    }

    with open(OUTPUT_DIR / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTOP 10 CONFIGURATIONS")
    print(results_df.head(10).to_string(index=False))
    print("\nSaved results to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
