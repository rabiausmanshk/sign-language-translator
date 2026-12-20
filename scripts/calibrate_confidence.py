"""Calibrate the live model's confidence with temperature scaling.

Why: ExtraTrees predict_proba() is the share of the 200 trees that voted for a
sign. With 20 signs the votes spread out, so the top score is low (about 34% on
average) even though about 76% of validation predictions are right.

Temperature scaling learns ONE number T on held-out signers:
    calibrated = softmax(log(p + EPS) / T)
T < 1 sharpens the votes. It never changes which sign wins, so accuracy,
macro F1 and weighted F1 stay exactly the same; only the percentages change.

Evaluation design (no official test data is loaded):
  * The saved candidate model is used as it is (not retrained).
  * Data: the 75 ASL Citizen validation clips (5 signers). The model never saw them.
  * Leave-one-signer-out: T is fitted on 4 signers and evaluated on the 5th,
    for each signer in turn, so no clip is scored by a T that was fitted on it.
  * After that check, T is fitted once on all 75 clips and saved for the app.

Run from the project root:
    python -m scripts.calibrate_confidence

Output:
    outputs/combined_wrist_relative_experiment/calibration.json   (used by the app)
    outputs/calibration_experiment/temperature_results.csv
    outputs/calibration_experiment/reliability_table.csv
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

from app.inference_wrist_relative import make_wrist_relative_features
from common.vocabulary import LABELS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs/combined_wrist_relative_experiment/candidate_model.joblib"
VAL_PATH = ROOT / "data/processed/dataset/val.npz"
CALIBRATION_PATH = ROOT / "outputs/combined_wrist_relative_experiment/calibration.json"
OUTPUT_DIR = ROOT / "outputs/calibration_experiment"

EPS = 1e-3   # trees can give a sign 0 votes; log(0) is undefined, so add a tiny amount


def apply_temperature(probabilities, temperature, eps=EPS):
    logits = np.log(np.asarray(probabilities) + eps) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def log_loss(probabilities, y):
    return float(-np.mean(np.log(probabilities[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(probabilities, y):
    result = minimize_scalar(
        lambda t: log_loss(apply_temperature(probabilities, t), y),
        bounds=(0.05, 5.0), method="bounded",
    )
    return float(result.x)


def expected_calibration_error(probabilities, y, n_bins):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def metrics(name, probabilities, y):
    predicted = probabilities.argmax(axis=1)
    one_hot = np.eye(probabilities.shape[1])[y]
    return {
        "method": name,
        "accuracy": float((predicted == y).mean()),
        "macro_f1": float(f1_score(y, predicted, average="macro")),
        "weighted_f1": float(f1_score(y, predicted, average="weighted")),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "ece_5_bins": expected_calibration_error(probabilities, y, 5),
        "ece_10_bins": expected_calibration_error(probabilities, y, 10),
        "brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "log_loss": log_loss(probabilities, y),
    }


def reliability_table(name, probabilities, y):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y
    rows = []
    for low, high in [(0.0, 0.35), (0.35, 0.6), (0.6, 0.85), (0.85, 1.0001)]:
        in_bin = (confidence >= low) & (confidence < high)
        rows.append({
            "method": name,
            "confidence_range": f"{low:.2f}-{min(high, 1.0):.2f}",
            "samples": int(in_bin.sum()),
            "mean_confidence": float(confidence[in_bin].mean()) if in_bin.any() else None,
            "actual_accuracy": float(correct[in_bin].mean()) if in_bin.any() else None,
        })
    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)
    with np.load(VAL_PATH, allow_pickle=True) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(int)
        signers = data["participants"].astype(str)
        if data["class_names"].astype(str).tolist() != LABELS:
            raise ValueError("Validation class order does not match LABELS.")

    raw = model.predict_proba(make_wrist_relative_features(X))

    # Leave-one-signer-out: every clip is calibrated by a T fitted on OTHER signers.
    calibrated = np.zeros_like(raw)
    print("Leave-one-signer-out temperatures:")
    for signer in np.unique(signers):
        held_out = signers == signer
        t = fit_temperature(raw[~held_out], y[~held_out])
        calibrated[held_out] = apply_temperature(raw[held_out], t)
        print(f"  held-out {signer:5s} ({held_out.sum():2d} clips): T = {t:.3f}")

    results = pd.DataFrame([
        metrics("raw vote share", raw, y),
        metrics("temperature scaling (leave-one-signer-out)", calibrated, y),
    ])
    reliability = pd.DataFrame(
        reliability_table("raw vote share", raw, y)
        + reliability_table("temperature scaling (leave-one-signer-out)", calibrated, y)
    )
    results.to_csv(OUTPUT_DIR / "temperature_results.csv", index=False)
    reliability.to_csv(OUTPUT_DIR / "reliability_table.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nResults on 75 ASL Citizen validation clips:")
    print(results.round(3).to_string(index=False))
    print("\nConfidence vs. actual accuracy (0.60 = the app's 'believe it' limit):")
    print(reliability.round(3).to_string(index=False))

    final_t = fit_temperature(raw, y)
    CALIBRATION_PATH.write_text(json.dumps({
        "method": "temperature_scaling",
        "temperature": round(final_t, 4),
        "eps": EPS,
        "fitted_on": "ASL Citizen validation (75 clips, 5 signers); official test not loaded",
        "model": MODEL_PATH.name,
    }, indent=2))
    print(f"\nFinal T fitted on all 75 clips: {final_t:.3f}")
    print(f"Saved {CALIBRATION_PATH.relative_to(ROOT)}  (the app reads this file)")
    print("Official test set was NOT loaded.")


if __name__ == "__main__":
    main()
