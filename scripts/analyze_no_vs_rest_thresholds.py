
from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT
    / "outputs"
    / "no_vs_rest_experiment"
    / "no_vs_rest_oof_predictions.csv"
)

df = pd.read_csv(CSV_PATH)

y_true = df["true_is_no"].astype(int)
probabilities = df["specialist_no_probability"]

print("TOTAL SAMPLES:", len(df))
print("ACTUAL NO:", int(y_true.sum()))
print("ACTUAL OTHER:", int((y_true == 0).sum()))

print("\nTHRESHOLD COMPARISON")
print("-" * 85)
print(
    f"{'Threshold':<12}"
    f"{'TP':<8}{'FP':<8}{'FN':<8}"
    f"{'Precision':<13}{'Recall':<12}{'F1':<10}"
)

for threshold in [0.10, 0.15, 0.20, 0.25, 0.30,
                  0.35, 0.40, 0.45, 0.50, 0.55,
                  0.60, 0.65, 0.70, 0.75, 0.80]:

    predictions = (probabilities >= threshold).astype(int)

    tp = int(((y_true == 1) & (predictions == 1)).sum())
    fp = int(((y_true == 0) & (predictions == 1)).sum())
    fn = int(((y_true == 1) & (predictions == 0)).sum())

    precision = precision_score(
        y_true, predictions, zero_division=0
    )
    recall = recall_score(
        y_true, predictions, zero_division=0
    )
    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    print(
        f"{threshold:<12.2f}"
        f"{tp:<8}{fp:<8}{fn:<8}"
        f"{precision:<13.3f}{recall:<12.3f}{f1:<10.3f}"
    )

print("\nThreshold analysis complete.")
print("These are exploratory OOF results, not final unbiased test results.")
