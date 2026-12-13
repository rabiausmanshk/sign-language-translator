
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "dataset" / "train.npz"
OUTPUT_DIR = ROOT / "outputs" / "no_vs_rest_experiment" / "visualizations"

TARGETS = [
    "5082858473744953",
    "09714329486323847",
    "370678413428154",
]

data = np.load(DATA_PATH)

X = data["X"]
sample_ids = data["sample_ids"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for target in TARGETS:
    matches = [
        i for i, sample_id in enumerate(sample_ids)
        if target in str(sample_id)
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one match for {target}, found {len(matches)}"
        )

    index = matches[0]
    output_path = OUTPUT_DIR / f"{target}_NO.npy"

    np.save(output_path, X[index].astype(np.float32))

    print("\nSample:", sample_ids[index])
    print("Index:", index)
    print("Shape:", X[index].shape)
    print("Saved:", output_path)

print("\nExtraction complete.")
