
"""
Stage 4: Build fixed-length ML datasets from extracted ASL Citizen landmarks.

Run from the project root:
    python -m scripts.build_dataset

Outputs:
    data/processed/dataset/train.npz
    data/processed/dataset/val.npz
    data/processed/dataset/test.npz
    data/processed/dataset/dataset_report.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.download_videos import local_path
from vision.features import preprocess
from common.vocabulary import GLOSS_MAP, LABELS


# --------------------------------------------------
# PATHS
# --------------------------------------------------

MANIFEST_PATH = Path(
    "data/raw/asl_citizen_subset/manifest_core20.csv"
)

LANDMARK_ROOT = Path(
    "data/processed/raw_landmarks"
)

OUTPUT_DIR = Path(
    "data/processed/dataset"
)

EXPECTED_SPLITS = {"train", "val", "test"}
EXPECTED_FEATURE_SHAPE = (32, 144)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_landmark_path(row):
    """
    Reconstruct the landmark path using the same filename
    mapping used during video downloading and extraction.
    """
    video_path = local_path(row)

    return (
        LANDMARK_ROOT
        / row.split
        / row.label
        / (video_path.stem + ".npy")
    )


def calculate_hand_detection_fraction(arr):
    """
    Calculate the fraction of frames where at least one
    hand has been detected.
    """
    detected_frames = (
        ~np.isnan(arr[:, :126]).all(axis=1)
    ).sum()

    return float(detected_frames / len(arr))


# --------------------------------------------------
# MAIN DATASET BUILDING FUNCTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("ASL CITIZEN DATASET BUILDER")
    print("=" * 55)

    # 1. Load manifest
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {
        "split",
        "label",
        "gloss",
        "participant",
        "video_file",
    }

    missing_columns = required_columns - set(manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Manifest is missing columns: {missing_columns}"
        )

    print("\nManifest loaded:", len(manifest), "samples")

    # 2. Validate splits and vocabulary
    invalid_splits = (
        set(manifest["split"].unique()) - EXPECTED_SPLITS
    )

    if invalid_splits:
        raise ValueError(
            f"Unexpected splits found: {invalid_splits}"
        )

    invalid_labels = (
        set(manifest["label"].unique()) - set(LABELS)
    )

    if invalid_labels:
        raise ValueError(
            f"Unknown vocabulary labels: {invalid_labels}"
        )

    # Check that every manifest gloss matches the vocabulary.
    for row in manifest.itertuples(index=False):
        expected_gloss = GLOSS_MAP[row.label]

        if row.gloss != expected_gloss:
            raise ValueError(
                f"Gloss mismatch for {row.video_file}: "
                f"{row.gloss} != {expected_gloss}"
            )

    # 3. Check participant leakage
    participant_splits = (
        manifest.groupby("participant")["split"].nunique()
    )

    leaking_participants = participant_splits[
        participant_splits > 1
    ]

    if len(leaking_participants):
        raise ValueError(
            "Participant leakage detected: "
            f"{leaking_participants.index.tolist()}"
        )

    print("Participant leakage check: PASSED")

    # 4. Prepare storage
    dataset = {
        split: {
            "X": [],
            "y": [],
            "labels": [],
            "glosses": [],
            "participants": [],
            "video_files": [],
            "sample_ids": [],
            "hand_detection_fraction": [],
            "raw_frames": [],
            "nan_fraction": [],
        }
        for split in EXPECTED_SPLITS
    }

    report_rows = []
    missing_files = []
    invalid_samples = []

    label_to_id = {
        label: index
        for index, label in enumerate(LABELS)
    }

    # 5. Process every manifest record
    print("\nProcessing landmark arrays...")

    for index, row in enumerate(
        manifest.itertuples(index=False), start=1
    ):

        landmark_path = get_landmark_path(row)

        if not landmark_path.exists():
            missing_files.append(str(landmark_path))
            continue

        try:
            raw = np.load(landmark_path)

            # Validate raw array structure.
            if (
                raw.ndim != 2
                or raw.shape[1] != 144
                or len(raw) == 0
            ):
                invalid_samples.append(
                    f"{landmark_path}: invalid shape {raw.shape}"
                )
                continue

            if np.isinf(raw).any():
                invalid_samples.append(
                    f"{landmark_path}: contains infinity"
                )
                continue

            # Calculate quality before preprocessing.
            hand_fraction = calculate_hand_detection_fraction(
                raw
            )

            nan_fraction = float(
                np.isnan(raw).sum() / raw.size
            )

            # Use the existing project preprocessing function.
            processed = preprocess(raw)

            if processed.shape != EXPECTED_FEATURE_SHAPE:
                invalid_samples.append(
                    f"{landmark_path}: processed shape "
                    f"{processed.shape}"
                )
                continue

            if not np.isfinite(processed).all():
                invalid_samples.append(
                    f"{landmark_path}: non-finite processed values"
                )
                continue

            split_data = dataset[row.split]

            split_data["X"].append(processed)
            split_data["y"].append(
                label_to_id[row.label]
            )
            split_data["labels"].append(row.label)
            split_data["glosses"].append(row.gloss)
            split_data["participants"].append(
                row.participant
            )
            split_data["video_files"].append(
                row.video_file
            )
            split_data["sample_ids"].append(
                str(landmark_path.relative_to(LANDMARK_ROOT))
            )
            split_data["hand_detection_fraction"].append(
                hand_fraction
            )
            split_data["raw_frames"].append(len(raw))
            split_data["nan_fraction"].append(nan_fraction)

            report_rows.append({
                "split": row.split,
                "label": row.label,
                "gloss": row.gloss,
                "participant": row.participant,
                "video_file": row.video_file,
                "raw_frames": len(raw),
                "hand_detection_fraction": hand_fraction,
                "nan_fraction": nan_fraction,
                "processed_shape": str(processed.shape),
            })

        except Exception as error:
            invalid_samples.append(
                f"{landmark_path}: {error}"
            )

        if index % 50 == 0:
            print(f"Processed {index}/{len(manifest)}")

    # 6. Stop if any samples failed.
    if missing_files or invalid_samples:

        print("\nDATASET BUILD FAILED")

        print("Missing files:", len(missing_files))
        print("Invalid samples:", len(invalid_samples))

        for item in missing_files[:10]:
            print("MISSING:", item)

        for item in invalid_samples[:10]:
            print("INVALID:", item)

        raise RuntimeError(
            "Fix the reported problems before saving datasets."
        )

    # 7. Check total sample count.
    total_samples = sum(
        len(dataset[split]["X"])
        for split in EXPECTED_SPLITS
    )

    if total_samples != len(manifest):
        raise RuntimeError(
            f"Expected {len(manifest)} samples, "
            f"but processed {total_samples}."
        )

    # 8. Create output directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 9. Save separate NPZ files.
    print("\nSaving datasets...")

    for split in ["train", "val", "test"]:

        data = dataset[split]

        if not data["X"]:
            raise RuntimeError(
                f"The {split} dataset is empty."
            )

        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)

        if X.shape[1:] != EXPECTED_FEATURE_SHAPE:
            raise RuntimeError(
                f"Unexpected {split} feature shape: {X.shape}"
            )

        output_path = OUTPUT_DIR / f"{split}.npz"

        np.savez_compressed(
            output_path,
            X=X,
            y=y,
            labels=np.asarray(data["labels"], dtype=str),
            glosses=np.asarray(data["glosses"], dtype=str),
            class_names=np.asarray(LABELS, dtype=str),
            participants=np.asarray(
                data["participants"], dtype=str
            ),
            video_files=np.asarray(
                data["video_files"], dtype=str
            ),
            sample_ids=np.asarray(
                data["sample_ids"], dtype=str
            ),
            hand_detection_fraction=np.asarray(
                data["hand_detection_fraction"],
                dtype=np.float32
            ),
            raw_frames=np.asarray(
                data["raw_frames"], dtype=np.int32
            ),
            nan_fraction=np.asarray(
                data["nan_fraction"], dtype=np.float32
            ),
        )

        print(
            f"{split}: X={X.shape}, y={y.shape}"
        )
        print("Saved:", output_path)

    # 10. Save sample-level quality report.
    report = pd.DataFrame(report_rows)

    report_path = OUTPUT_DIR / "dataset_report.csv"
    report.to_csv(report_path, index=False)

    # 11. Print final summary.
    print("\n" + "=" * 55)
    print("DATASET BUILD COMPLETED")
    print("=" * 55)

    print("\nSamples per split:")
    print(report.groupby("split").size().to_string())

    print("\nClass distribution:")
    print(
        pd.crosstab(
            report["split"],
            report["label"]
        ).to_string()
    )

    print("\nAverage hand detection:")
    print(
        report.groupby("split")[
            "hand_detection_fraction"
        ].mean().to_string()
    )

    print("\nDataset report saved:", report_path)
    print("Total samples:", total_samples)
    print("Number of classes:", len(LABELS))
    print("Feature shape per sample:", EXPECTED_FEATURE_SHAPE)


if __name__ == "__main__":
    main()
